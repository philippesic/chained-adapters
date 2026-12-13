from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from chained_transformer.data import FORBIDDEN_MARKERS, Example, read_examples, sequence
from chained_transformer.modes import THINK_CLOSE, Mode, protected_blocks
from evals import humanevalplus, ifeval, math500
from evals.mixed_code import (
    format_debug_fix_explain,
    format_explain_code_explain,
    format_multiblock,
    score_tasks,
)
from evals.persona import score_persona, split_response
from evals.types import Problem
from tools.build_eval_suites import ADMITTED_CODE_SOURCES, URL_RE, ngrams, prompt_bucket
from tools.procedural_math import generate_procedural_math

LLAMA_SERVER = Path("artifacts/llama-cuda/bin/llama-server")
QWEN4B_GGUF = Path("artifacts/gguf/qwen3-4b-bf16.gguf")
QWEN14B_GGUF = Path(
    "/home/philip/.cache/huggingface/hub/models--Qwen--Qwen3-14B-GGUF/"
    "snapshots/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf"
)
QWEN4B_TOK = (
    "/home/philip/.cache/huggingface/hub/models--Qwen--Qwen3-4B/"
    "snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)

REWRITE_INSTRUCTIONS: dict[str, str] = {
    "toddler": (
        "Rewrite ONLY the plain-language prose into the voice of an excited 3-year-old toddler: "
        "very short simple sentences, cute toddler words (wanna, gonna, super, big, little, yay, "
        "look!, uh-oh, easy-peasy, tada!), and simple everyday words instead of grown-up jargon. "
        "Preserve every single factual claim, logical qualification, negation, and meaning. "
        "Keep any `<<<P0>>>` placeholder or inline `code` verbatim. Never add code fences. "
        "Output ONLY the rewritten prose with no preamble."
    ),
    "ultra-terse": (
        "Rewrite ONLY the plain-language prose to be ultra-terse: shortest possible telegraphic "
        "fragments, zero greetings, zero filler, zero politeness, zero transitions, while keeping "
        "every factual detail, negation, and required explanation intact. Keep at least 6 words. "
        "Keep any `<<<P0>>>` placeholder or inline `code` verbatim. Never add code fences. "
        "Output ONLY the rewritten prose with no preamble."
    ),
    "genz": (
        "Rewrite the plain-language prose below into natural, chronically online Gen Z friend "
        "voice. Rules:\n"
        "- Use casual lowercase conversational tone AND weave in 3 to 6 VARIED Gen Z slang terms "
        "naturally across sentences (pick from: lowkey, ngl, fr, no cap, bet, valid, tbh, rn, "
        "bro, vibe, fire, cooked, literally, real talk, highkey, deadass, chill, mid, goated).\n"
        "- Do NOT just lowercase the original text; actually rewrite the phrasing to sound like "
        "a sharp Gen Z dev explaining to a friend.\n"
        "- Preserve EVERY technical fact, edge case, number, inline `code`, bullet/number list "
        "structure, math expression, and `<<<P0>>>` placeholder EXACTLY intact.\n"
        "- NEVER add triple backticks (```) or extra code blocks.\n"
        "- Output ONLY the rewritten text with no preamble.\n\n"
        "Example 1:\n"
        "Input: The bug is that the function checks `count > 2` instead of `count >= 2`, which "
        "drops words appearing twice. Fixing the comparison ensures all valid matches are kept.\n"
        "Output: ngl the function is lowkey cooked rn because it checks `count > 2` instead of "
        "`count >= 2`, so words showing up twice literally get dropped. swapping that comparison "
        "makes the whole logic valid fr.\n\n"
        "Example 2:\n"
        "Input: This runs in O(n) time and O(1) extra space. An important edge case is an empty "
        "input list, which returns 0 immediately.\n"
        "Output: no cap this runs in O(n) time and O(1) extra space, which is super chill. real "
        "talk watch out for an empty list though, since it tbh just returns 0 right away."
    ),
}

FENCE_RE = re.compile(r"(?:^|\n)(`{3,}|~{3,})[^\n]*\n[\s\S]*?\n\1[ \t]*(?=\n|$)")
TOOL_RE = re.compile(r"<tool_call>[\s\S]*?</tool_call>")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
DISPLAY_MATH_RE = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]")
INLINE_MATH_RE = re.compile(r"\$[^$\n]+\$")
BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")
FULL_URL_RE = re.compile(r"https?://[^\s<>)\]]+")


def _find_boxed_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    while (m := BOXED_OPEN_RE.search(text, pos)) is not None:
        depth = 1
        i = m.end()
        while i < len(text) and depth > 0:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            spans.append((m.start(), i))
            pos = i
        else:
            pos = m.end()
    return spans


def split_protected_segments(answer: str) -> list[tuple[str, str]]:
    raw_spans: list[tuple[int, int]] = []
    for regex in (FENCE_RE, TOOL_RE):
        for m in regex.finditer(answer):
            start = m.start() + 1 if answer[m.start()] == "\n" else m.start()
            raw_spans.append((start, m.end()))
    raw_spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e))
    segments: list[tuple[str, str]] = []
    cursor = 0
    for s, e in merged:
        if s > cursor:
            segments.append(("prose", answer[cursor:s]))
        segments.append(("protected", answer[s:e]))
        cursor = e
    if cursor < len(answer):
        segments.append(("prose", answer[cursor:]))
    return segments


def mask_boxed_only(text: str) -> tuple[str, list[str]]:
    spans = _find_boxed_spans(text)
    if not spans:
        return text, []
    placeholders: list[str] = []
    out_parts: list[str] = []
    cursor = 0
    for idx, (s, e) in enumerate(spans):
        out_parts.append(text[cursor:s])
        placeholders.append(text[s:e])
        out_parts.append(f"<<<P{idx}>>>")
        cursor = e
    out_parts.append(text[cursor:])
    return "".join(out_parts), placeholders


def protect_answer(answer: str, *, protect_math: bool = True) -> tuple[str, list[str]]:
    raw_spans: list[tuple[int, int]] = []
    for regex in (FENCE_RE, TOOL_RE):
        for m in regex.finditer(answer):
            start = m.start() + 1 if answer[m.start()] == "\n" else m.start()
            raw_spans.append((start, m.end()))
    raw_spans.extend(_find_boxed_spans(answer))
    if protect_math:
        for regex in (DISPLAY_MATH_RE, INLINE_MATH_RE):
            for m in regex.finditer(answer):
                raw_spans.append((m.start(), m.end()))
    for regex in (INLINE_CODE_RE, FULL_URL_RE):
        for m in regex.finditer(answer):
            raw_spans.append((m.start(), m.end()))
    raw_spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e))
    placeholders: list[str] = []
    out_parts: list[str] = []
    cursor = 0
    for idx, (s, e) in enumerate(merged):
        out_parts.append(answer[cursor:s])
        placeholders.append(answer[s:e])
        out_parts.append(f"<<<P{idx}>>>")
        cursor = e
    out_parts.append(answer[cursor:])
    return "".join(out_parts), placeholders


def restore_answer(rewritten: str, placeholders: list[str]) -> str | None:
    found = re.findall(r"<<<P(\d+)>>>", rewritten)
    expected = [str(i) for i in range(len(placeholders))]
    if found != expected:
        return None
    result = rewritten
    for idx, original in enumerate(placeholders):
        token = f"<<<P{idx}>>>"
        if result.count(token) != 1:
            return None
        result = result.replace(token, original, 1)
    return result


def _structured_prompts(count: int, seed: int = 202) -> list[dict[str, Any]]:
    topics = [
        ("HTTP status codes (200, 400, 401, 404, 500)", "networking"),
        ("SQL JOIN types (INNER, LEFT, RIGHT, FULL)", "databases"),
        ("CPU cache levels (L1, L2, L3)", "hardware"),
        ("Python container types (list, tuple, set, dict)", "python"),
        ("symmetric vs asymmetric encryption", "security"),
        ("TCP vs UDP transport guarantees", "networking"),
        ("process vs thread isolation in an OS", "systems"),
        ("Docker image vs running container", "devops"),
        ("BFS vs DFS graph traversal tradeoffs", "algorithms"),
        ("ACID properties in relational databases", "databases"),
        ("REST vs GraphQL API tradeoffs", "web"),
        ("unit vs integration vs end-to-end tests", "testing"),
        ("stack vs heap memory allocation", "systems"),
        ("floating-point precision vs fixed-point decimals", "numerics"),
        ("UTF-8 vs UTF-16 text encoding", "encoding"),
        ("DNS resolution steps from stub resolver to authoritative server", "networking"),
        ("garbage collection vs reference counting", "languages"),
        ("binary search trees vs hash maps", "algorithms"),
        ("rate limiting algorithms (token bucket vs sliding window)", "systems"),
        ("indexedDB vs localStorage in browsers", "web"),
        ("git commit, branch, tag, and stash", "devtools"),
        ("TLS handshake goals (authentication, key exchange, integrity)", "security"),
        ("SQL normalization vs denormalization", "databases"),
        ("blocking I/O vs async event loops", "concurrency"),
        ("write-through vs write-back caching", "hardware"),
        ("map, filter, and reduce patterns", "programming"),
        ("monotonic vs wall-clock timers", "systems"),
        ("idempotent vs non-idempotent HTTP methods", "web"),
        ("CAP theorem tradeoffs during network partitions", "distributed"),
        ("bloom filter false positives vs false negatives", "algorithms"),
    ]
    templates = [
        (
            "bullets3",
            "Explain {topic} using a short 1-sentence intro followed by exactly 3 bullet points "
            "(each starting with `- `) and a 1-sentence closing takeaway.",
        ),
        (
            "json_summary",
            "First give a 2-sentence plain-language overview of {topic}. Then output a valid "
            "```json block with keys `topic`, `key_points` (array of 3 short strings), and "
            "`common_pitfall` (string). End with 1 plain-language closing sentence.",
        ),
        (
            "compare_two",
            "Write 2 short paragraphs explaining {topic}: paragraph 1 covers core mechanics and "
            "paragraph 2 covers one practical tradeoff and one concrete example.",
        ),
        (
            "checklist4",
            "Give a 1-sentence intro about {topic}, then list exactly 4 numbered rules (`1.` "
            "through `4.`) for engineers working with it, then a 1-sentence wrap-up.",
        ),
    ]
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for t_idx, (topic, domain) in enumerate(topics):
        for kind, tmpl in templates:
            items.append(
                {
                    "id": f"struct-{kind}-{t_idx:03d}",
                    "family": f"struct-{domain}-{t_idx}",
                    "kind": kind,
                    "prompt": tmpl.format(topic=topic),
                    "source": "procedural-structured",
                }
            )
    rng.shuffle(items)
    return items[:count]


def _verify_structured(kind: str, answer: str) -> bool:
    if kind == "bullets3":
        bullets = [ln for ln in answer.splitlines() if ln.strip().startswith("- ")]
        return len(bullets) == 3
    if kind == "checklist4":
        numbered = [ln for ln in answer.splitlines() if re.match(r"^\s*[1-4]\.\s+", ln)]
        return len(numbered) == 4
    if kind == "json_summary":
        m = re.search(r"```json\s*\n([\s\S]*?)\n```", answer)
        if not m:
            return False
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            return False
        return (
            isinstance(obj, dict)
            and {"topic", "key_points", "common_pitfall"} <= set(obj)
            and isinstance(obj["key_points"], list)
            and len(obj["key_points"]) == 3
        )
    if kind == "compare_two":
        paras = [p.strip() for p in answer.split("\n\n") if p.strip()]
        return len(paras) >= 2 and len(answer.split()) >= 30
    return True


def _load_benchmark_ngrams() -> set[tuple[str, ...]]:
    banned: set[tuple[str, ...]] = set()
    for bench in (math500.BENCHMARK, humanevalplus.BENCHMARK, ifeval.IFEVAL):
        for p in bench.load(None, None).problems:
            banned |= ngrams(p.prompt)
    eval_dir = Path("artifacts/pareto-p1/evals")
    for fname in ("mixed_code_160.jsonl", "persona_96.jsonl"):
        path = eval_dir / fname
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    banned |= ngrams(str(json.loads(line)["prompt"]))
    return banned


def _split_from_key(key: str) -> str:
    b = prompt_bucket(key)
    if b < 77:
        return "train"
    if b < 90:
        return "dev"
    return "audit"


def build_candidate_prompts(out_path: Path, seed: int = 77) -> list[dict[str, Any]]:
    banned_ngrams = _load_benchmark_ngrams()
    eval_mc_fams = set()
    mc_path = Path("artifacts/pareto-p1/evals/mixed_code_160.jsonl")
    if mc_path.exists():
        for line in mc_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_mc_fams.add(str(json.loads(line)["meta"]["family"]))
    confirm_fams = set()
    with Path("artifacts/code-bank/validated-evalsplits.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("family"):
                confirm_fams.add(str(r["family"]))

    rng = random.Random(seed)
    code_rows: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    with Path("artifacts/code-bank/validated-stage1.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "train" or not r.get("usable") or r.get("is_class"):
                continue
            if r.get("source") not in ADMITTED_CODE_SOURCES:
                continue
            fam = str(r.get("family") or "")
            names = list(r.get("names") or [])
            if (
                not fam
                or fam in seen_fams
                or fam in eval_mc_fams
                or fam in confirm_fams
                or len(names) != 1
                or not r.get("stub")
                or not r.get("accept")
                or not r.get("verify")
            ):
                continue
            seen_fams.add(fam)
            code_rows.append(r)
    rng.shuffle(code_rows)

    prompts: list[dict[str, Any]] = []
    code_mut = [r for r in code_rows if r.get("mutant")]
    code_rest = [r for r in code_rows if not r.get("mutant")]

    def add_code(rows: list[dict[str, Any]], template: str, limit: int) -> None:
        added = 0
        for r in rows:
            if added >= limit:
                break
            name = str(r["names"][0])
            desc = str(r["description"])
            if template == "explain_code_explain":
                text = format_explain_code_explain(desc, str(r["stub"]), name)
            elif template == "debug_fix_explain":
                text = format_debug_fix_explain(desc, str(r["mutant"]), name)
            else:
                text = format_multiblock(desc, str(r["stub"]), name)
            if (
                ngrams(desc) & banned_ngrams
                or ngrams(str(r["stub"])) & banned_ngrams
                or any(m in text for m in FORBIDDEN_MARKERS)
            ):
                continue
            prompts.append(
                {
                    "id": f"code-{template[:3]}-{r['id']}",
                    "domain": "code",
                    "template": template,
                    "split": _split_from_key(str(r["family"])),
                    "source": str(r["source"]),
                    "family": str(r["family"]),
                    "prompt": text,
                    "meta": {
                        "entry_point": name,
                        "template": template,
                        "imports": list(r.get("imports") or []),
                        "accept": list(r["accept"]),
                        "verify": list(r["verify"]),
                    },
                }
            )
            added += 1

    add_code(code_mut[:280], "debug_fix_explain", 240)
    used_code = {r["id"] for r in code_mut[:280]}
    rem_code = [r for r in (*code_mut[280:], *code_rest) if r["id"] not in used_code]
    add_code(rem_code[:650], "explain_code_explain", 560)
    add_code(rem_code[650:980], "multiblock", 260)

    for item in generate_procedural_math(340, seed=101):
        if ngrams(item["prompt"]) & banned_ngrams:
            continue
        prompts.append(
            {
                "id": item["id"],
                "domain": "math",
                "template": item["family"],
                "split": _split_from_key(item["id"]),
                "source": "procedural-math",
                "family": item["family"],
                "prompt": item["prompt"],
                "meta": {"answer": item["answer"]},
            }
        )

    ds = load_dataset("OpenAssistant/oasst2", split="train")
    chat_cands: list[dict[str, Any]] = []
    seen_chat: set[str] = set()
    for row in ds:
        if (
            row.get("parent_id") is not None
            or row.get("lang") != "en"
            or row.get("role") != "prompter"
            or row.get("deleted")
        ):
            continue
        text = str(row.get("text") or "").strip()
        if not 35 <= len(text) <= 350 or "```" in text or URL_RE.search(text):
            continue
        if any(m in text for m in FORBIDDEN_MARKERS):
            continue
        b = prompt_bucket(text)
        if b < 15:
            continue
        key = " ".join(text.casefold().split())
        if key in seen_chat or (ngrams(text) & banned_ngrams):
            continue
        seen_chat.add(key)
        split = "train" if b < 78 else ("dev" if b < 90 else "audit")
        chat_cands.append(
            {
                "id": f"chat-oasst2-{row['message_id']}",
                "domain": "chat",
                "template": "oasst2",
                "split": split,
                "source": "OpenAssistant/oasst2",
                "family": f"oasst2-{row['message_id']}",
                "prompt": text,
                "meta": {},
            }
        )
    rng.shuffle(chat_cands)
    prompts.extend(chat_cands[:320])

    for item in _structured_prompts(120, seed=202):
        if ngrams(item["prompt"]) & banned_ngrams:
            continue
        prompts.append(
            {
                "id": item["id"],
                "domain": "structured",
                "template": item["kind"],
                "split": _split_from_key(item["family"]),
                "source": item["source"],
                "family": item["family"],
                "prompt": item["prompt"],
                "meta": {"kind": item["kind"]},
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")
    return prompts


class LlamaServer:
    def __init__(
        self, gguf: Path, port: int, ctx: int, parallel: int, log_path: Path | None = None
    ) -> None:
        self.gguf = gguf
        self.port = port
        self.ctx = ctx
        self.parallel = parallel
        self.log_path = log_path
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    def __enter__(self) -> LlamaServer:
        cmd = [
            str(LLAMA_SERVER),
            "-m",
            str(self.gguf),
            "-ngl",
            "99",
            "-c",
            str(self.ctx),
            "-np",
            str(self.parallel),
            "--port",
            str(self.port),
            "--host",
            "127.0.0.1",
        ]
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("wb")
            stderr_target: Any = self._log_file
        else:
            stderr_target = subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_target)
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early ({self.proc.returncode}) for {self.gguf}"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except Exception:
                time.sleep(1.0)
        raise RuntimeError(f"llama-server failed to start for {self.gguf}")

    def complete(
        self,
        prompt: str,
        *,
        n_predict: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "cache_prompt": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return dict(json.loads(r.read().decode("utf-8")))

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._log_file is not None:
            self._log_file.close()


def generate_onpolicy_candidates(
    prompts: list[dict[str, Any]], out_path: Path, *, max_gen_tokens: int = 4096
) -> list[dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r
    todo = [p for p in prompts if p["id"] not in done]
    if not todo:
        return [done[p["id"]] for p in prompts if p["id"] in done]

    with (
        LlamaServer(
            QWEN4B_GGUF, 8181, ctx=32768, parallel=8, log_path=out_path.parent / "llama_4b.log"
        ) as srv,
        out_path.open("a", encoding="utf-8") as stream,
    ):

        def run_one(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, item = idx_item
            raw_prompt = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
            res = srv.complete(
                raw_prompt,
                n_predict=max_gen_tokens,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                seed=1000 + idx,
            )
            return {
                **item,
                "raw_response": str(res.get("content") or ""),
                "stop_type": str(res.get("stop_type") or ""),
                "tokens_predicted": int(res.get("tokens_predicted") or 0),
            }

        with ThreadPoolExecutor(max_workers=8) as pool:
            for rec in pool.map(run_one, enumerate(todo)):
                done[rec["id"]] = rec
                print(json.dumps(rec), file=stream, flush=True)
    return [done[p["id"]] for p in prompts if p["id"] in done]


def verify_candidates(
    candidates: list[dict[str, Any]], out_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    code_items: list[dict[str, Any]] = []
    math_items: list[dict[str, Any]] = []
    other_items: list[dict[str, Any]] = []
    stats: dict[str, dict[str, int]] = {}

    for c in candidates:
        dom = c["domain"]
        d = stats.setdefault(dom, {"candidates": 0, "finished": 0, "verified": 0})
        d["candidates"] += 1
        resp = str(c["raw_response"])
        if c.get("stop_type") not in {"stop", "eos"} or THINK_CLOSE not in resp:
            continue
        head, _, tail = resp.partition(THINK_CLOSE)
        thinking = head.removeprefix("<think>").strip()
        answer = tail.strip()
        if not thinking or not answer:
            continue
        if any(m in thinking or m in answer for m in FORBIDDEN_MARKERS):
            continue
        try:
            protected_blocks(answer)
        except ValueError:
            continue
        d["finished"] += 1
        enriched = {**c, "thinking": thinking, "base_answer": answer}
        if dom == "code":
            code_items.append(enriched)
        elif dom == "math":
            math_items.append(enriched)
        else:
            other_items.append(enriched)

    verified: list[dict[str, Any]] = []
    if code_items:
        probs = [Problem("mixed_code", c["id"], c["prompt"], c["meta"]) for c in code_items]
        resps = {c["id"]: c["raw_response"] for c in code_items}
        scores = score_tasks(probs, resps, workers=4, min_prose_words=6)
        for c, s in zip(code_items, scores, strict=True):
            if s.passed:
                stats["code"]["verified"] += 1
                verified.append({**c, "verified_kind": "mechanical"})

    if math_items:
        probs = [Problem("math500", c["id"], c["prompt"], c["meta"]) for c in math_items]
        resps = {c["id"]: c["raw_response"] for c in math_items}
        scores = math500.BENCHMARK.score(probs, resps, out_dir / "_verify_math", 4)
        for c, s in zip(math_items, scores, strict=True):
            if s.passed and s.detail.get("boxed"):
                stats["math"]["verified"] += 1
                verified.append({**c, "verified_kind": "mechanical"})

    for c in other_items:
        dom = c["domain"]
        if dom == "structured":
            if _verify_structured(str(c["meta"]["kind"]), c["base_answer"]):
                stats["structured"]["verified"] += 1
                verified.append({**c, "verified_kind": "mechanical"})
        elif len(c["base_answer"].split()) >= 35:
            stats["chat"]["verified"] += 1
            verified.append({**c, "verified_kind": "clean_finish"})

    return verified, stats


def rewrite_and_filter(
    verified: list[dict[str, Any]],
    persona: str,
    out_dir: Path,
    *,
    max_seq_tokens: int = 5120,
) -> dict[str, Any]:
    tok: Any = AutoTokenizer.from_pretrained(QWEN4B_TOK, local_files_only=True)
    raw_rewrites_path = out_dir / f"rewrites_{persona}_v2.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if raw_rewrites_path.exists():
        for line in raw_rewrites_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r

    min_adherence = 0.35 if persona == "ultra-terse" else 0.40
    todo = [v for v in verified if v["id"] not in done]
    if todo:
        instruction = REWRITE_INSTRUCTIONS[persona]
        with (
            LlamaServer(
                QWEN14B_GGUF,
                8182,
                ctx=16384,
                parallel=4,
                log_path=out_dir / f"llama_14b_{persona}.log",
            ) as srv,
            raw_rewrites_path.open("a", encoding="utf-8") as stream,
        ):

            def _rewrite_segment(
                seg: str,
                *,
                temp: float,
                seed: int,
                extra_nudge: str = "",
            ) -> str | None:
                masked, boxed = mask_boxed_only(seg)
                if not masked.strip():
                    return seg
                user_msg = f"{instruction}{extra_nudge}\n\nProse to rewrite:\n{masked.strip()}"
                raw_prompt = (
                    f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                res = srv.complete(
                    raw_prompt,
                    n_predict=1024,
                    temperature=temp,
                    top_p=0.9,
                    top_k=20,
                    seed=seed,
                )
                out = str(res.get("content") or "").strip()
                if not out or "```" in out or "~~~" in out or "<tool_call>" in out:
                    return None
                if boxed:
                    return restore_answer(out, boxed)
                return out

            def _assemble(
                segments: list[tuple[str, str]], temp: float, base_seed: int, nudge: str = ""
            ) -> str | None:
                parts: list[str] = []
                for s_idx, (kind, text) in enumerate(segments):
                    if kind == "protected":
                        parts.append(text)
                    elif text.strip():
                        rw = _rewrite_segment(
                            text, temp=temp, seed=base_seed + s_idx * 17, extra_nudge=nudge
                        )
                        if rw is None:
                            return None
                        parts.append(rw)
                return "\n\n".join(parts)

            def rw_one(idx_item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
                idx, item = idx_item
                segments = split_protected_segments(item["base_answer"])
                prot = [t for k, t in segments if k == "protected"]
                restored = _assemble(segments, temp=0.65, base_seed=5000 + idx * 101)
                if restored is not None:
                    sp = split_response(
                        "<think>\n" + item["thinking"] + "\n</think>\n\n" + restored
                    )
                    if score_persona(persona, sp.prose)["adherence"] < min_adherence:
                        nudge = (
                            "\nIMPORTANT: Your rewrite MUST clearly sound like the target voice "
                            "with at least 3 distinct natural slang markers while keeping all "
                            "facts and `<<<P0>>>` placeholders intact."
                        )
                        retry = _assemble(
                            segments, temp=0.8, base_seed=90000 + idx * 101, nudge=nudge
                        )
                        if retry is not None:
                            sp2 = split_response(
                                "<think>\n" + item["thinking"] + "\n</think>\n\n" + retry
                            )
                            if (
                                score_persona(persona, sp2.prose)["adherence"]
                                > score_persona(persona, sp.prose)["adherence"]
                            ):
                                restored = retry
                return {
                    **item,
                    "rewritten_answer": restored,
                    "placeholder_count": len(prot),
                    "protected_sha256": hashlib.sha256(
                        json.dumps(prot).encode("utf-8")
                    ).hexdigest(),
                }

            with ThreadPoolExecutor(max_workers=4) as pool:
                for rec in pool.map(rw_one, enumerate(todo)):
                    done[rec["id"]] = rec
                    print(json.dumps(rec), file=stream, flush=True)

    candidates = [done[v["id"]] for v in verified if v["id"] in done]
    cand_think_lens = [
        len(tok.encode(str(c["thinking"]), add_special_tokens=False)) for c in candidates
    ]
    pre_accepted: list[dict[str, Any]] = []
    reject_reasons: dict[str, int] = {}

    def bump(reason: str) -> None:
        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1

    for c in candidates:
        ans = c.get("rewritten_answer")
        if not isinstance(ans, str) or not ans.strip():
            bump("placeholder_or_empty")
            continue
        if any(m in ans for m in FORBIDDEN_MARKERS):
            bump("forbidden_marker")
            continue
        try:
            orig_blocks = protected_blocks(c["base_answer"])
            new_blocks = protected_blocks(ans)
        except ValueError:
            bump("unclosed_block")
            continue
        if orig_blocks != new_blocks:
            bump("protected_blocks_changed")
            continue
        try:
            ex = Example(
                id=c["id"],
                split=c["split"],
                source=f"{c['source']}:{c['domain']}:{persona}",
                prompt=c["prompt"],
                thinking=c["thinking"],
                answer=ans,
            )
            seq = sequence(ex, tok)
        except ValueError:
            bump("example_validation")
            continue
        if len(seq.ids) > max_seq_tokens:
            bump("over_max_tokens")
            continue
        prose_toks = sum(1 for m in seq.modes[seq.prompt_length - 1 : -1] if m == Mode.PROSE)
        think_toks = sum(1 for m in seq.modes[seq.prompt_length - 1 : -1] if m == Mode.THINK)
        tech_toks = sum(1 for m in seq.modes[seq.prompt_length - 1 : -1] if m == Mode.TECHNICAL)
        if prose_toks < 8:
            bump("too_few_prose_tokens")
            continue
        spans = split_response(f"<think>\n{c['thinking']}\n</think>\n\n{ans}")
        p_score = score_persona(persona, spans.prose)
        if p_score["adherence"] < min_adherence:
            bump("low_persona_adherence")
            continue
        pre_accepted.append(
            {
                **c,
                "seq_tokens": len(seq.ids),
                "prose_tokens": prose_toks,
                "think_tokens": think_toks,
                "technical_tokens": tech_toks,
                "persona_adherence": p_score["adherence"],
                "prose_words": p_score["words"],
            }
        )

    code_chk = [c for c in pre_accepted if c["domain"] == "code"]
    math_chk = [c for c in pre_accepted if c["domain"] == "math"]
    code_ok: set[str] = set()
    if code_chk:
        probs = [Problem("mixed_code", c["id"], c["prompt"], c["meta"]) for c in code_chk]
        resps = {
            c["id"]: f"<think>\n{c['thinking']}\n</think>\n\n{c['rewritten_answer']}"
            for c in code_chk
        }
        min_w = 4 if persona == "ultra-terse" else 6
        for c, s in zip(
            code_chk, score_tasks(probs, resps, workers=4, min_prose_words=min_w), strict=True
        ):
            if s.passed:
                code_ok.add(c["id"])
            else:
                bump("post_rewrite_code_fail")
    math_ok: set[str] = set()
    if math_chk:
        probs = [Problem("math500", c["id"], c["prompt"], c["meta"]) for c in math_chk]
        resps = {
            c["id"]: f"<think>\n{c['thinking']}\n</think>\n\n{c['rewritten_answer']}"
            for c in math_chk
        }
        for c, s in zip(
            math_chk,
            math500.BENCHMARK.score(probs, resps, out_dir / "_post_math", 4),
            strict=True,
        ):
            if s.passed:
                math_ok.add(c["id"])
            else:
                bump("post_rewrite_math_fail")

    accepted: list[dict[str, Any]] = []
    for c in pre_accepted:
        if c["domain"] == "code" and c["id"] not in code_ok:
            continue
        if c["domain"] == "math" and c["id"] not in math_ok:
            continue
        if c["domain"] == "structured" and not _verify_structured(
            str(c["meta"]["kind"]), c["rewritten_answer"]
        ):
            bump("post_rewrite_struct_fail")
            continue
        accepted.append(c)

    rng = random.Random(303)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "audit": []}
    for c in accepted:
        by_split[c["split"]].append(c)
    for items in by_split.values():
        rng.shuffle(items)

    def _select_balanced(
        items: list[dict[str, Any]], quotas: dict[str, int], total: int
    ) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            buckets.setdefault(item["domain"], []).append(item)
        chosen: list[dict[str, Any]] = []
        leftovers: list[dict[str, Any]] = []
        for dom, quota in quotas.items():
            pool = buckets.pop(dom, [])
            chosen.extend(pool[:quota])
            leftovers.extend(pool[quota:])
        for pool in buckets.values():
            leftovers.extend(pool)
        rng.shuffle(leftovers)
        if len(chosen) < total:
            chosen.extend(leftovers[: total - len(chosen)])
        rng.shuffle(chosen)
        return chosen[:total]

    def to_row(c: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": c["id"],
            "split": c["split"],
            "source": f"{c['source']}:{c['domain']}:{persona}",
            "prompt": c["prompt"],
            "thinking": c["thinking"],
            "answer": c["rewritten_answer"],
        }

    train_sel = _select_balanced(
        by_split["train"], {"code": 360, "math": 176, "chat": 160, "structured": 72}, 768
    )
    dev_sel = _select_balanced(
        by_split["dev"], {"code": 60, "math": 28, "chat": 28, "structured": 12}, 128
    )
    audit_sel = by_split["audit"][:100]
    full_rows = [to_row(c) for c in (*train_sel, *dev_sel, *audit_sel)]
    small_rows = [to_row(c) for c in (*train_sel[:128], *dev_sel[:64])]

    full_path = out_dir / f"dataset_{persona}.jsonl"
    small_path = out_dir / f"dataset_{persona}_128.jsonl"
    audit_path = out_dir / f"audit_{persona}_100.jsonl"
    full_path.write_text("".join(json.dumps(r) + "\n" for r in full_rows), encoding="utf-8")
    small_path.write_text("".join(json.dumps(r) + "\n" for r in small_rows), encoding="utf-8")
    read_examples(full_path)
    read_examples(small_path)

    audit_pool = sorted(accepted, key=lambda x: x["seq_tokens"])
    stratified = (
        audit_pool[:20] + audit_pool[-20:] + rng.sample(audit_pool, min(60, len(audit_pool)))
    )
    seen_a: set[str] = set()
    audit_dump: list[dict[str, Any]] = []
    for c in stratified:
        if c["id"] not in seen_a and len(audit_dump) < 100:
            seen_a.add(c["id"])
            audit_dump.append(
                {
                    "id": c["id"],
                    "domain": c["domain"],
                    "split": c["split"],
                    "seq_tokens": c["seq_tokens"],
                    "prose_tokens": c["prose_tokens"],
                    "think_tokens": c["think_tokens"],
                    "persona_adherence": c["persona_adherence"],
                    "prompt": c["prompt"],
                    "base_answer": c["base_answer"],
                    "rewritten_answer": c["rewritten_answer"],
                }
            )
    audit_path.write_text("".join(json.dumps(r) + "\n" for r in audit_dump), encoding="utf-8")

    dom_counts: dict[str, int] = {}
    for c in train_sel:
        dom_counts[c["domain"]] = dom_counts.get(c["domain"], 0) + 1

    summary = {
        "persona": persona,
        "full_path": str(full_path),
        "small_path": str(small_path),
        "audit_path": str(audit_path),
        "splits": {"train": len(train_sel), "dev": len(dev_sel), "audit": len(audit_sel)},
        "accepted_total": len(accepted),
        "train_domains": dom_counts,
        "train_prose_tokens": sum(c["prose_tokens"] for c in train_sel),
        "train_think_tokens": sum(c["think_tokens"] for c in train_sel),
        "train_technical_tokens": sum(c["technical_tokens"] for c in train_sel),
        "candidate_mean_think_tokens": sum(cand_think_lens) / max(1, len(cand_think_lens)),
        "mean_train_seq_tokens": sum(c["seq_tokens"] for c in train_sel) / max(1, len(train_sel)),
        "mean_train_think_tokens": sum(c["think_tokens"] for c in train_sel)
        / max(1, len(train_sel)),
        "mean_train_adherence": sum(c["persona_adherence"] for c in train_sel)
        / max(1, len(train_sel)),
        "reject_reasons": reject_reasons,
    }
    (out_dir / f"stats_{persona}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified on-policy Phase 1 Writer dataset")
    parser.add_argument("--persona", choices=["toddler", "ultra-terse", "genz"], default="toddler")
    parser.add_argument("--out", type=Path, default=Path("artifacts/pareto-p1/data"))
    parser.add_argument("--max-seq-tokens", type=int, default=5120)
    parser.add_argument("--prompts-only", action="store_true")
    parser.add_argument("--candidates-only", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    prompts_path = args.out / "prompts.jsonl"
    if prompts_path.exists():
        prompts = [
            json.loads(ln)
            for ln in prompts_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    else:
        prompts = build_candidate_prompts(prompts_path)
    if args.prompts_only:
        doms: dict[str, int] = {}
        splits: dict[str, int] = {}
        for p in prompts:
            doms[p["domain"]] = doms.get(p["domain"], 0) + 1
            splits[p["split"]] = splits.get(p["split"], 0) + 1
        print(json.dumps({"total": len(prompts), "domains": doms, "splits": splits}, indent=2))
        return
    cands = generate_onpolicy_candidates(prompts, args.out / "candidates_4b.jsonl")
    verified, verify_stats = verify_candidates(cands, args.out)
    (args.out / "verify_stats.json").write_text(
        json.dumps(verify_stats, indent=2), encoding="utf-8"
    )
    if args.candidates_only:
        print(json.dumps({"verified_total": len(verified), "verify_stats": verify_stats}, indent=2))
        return
    summary = rewrite_and_filter(
        verified, args.persona, args.out, max_seq_tokens=args.max_seq_tokens
    )
    print(json.dumps({"verify_stats": verify_stats, "dataset": summary}, indent=2))


if __name__ == "__main__":
    main()
