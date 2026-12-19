from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

from transformers import AutoTokenizer

from chained_transformer.data import FORBIDDEN_MARKERS, Example, Tokenizer, read_examples, sequence
from chained_transformer.modes import THINK_CLOSE, Mode, protected_blocks
from evals import math500
from evals.mixed_code import (
    format_debug_fix_explain,
    format_explain_code_explain,
    score_tasks,
)
from evals.types import Problem
from tools.build_eval_suites import ADMITTED_CODE_SOURCES, ngrams, prompt_bucket
from tools.build_phase1_data import (
    QWEN4B_GGUF,
    QWEN4B_TOK,
    LlamaServer,
    _load_benchmark_ngrams,
)
from tools.procedural_math import generate_procedural_math

CONCISE_SYSTEM = (
    "Think clearly and concisely inside <think>...</think> without repeating checks "
    "you already verified. Give a complete, accurate final answer."
)


def _split_think(key: str) -> str:
    return "train" if prompt_bucket(key) < 84 else "dev"


def build_thinker_prompts(
    out_path: Path, *, math_count: int = 240, code_count: int = 240, seed: int = 303
) -> list[dict[str, Any]]:
    banned_ngrams = _load_benchmark_ngrams()
    eval_mc_fams: set[str] = set()
    mc_path = Path("artifacts/pareto-p1/evals/mixed_code_160.jsonl")
    if mc_path.exists():
        for line in mc_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_mc_fams.add(str(json.loads(line)["meta"]["family"]))
    confirm_fams: set[str] = set()
    with Path("artifacts/code-bank/validated-evalsplits.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("family"):
                confirm_fams.add(str(r["family"]))

    p1_code_fams: set[str] = set()
    p1_prompts = Path("artifacts/pareto-p1/data/prompts.jsonl")
    if p1_prompts.exists():
        for line in p1_prompts.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("domain") == "code" and rec.get("family"):
                    p1_code_fams.add(str(rec["family"]))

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
                or fam in p1_code_fams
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

    def add_code(rows: list[dict[str, Any]], template: str, limit: int) -> set[str]:
        used: set[str] = set()
        for r in rows:
            if len(used) >= limit:
                break
            name = str(r["names"][0])
            desc = str(r["description"])
            text = (
                format_debug_fix_explain(desc, str(r["mutant"]), name)
                if template == "debug_fix_explain"
                else format_explain_code_explain(desc, str(r["stub"]), name)
            )
            if (
                ngrams(desc) & banned_ngrams
                or ngrams(str(r["stub"])) & banned_ngrams
                or any(m in text for m in FORBIDDEN_MARKERS)
            ):
                continue
            used.add(str(r["id"]))
            prompts.append(
                {
                    "id": f"p2-code-{template[:3]}-{r['id']}",
                    "domain": "code",
                    "template": template,
                    "split": _split_think(str(r["family"])),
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
        return used

    debug_n = code_count // 4
    used_debug = add_code(code_mut, "debug_fix_explain", debug_n)
    rem = [r for r in (*code_mut, *code_rest) if str(r["id"]) not in used_debug]
    add_code(rem, "explain_code_explain", code_count - len(used_debug))

    for item in generate_procedural_math(math_count, seed=seed):
        if ngrams(item["prompt"]) & banned_ngrams:
            continue
        prompts.append(
            {
                "id": f"p2-{item['id']}",
                "domain": "math",
                "template": item["family"],
                "split": _split_think(item["id"]),
                "source": "procedural-math",
                "family": item["family"],
                "prompt": item["prompt"],
                "meta": {"answer": item["answer"]},
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")
    return prompts


def generate_thinker_draws(
    prompts: list[dict[str, Any]],
    out_path: Path,
    *,
    draws: int = 3,
    max_gen_tokens: int = 2560,
) -> list[dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[str(r["draw_id"])] = r

    jobs: list[tuple[int, int, dict[str, Any], str | None]] = []
    for idx, item in enumerate(prompts):
        for k in range(draws):
            draw_id = f"{item['id']}__d{k}"
            if draw_id in done:
                continue
            sys_prompt = None if k == 0 else CONCISE_SYSTEM
            jobs.append((idx, k, item, sys_prompt))

    if jobs:
        with (
            LlamaServer(
                QWEN4B_GGUF,
                8183,
                ctx=32768,
                parallel=8,
                log_path=out_path.parent / "llama_4b_think.log",
            ) as srv,
            out_path.open("a", encoding="utf-8") as stream,
        ):

            def run_one(job: tuple[int, int, dict[str, Any], str | None]) -> dict[str, Any]:
                idx, k, item, sys_prompt = job
                prefix = (
                    f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                    if sys_prompt is not None
                    else ""
                )
                raw_prompt = (
                    f"{prefix}<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                )
                res = srv.complete(
                    raw_prompt,
                    n_predict=max_gen_tokens,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    seed=10000 * (k + 1) + idx,
                )
                return {
                    **item,
                    "draw_id": f"{item['id']}__d{k}",
                    "draw_index": k,
                    "guided": sys_prompt is not None,
                    "raw_response": str(res.get("content") or ""),
                    "stop_type": str(res.get("stop_type") or ""),
                    "tokens_predicted": int(res.get("tokens_predicted") or 0),
                }

            with ThreadPoolExecutor(max_workers=8) as pool:
                total_jobs = len(jobs)
                for completed, rec in enumerate(pool.map(run_one, jobs), 1):
                    done[str(rec["draw_id"])] = rec
                    print(json.dumps(rec), file=stream, flush=True)
                    if completed % 25 == 0 or completed == total_jobs:
                        print(f"draws={completed}/{total_jobs}", flush=True)

    ordered: list[dict[str, Any]] = []
    for item in prompts:
        for k in range(draws):
            draw_id = f"{item['id']}__d{k}"
            if draw_id in done:
                ordered.append(done[draw_id])
    return ordered


def select_shortest_verified(
    draws: list[dict[str, Any]],
    out_dir: Path,
    *,
    min_think_tokens: int = 60,
    max_think_tokens: int = 1800,
    max_seq_tokens: int = 3584,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tok = cast(Tokenizer, AutoTokenizer.from_pretrained(QWEN4B_TOK, local_files_only=True))
    code_draws: list[dict[str, Any]] = []
    math_draws: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "total_draws": len(draws),
        "parsed": 0,
        "verified_draws": 0,
        "by_domain": {},
    }

    for rec in draws:
        resp = str(rec.get("raw_response") or "")
        if rec.get("stop_type") not in {"stop", "eos"} or THINK_CLOSE not in resp:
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
        ex = Example(
            id=str(rec["draw_id"]),
            split=str(rec["split"]),
            source=str(rec["source"]),
            prompt=str(rec["prompt"]),
            thinking=thinking,
            answer=answer,
            system=None,
        )
        seq = sequence(ex, tok)
        if len(seq.ids) > max_seq_tokens:
            continue
        think_tok = sum(1 for m in seq.modes[seq.prompt_length - 1 : -1] if m == Mode.THINK)
        prose_tok = sum(1 for m in seq.modes[seq.prompt_length - 1 : -1] if m == Mode.PROSE)
        if not (min_think_tokens <= think_tok <= max_think_tokens) or prose_tok < 4:
            continue
        parsed = {
            **rec,
            "thinking": thinking,
            "answer": answer,
            "think_tokens": think_tok,
            "seq_tokens": len(seq.ids),
        }
        stats["parsed"] += 1
        if rec["domain"] == "code":
            code_draws.append(parsed)
        elif rec["domain"] == "math":
            math_draws.append(parsed)

    verified_by_id: dict[str, list[dict[str, Any]]] = {}

    if code_draws:
        problems = [
            Problem("mixed_code", str(c["draw_id"]), str(c["prompt"]), dict(c["meta"]))
            for c in code_draws
        ]
        resps = {str(c["draw_id"]): str(c["raw_response"]) for c in code_draws}
        scores = score_tasks(problems, resps, workers=4, min_prose_words=6)
        passed = {s.task_id for s in scores if s.passed}
        for c in code_draws:
            if str(c["draw_id"]) in passed:
                verified_by_id.setdefault(str(c["id"]), []).append(c)

    if math_draws:
        problems = [
            Problem("math500", str(c["draw_id"]), str(c["prompt"]), dict(c["meta"]))
            for c in math_draws
        ]
        resps = {str(c["draw_id"]): str(c["raw_response"]) for c in math_draws}
        grade_dir = out_dir / "_math_verify"
        grade_dir.mkdir(parents=True, exist_ok=True)
        scores = math500.BENCHMARK.score(problems, resps, grade_dir, 4)
        passed = {s.task_id for s in scores if s.passed}
        for c in math_draws:
            if str(c["draw_id"]) in passed:
                verified_by_id.setdefault(str(c["id"]), []).append(c)

    selected: list[dict[str, Any]] = []
    unprompted_think: list[int] = []
    selected_think: list[int] = []
    guided_picks = 0

    for pid in sorted(verified_by_id):
        group = verified_by_id[pid]
        stats["verified_draws"] += len(group)
        best = min(group, key=lambda r: int(r["think_tokens"]))
        unp = [int(r["think_tokens"]) for r in group if not r.get("guided")]
        if unp:
            unprompted_think.append(min(unp))
        selected_think.append(int(best["think_tokens"]))
        if best.get("guided"):
            guided_picks += 1
        dom = str(best["domain"])
        stats["by_domain"][dom] = stats["by_domain"].get(dom, 0) + 1
        selected.append(
            {
                "id": str(best["id"]),
                "split": str(best["split"]),
                "source": f"{best['source']}:{dom}:think",
                "prompt": str(best["prompt"]),
                "thinking": str(best["thinking"]),
                "answer": str(best["answer"]),
                "think_tokens": int(best["think_tokens"]),
                "seq_tokens": int(best["seq_tokens"]),
            }
        )

    dataset_rows = [
        {
            "id": r["id"],
            "split": r["split"],
            "source": r["source"],
            "prompt": r["prompt"],
            "thinking": r["thinking"],
            "answer": r["answer"],
        }
        for r in selected
    ]
    out_path = out_dir / "dataset_think.jsonl"
    out_path.write_text("".join(json.dumps(r) + "\n" for r in dataset_rows), encoding="utf-8")
    validated = read_examples(out_path)

    split_counts: dict[str, int] = {}
    for ex in validated:
        split_counts[ex.split] = split_counts.get(ex.split, 0) + 1
    stats.update(
        {
            "dataset_path": str(out_path),
            "selected_problems": len(selected),
            "splits": split_counts,
            "guided_picks": guided_picks,
            "mean_selected_think_tokens": sum(selected_think) / max(1, len(selected_think)),
            "mean_unprompted_verified_think_tokens": (
                sum(unprompted_think) / max(1, len(unprompted_think))
            ),
            "mean_seq_tokens": sum(r["seq_tokens"] for r in selected) / max(1, len(selected)),
        }
    )
    (out_dir / "stats_think.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return selected, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 2 concise verified Thinker dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/pareto-p2/data"))
    parser.add_argument("--math-count", type=int, default=240)
    parser.add_argument("--code-count", type=int, default=240)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--max-gen-tokens", type=int, default=2560)
    parser.add_argument("--min-think-tokens", type=int, default=60)
    parser.add_argument("--max-think-tokens", type=int, default=1800)
    parser.add_argument("--max-seq-tokens", type=int, default=3584)
    parser.add_argument("--seed", type=int, default=303)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = args.out_dir / "prompts_think.jsonl"
    if prompts_path.exists():
        prompts = [
            json.loads(line)
            for line in prompts_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        prompts = build_thinker_prompts(
            prompts_path,
            math_count=args.math_count,
            code_count=args.code_count,
            seed=args.seed,
        )
    draws = generate_thinker_draws(
        prompts,
        args.out_dir / "candidates_think.jsonl",
        draws=args.draws,
        max_gen_tokens=args.max_gen_tokens,
    )
    _, stats = select_shortest_verified(
        draws,
        args.out_dir,
        min_think_tokens=args.min_think_tokens,
        max_think_tokens=args.max_think_tokens,
        max_seq_tokens=args.max_seq_tokens,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
