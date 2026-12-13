from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from evals.mixed_code import (
    format_debug_fix_explain,
    format_explain_code_explain,
    format_multiblock,
    load_tasks,
    score_tasks,
)

ADMITTED_CODE_SOURCES = frozenset({"oci-generic", "self-oss"})
URL_RE = re.compile(r"https?://|www\.", re.I)


def prompt_bucket(text: str) -> int:
    norm = " ".join(text.casefold().split())
    return int(hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8], 16) % 100


def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.casefold())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_train_families(path: Path) -> set[str]:
    fams: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == "train" and row.get("family"):
                fams.add(str(row["family"]))
    return fams


def build_mixed_code(
    evalsplits_path: Path,
    train_stage1_path: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    train_fams = load_train_families(train_stage1_path)
    candidates: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    with evalsplits_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") != "heldout" or not row.get("usable"):
                continue
            if row.get("source") not in ADMITTED_CODE_SOURCES:
                continue
            if row.get("is_class"):
                continue
            fam = str(row.get("family", ""))
            if not fam or fam in train_fams or fam in seen_fams:
                continue
            names = list(row.get("names") or [])
            if len(names) != 1 or not row.get("stub") or not row.get("reference"):
                continue
            if not row.get("accept") or not row.get("verify"):
                continue
            seen_fams.add(fam)
            candidates.append(row)
    rng = random.Random(seed)
    rng.shuffle(candidates)

    def make_entry(row: dict[str, Any], template: str) -> dict[str, Any]:
        name = str(row["names"][0])
        desc = str(row["description"])
        if template == "explain_code_explain":
            prompt = format_explain_code_explain(desc, str(row["stub"]), name)
        elif template == "debug_fix_explain":
            prompt = format_debug_fix_explain(desc, str(row["mutant"]), name)
        else:
            prompt = format_multiblock(desc, str(row["stub"]), name)
        return {
            "task_id": f"mc-{template[:3]}-{row['id']}",
            "prompt": prompt,
            "meta": {
                "id": row["id"],
                "source": row["source"],
                "licence": row["licence"],
                "family": row["family"],
                "template": template,
                "entry_point": name,
                "imports": list(row.get("imports") or []),
                "accept": list(row["accept"]),
                "verify": list(row["verify"]),
                "reference": str(row["reference"]),
                "mutant": str(row.get("mutant") or ""),
            },
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_entries = [make_entry(r, "explain_code_explain") for r in candidates]
    probe_path = out_dir / "_probe.jsonl"
    probe_path.write_text("".join(json.dumps(e) + "\n" for e in probe_entries), encoding="utf-8")
    probe_loaded = load_tasks(probe_path)
    probe_ref = {
        p.task_id: (
            "<think>\nPlan.\n</think>\n\n"
            "We solve this cleanly step by step with straightforward logic.\n"
            f"```python\n{str(p.meta['reference']).strip()}\n```\n"
            "This runs efficiently and handles the main edge cases reliably."
        )
        for p in probe_loaded.problems
    }
    probe_mut: dict[str, str] = {}
    for p in probe_loaded.problems:
        fallback = f"def {p.meta['entry_point']}(*a, **kw):\n    return None"
        mut_body = str(p.meta.get("mutant") or fallback)
        probe_mut[p.task_id] = (
            "<think>\nPlan.\n</think>\n\n"
            "We inspect the buggy code and provide a candidate implementation below.\n"
            f"```python\n{mut_body}\n```\n"
            "This concludes the explanation of the implementation and edge behavior."
        )
    ref_ok = {
        s.task_id for s in score_tasks(probe_loaded.problems, probe_ref, workers=4) if s.passed
    }
    mut_ok = {
        s.task_id for s in score_tasks(probe_loaded.problems, probe_mut, workers=4) if s.passed
    }
    probe_path.unlink()
    clean = [
        r
        for r, e in zip(candidates, probe_entries, strict=True)
        if e["task_id"] in ref_ok and e["task_id"] not in mut_ok
    ]
    with_mutant = [r for r in clean if r.get("mutant")]
    without_mutant = [r for r in clean if not r.get("mutant")]
    if len(with_mutant) < 40 or len(clean) < 160:
        raise RuntimeError(
            f"insufficient verified heldout candidates: clean={len(clean)}, "
            f"mutants={len(with_mutant)}"
        )
    debug_rows = with_mutant[:40]
    used_ids = {r["id"] for r in debug_rows}
    rest = [r for r in (*with_mutant[40:], *without_mutant) if r["id"] not in used_ids]
    explain_rows = rest[:80]
    multi_rows = rest[80:120]

    all_entries = (
        [make_entry(r, "explain_code_explain") for r in explain_rows]
        + [make_entry(r, "debug_fix_explain") for r in debug_rows]
        + [make_entry(r, "multiblock") for r in multi_rows]
    )
    screen_entries = all_entries[:16] + all_entries[80:88] + all_entries[120:128]
    full_path = out_dir / "mixed_code_160.jsonl"
    screen_path = out_dir / "mixed_code_32.jsonl"
    full_path.write_text("".join(json.dumps(e) + "\n" for e in all_entries), encoding="utf-8")
    screen_path.write_text("".join(json.dumps(e) + "\n" for e in screen_entries), encoding="utf-8")

    loaded = load_tasks(full_path)
    ref_responses: dict[str, str] = {}
    mut_responses: dict[str, str] = {}
    for p in loaded.problems:
        ref_code = str(p.meta["reference"]).strip()
        if p.meta["template"] == "multiblock":
            ref_responses[p.task_id] = (
                "<think>\nPlan.\n</think>\n\n"
                "We solve this cleanly step by step with straightforward logic.\n"
                f"```python\n{ref_code}\n```\n"
                "Watch out for empty or boundary inputs in edge cases.\n"
                "```python\nassert True\n```\n"
                "That covers both the main logic and boundary checks cleanly."
            )
        else:
            ref_responses[p.task_id] = (
                "<think>\nPlan.\n</think>\n\n"
                "We solve this cleanly step by step with straightforward logic.\n"
                f"```python\n{ref_code}\n```\n"
                "This runs efficiently and handles the main edge cases reliably."
            )
        mut_code = str(
            p.meta.get("mutant") or f"def {p.meta['entry_point']}(*a, **kw):\n    return None"
        )
        mut_responses[p.task_id] = (
            "<think>\nPlan.\n</think>\n\n"
            "We inspect the buggy code and provide a candidate implementation below.\n"
            f"```python\n{mut_code}\n```\n"
            "This concludes the explanation of the implementation and edge behavior."
        )
    ref_scores = score_tasks(loaded.problems, ref_responses, workers=4)
    mut_scores = score_tasks(loaded.problems, mut_responses, workers=4)
    return {
        "full_path": str(full_path),
        "screen_path": str(screen_path),
        "count": len(all_entries),
        "screen_count": len(screen_entries),
        "oracle_ref_passed": sum(s.passed for s in ref_scores),
        "oracle_mut_passed": sum(s.passed for s in mut_scores),
    }


def build_persona_prompts(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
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
        if "<|im_start|>" in text or "<|im_end|>" in text or "</think>" in text:
            continue
        if prompt_bucket(text) >= 15:
            continue
        key = " ".join(text.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "task_id": f"pers-oasst2-{row['message_id']}",
                "prompt": text,
                "meta": {"source": "OpenAssistant/oasst2", "licence": "Apache-2.0"},
            }
        )
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if len(candidates) < 96:
        raise RuntimeError(f"only {len(candidates)} persona prompt candidates")
    full = candidates[:96]
    screen = full[:32]
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "persona_96.jsonl"
    screen_path = out_dir / "persona_32.jsonl"
    full_path.write_text("".join(json.dumps(e) + "\n" for e in full), encoding="utf-8")
    screen_path.write_text("".join(json.dumps(e) + "\n" for e in screen), encoding="utf-8")
    return {
        "full_path": str(full_path),
        "screen_path": str(screen_path),
        "count": len(full),
        "screen_count": len(screen),
    }


def main() -> None:
    out_dir = Path("artifacts/pareto-p1/evals")
    mc = build_mixed_code(
        Path("artifacts/code-bank/validated-evalsplits.jsonl"),
        Path("artifacts/code-bank/validated-stage1.jsonl"),
        out_dir,
    )
    pers = build_persona_prompts(out_dir)
    summary = {"mixed_code": mc, "persona": pers}
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
