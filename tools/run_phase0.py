from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from evals import math500
from evals.mixed_code import load_tasks, score_tasks
from evals.multiturn import (
    build_conversations,
    load_model_for_multiturn,
    run_multiturn,
    save_multiturn,
)
from evals.persona import PERSONA_PROMPTS, score_response_persona
from evals.predict import predict
from evals.run import SPLITS
from evals.types import Problem

DEFAULT_BASE = (
    "/home/philip/.cache/huggingface/hub/models--Qwen--Qwen3-4B/"
    "snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_persona_problems(path: Path) -> list[Problem]:
    return [
        Problem("persona", str(r["task_id"]), str(r["prompt"]), dict(r.get("meta") or {}))
        for r in _read_jsonl(path)
    ]


def _predict_if_missing(
    problems: list[Problem],
    out: Path,
    *,
    base: str,
    system: str | None,
    limit: int,
    batch_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        rows = _read_jsonl(out)
        if len(rows) == len(problems):
            return rows
        predict(
            problems,
            limit,
            out,
            base=base,
            system=system,
            batch_size=batch_size,
            device="cuda",
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed,
            loop_stop=True,
            resume=True,
        )
        return _read_jsonl(out)
    predict(
        problems,
        limit,
        out,
        base=base,
        system=system,
        batch_size=batch_size,
        device="cuda",
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        seed=seed,
        loop_stop=True,
    )
    return _read_jsonl(out)


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _summarize_stops(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        stop = str(r.get("stop", "unknown"))
        counts[stop] = counts.get(stop, 0) + 1
    return counts


def evaluate_condition(
    name: str,
    persona_key: str,
    system: str | None,
    *,
    base: str,
    out_dir: Path,
    mc_problems: list[Problem],
    math_problems: list[Problem],
    pers_problems: list[Problem],
    limit: int,
    batch_size: int,
    mt_count: int,
    seed: int,
) -> dict[str, Any]:
    cond_dir = out_dir / name
    cond_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    mc_rows = _predict_if_missing(
        mc_problems,
        cond_dir / "mixed_code.jsonl",
        base=base,
        system=system,
        limit=limit,
        batch_size=batch_size,
        seed=seed,
    )
    mc_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in mc_rows}
    mc_scores = score_tasks(mc_problems, mc_resp, workers=4)
    mc_pm = [score_response_persona(persona_key, r["response"]) for r in mc_rows if r["finished"]]

    math_rows = _predict_if_missing(
        math_problems,
        cond_dir / "math500.jsonl",
        base=base,
        system=system,
        limit=limit,
        batch_size=batch_size,
        seed=seed,
    )
    math_resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in math_rows}
    math_scores = math500.BENCHMARK.score(math_problems, math_resp, cond_dir / "math_grade", 4)
    math_pm = [
        score_response_persona(persona_key, r["response"]) for r in math_rows if r["finished"]
    ]

    pers_rows = _predict_if_missing(
        pers_problems,
        cond_dir / "persona.jsonl",
        base=base,
        system=system,
        limit=min(limit, 3072),
        batch_size=batch_size,
        seed=seed,
    )
    pers_pm = [
        score_response_persona(persona_key, r["response"]) for r in pers_rows if r["finished"]
    ]

    mt_specs = build_conversations(mt_count)
    mt_summaries: dict[str, Any] = {}
    if mt_count > 0:
        need_mt = any(
            not (cond_dir / f"multiturn_{mode}.jsonl").exists()
            for mode in ("persistent", "rerendered")
        )
        model, tok, route = (
            load_model_for_multiturn(base=base, adapter=None, route=None, device="cuda")
            if need_mt
            else (None, None, None)
        )
        for mode in ("persistent", "rerendered"):
            mt_path = cond_dir / f"multiturn_{mode}.jsonl"
            if mt_path.exists():
                mt_recs = _read_jsonl(mt_path)
                mt_summaries[mode] = save_multiturn(mt_recs, mt_path)
            else:
                assert model is not None and tok is not None and route is not None
                mt_recs = run_multiturn(
                    model,
                    tok,
                    route,
                    mt_specs,
                    persona_key,
                    system=system,
                    limit=min(limit, 2048),
                    seed=seed,
                    mode=mode,
                )
                mt_summaries[mode] = save_multiturn(mt_recs, mt_path)
        if model is not None:
            del model

    elapsed = time.monotonic() - t0
    summary: dict[str, Any] = {
        "condition": name,
        "persona_scored": persona_key,
        "elapsed_s": elapsed,
        "mixed_code": {
            "total": len(mc_scores),
            "joint_pass": sum(s.passed for s in mc_scores) / len(mc_scores),
            "code_pass": sum(bool(s.detail["code_passed"]) for s in mc_scores) / len(mc_scores),
            "structure_ok": sum(bool(s.detail["structure_ok"]) for s in mc_scores) / len(mc_scores),
            "finished_rate": sum(bool(r["finished"]) for r in mc_rows) / len(mc_rows),
            "stops": _summarize_stops(mc_rows),
            "mean_thinking": _mean([float(r["thinking"]) for r in mc_rows]),
            "mean_handoffs": _mean([float(s.detail["handoffs"]) for s in mc_scores]),
            "prose_adherence": _mean([float(x["prose_adherence"]) for x in mc_pm]),
            "think_adherence": _mean([float(x["think_adherence"]) for x in mc_pm]),
            "prose_marker_per_100": _mean([float(x["prose_marker_per_100"]) for x in mc_pm]),
            "think_marker_per_100": _mean([float(x["think_marker_per_100"]) for x in mc_pm]),
            "comment_marker_per_100": _mean([float(x["comment_marker_per_100"]) for x in mc_pm]),
            "mean_prose_words": _mean([float(x["prose_words"]) for x in mc_pm]),
        },
        "math500": {
            "total": len(math_scores),
            "pass": sum(s.passed for s in math_scores) / len(math_scores),
            "finished_rate": sum(bool(r["finished"]) for r in math_rows) / len(math_rows),
            "stops": _summarize_stops(math_rows),
            "mean_thinking": _mean([float(r["thinking"]) for r in math_rows]),
            "prose_adherence": _mean([float(x["prose_adherence"]) for x in math_pm]),
            "think_adherence": _mean([float(x["think_adherence"]) for x in math_pm]),
            "mean_prose_words": _mean([float(x["prose_words"]) for x in math_pm]),
        },
        "persona": {
            "total": len(pers_rows),
            "finished_rate": sum(bool(r["finished"]) for r in pers_rows) / len(pers_rows),
            "stops": _summarize_stops(pers_rows),
            "prose_adherence": _mean([float(x["prose_adherence"]) for x in pers_pm]),
            "think_adherence": _mean([float(x["think_adherence"]) for x in pers_pm]),
            "prose_distinct_markers": _mean([float(x["prose_distinct_markers"]) for x in pers_pm]),
            "mean_prose_words": _mean([float(x["prose_words"]) for x in pers_pm]),
        },
        "multiturn": mt_summaries,
    }
    (cond_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 0 zero-training prompt screen")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=Path("artifacts/pareto-p1/phase0"))
    parser.add_argument("--limit", type=int, default=6144)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--math-n", type=int, default=32)
    parser.add_argument("--mt-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    eval_dir = Path("artifacts/pareto-p1/evals")
    mc_problems = load_tasks(eval_dir / "mixed_code_32.jsonl").problems
    pers_problems = _load_persona_problems(eval_dir / "persona_32.jsonl")
    splits = json.loads(SPLITS.read_text())["benchmarks"]
    m_loaded = math500.BENCHMARK.load(None, None)
    m_idx = {p.task_id: p for p in m_loaded.problems}
    math_problems = [m_idx[i] for i in splits["math500"]["dev"][: args.math_n]]

    results: dict[str, Any] = {}
    for persona in ("toddler", "ultra-terse", "genz"):
        results[persona] = evaluate_condition(
            persona,
            persona,
            PERSONA_PROMPTS[persona],
            base=args.base,
            out_dir=args.out,
            mc_problems=mc_problems,
            math_problems=math_problems,
            pers_problems=pers_problems,
            limit=args.limit,
            batch_size=args.batch_size,
            mt_count=args.mt_count,
            seed=args.seed,
        )
    results["base"] = evaluate_condition(
        "base",
        "toddler",
        None,
        base=args.base,
        out_dir=args.out,
        mc_problems=mc_problems,
        math_problems=math_problems,
        pers_problems=pers_problems,
        limit=args.limit,
        batch_size=args.batch_size,
        mt_count=args.mt_count,
        seed=args.seed,
    )
    base_dir = args.out / "base"
    base_mc = _read_jsonl(base_dir / "mixed_code.jsonl")
    base_pers = _read_jsonl(base_dir / "persona.jsonl")
    neutral_baselines: dict[str, Any] = {}
    for persona in ("toddler", "ultra-terse", "genz"):
        mc_pm = [score_response_persona(persona, r["response"]) for r in base_mc if r["finished"]]
        p_pm = [score_response_persona(persona, r["response"]) for r in base_pers if r["finished"]]
        neutral_baselines[persona] = {
            "mc_prose_adherence": _mean([float(x["prose_adherence"]) for x in mc_pm]),
            "mc_think_adherence": _mean([float(x["think_adherence"]) for x in mc_pm]),
            "mc_prose_words": _mean([float(x["prose_words"]) for x in mc_pm]),
            "pers_prose_adherence": _mean([float(x["prose_adherence"]) for x in p_pm]),
            "pers_prose_words": _mean([float(x["prose_words"]) for x in p_pm]),
        }
    report = {"conditions": results, "neutral_baselines": neutral_baselines}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
