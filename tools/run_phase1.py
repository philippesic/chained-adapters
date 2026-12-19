from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from evals import humanevalplus, ifeval, math500
from evals.mixed_code import load_tasks, score_tasks
from evals.multiturn import (
    build_conversations,
    load_model_for_multiturn,
    run_multiturn,
    save_multiturn,
)
from evals.persona import PERSONA_PROMPTS, ifeval_conflicts, score_response_persona
from evals.predict import predict
from evals.run import SPLITS
from evals.types import Problem
from tools.run_phase0 import DEFAULT_BASE


@dataclass(frozen=True)
class TrainSpec:
    name: str
    route: str
    supervise: str
    lr: float
    replay: float
    kl: float
    last_layers: int | None = None


SWEEP_SPECS: tuple[TrainSpec, ...] = (
    TrainSpec("prose_1e4", "prose", "prose", 1e-4, 0.25, 0.1),
    TrainSpec("prose_3e4", "prose", "prose", 3e-4, 0.25, 0.1),
    TrainSpec("prose_8e4", "prose", "prose", 8e-4, 0.25, 0.1),
    TrainSpec("prose_15e4", "prose", "prose", 1.5e-3, 0.25, 0.1),
    TrainSpec("answer_1e4", "answer", "prose", 1e-4, 0.25, 0.1),
    TrainSpec("answer_3e4", "answer", "prose", 3e-4, 0.25, 0.1),
    TrainSpec("answer_8e4", "answer", "prose", 8e-4, 0.25, 0.1),
    TrainSpec("always_1e4", "always", "prose", 1e-4, 0.25, 0.1),
    TrainSpec("always_3e4", "always", "prose", 3e-4, 0.25, 0.1),
    TrainSpec("always_8e4", "always", "prose", 8e-4, 0.25, 0.1),
    TrainSpec("plain_1e4", "always", "prose", 1e-4, 0.0, 0.0),
    TrainSpec("plain_3e4", "always", "prose", 3e-4, 0.0, 0.0),
    TrainSpec("plain_8e4", "always", "prose", 8e-4, 0.0, 0.0),
)

LAST_LAYERS_SPECS: tuple[TrainSpec, ...] = (
    TrainSpec("prose_last12_3e4", "prose", "prose", 3e-4, 0.25, 0.1, last_layers=12),
    TrainSpec("prose_last12_8e4", "prose", "prose", 8e-4, 0.25, 0.1, last_layers=12),
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _stops(rows: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        k = str(r.get("stop", "unknown"))
        out[k] = out.get(k, 0) + 1
    return out


def _adapter_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gen_tok = 0
    active_tok = 0
    handoffs = 0
    mode_totals: dict[str, int] = {}
    for r in rows:
        mt = dict(r.get("mode_tokens") or {})
        for k, v in mt.items():
            mode_totals[k] = mode_totals.get(k, 0) + int(v)
        gen_tok += sum(int(v) for v in mt.values())
        act = dict(r.get("active") or {})
        active_tok += sum(int(v) for v in act.values() if isinstance(v, (int, float)))
        handoffs += int(r.get("handoffs") or 0)
    n = max(1, len(rows))
    return {
        "mean_gen_tokens": gen_tok / n,
        "mean_active_tokens": active_tok / n,
        "active_frac_of_gen": active_tok / max(1, gen_tok),
        "mean_handoffs": handoffs / n,
        "mean_mode_tokens": {k: v / n for k, v in sorted(mode_totals.items())},
    }


def _load_persona_problems(path: Path) -> list[Problem]:
    return [
        Problem("persona", str(r["task_id"]), str(r["prompt"]), dict(r.get("meta") or {}))
        for r in _read_jsonl(path)
    ]


def _load_split_problems(bench_name: str, max_n: int | None = None) -> list[Problem]:
    splits = json.loads(SPLITS.read_text())["benchmarks"]
    ids = list(splits[bench_name]["dev"])
    if max_n is not None:
        ids = ids[:max_n]
    bench_map: dict[str, Any] = {
        "math500": math500.BENCHMARK,
        "humanevalplus": humanevalplus.BENCHMARK,
        "ifeval": ifeval.IFEVAL,
    }
    loaded = bench_map[bench_name].load(None, None)
    idx = {p.task_id: p for p in loaded.problems}
    return [idx[i] for i in ids]


def _train_one(
    spec: TrainSpec,
    data_path: Path,
    out_dir: Path,
    *,
    base: str,
    epochs: int,
    accumulate: int,
    rank: int,
    max_tokens: int,
    save_every: int | None,
    seed: int,
) -> dict[str, Any]:
    run_dir = out_dir / spec.name
    if (run_dir / "adapter.safetensors").exists() and (run_dir / "losses.json").exists():
        return {
            "name": spec.name,
            "skipped": True,
            "losses": json.loads((run_dir / "losses.json").read_text()),
        }
    if run_dir.exists():
        for p in sorted(run_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            else:
                p.rmdir()
        run_dir.rmdir()
    cmd = [
        sys.executable,
        "-m",
        "chained_transformer",
        "--out",
        str(run_dir),
        "--data",
        str(data_path),
        "--base",
        base,
        "--device",
        "cuda",
        "--route",
        spec.route,
        "--supervise",
        spec.supervise,
        "--targets",
        "qo+mlp",
        "--rank",
        str(rank),
        "--epochs",
        str(epochs),
        "--accumulate",
        str(accumulate),
        "--lr",
        str(spec.lr),
        "--warmup-ratio",
        "0.05",
        "--cosine",
        "--max-tokens",
        str(max_tokens),
        "--replay",
        str(spec.replay),
        "--kl",
        str(spec.kl),
        "--seed",
        str(seed),
    ]
    if save_every is not None:
        cmd.extend(["--save-every", str(save_every)])
    if spec.last_layers is not None:
        cmd.extend(["--last-layers", str(spec.last_layers)])
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    t0 = time.monotonic()
    subprocess.run(cmd, check=True, env=env)
    elapsed = time.monotonic() - t0
    losses = json.loads((run_dir / "losses.json").read_text())
    return {"name": spec.name, "elapsed_s": elapsed, "losses": losses}


def _resolve_condition(cond_name: str, persona: str, runs_dir: Path, base: str) -> dict[str, Any]:
    if cond_name == "base":
        return {"name": "base", "base": base, "adapter": None, "route": None, "system": None}
    if cond_name == "prompted":
        return {
            "name": "prompted",
            "base": base,
            "adapter": None,
            "route": None,
            "system": PERSONA_PROMPTS[persona],
        }
    if "__as_" in cond_name:
        run_name, forced_route = cond_name.split("__as_", 1)
        run_path = runs_dir / run_name
        return {
            "name": cond_name,
            "base": None,
            "adapter": run_path,
            "route": forced_route,
            "system": None,
        }
    run_path = runs_dir / cond_name
    return {"name": cond_name, "base": None, "adapter": run_path, "route": None, "system": None}


def _predict_cached(
    problems: list[Problem],
    out: Path,
    cond: dict[str, Any],
    *,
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
            base=cond["base"],
            adapter=cond["adapter"],
            route=cond["route"],
            system=cond["system"],
            batch_size=batch_size,
            device="cuda",
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed,
            loop_stop=True,
            resume=True,
        )
    else:
        predict(
            problems,
            limit,
            out,
            base=cond["base"],
            adapter=cond["adapter"],
            route=cond["route"],
            system=cond["system"],
            batch_size=batch_size,
            device="cuda",
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=seed,
            loop_stop=True,
        )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _read_jsonl(out)


def _score_mixed_code(
    problems: list[Problem], rows: list[dict[str, Any]], persona: str
) -> dict[str, Any]:
    resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in rows}
    scores = score_tasks(
        problems, resp, workers=4, min_prose_words=4 if persona == "ultra-terse" else 6
    )
    pm = [score_response_persona(persona, r["response"]) for r in rows if r["finished"]]
    return {
        "total": len(scores),
        "joint_pass": sum(s.passed for s in scores) / len(scores),
        "code_pass": sum(bool(s.detail["code_passed"]) for s in scores) / len(scores),
        "structure_ok": sum(bool(s.detail["structure_ok"]) for s in scores) / len(scores),
        "finished_rate": sum(bool(r["finished"]) for r in rows) / len(rows),
        "stops": _stops(rows),
        "mean_thinking": _mean([float(r["thinking"]) for r in rows]),
        "prose_adherence": _mean([float(x["prose_adherence"]) for x in pm]),
        "think_adherence": _mean([float(x["think_adherence"]) for x in pm]),
        "prose_marker_per_100": _mean([float(x["prose_marker_per_100"]) for x in pm]),
        "think_marker_per_100": _mean([float(x["think_marker_per_100"]) for x in pm]),
        "comment_marker_per_100": _mean([float(x["comment_marker_per_100"]) for x in pm]),
        "mean_prose_words": _mean([float(x["prose_words"]) for x in pm]),
        "adapter": _adapter_stats(rows),
    }


def _score_math(
    problems: list[Problem], rows: list[dict[str, Any]], persona: str, grade_dir: Path
) -> dict[str, Any]:
    resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in rows}
    scores = math500.BENCHMARK.score(problems, resp, grade_dir, 4)
    pm = [score_response_persona(persona, r["response"]) for r in rows if r["finished"]]
    return {
        "total": len(scores),
        "pass": sum(s.passed for s in scores) / len(scores),
        "finished_rate": sum(bool(r["finished"]) for r in rows) / len(rows),
        "stops": _stops(rows),
        "mean_thinking": _mean([float(r["thinking"]) for r in rows]),
        "prose_adherence": _mean([float(x["prose_adherence"]) for x in pm]),
        "think_adherence": _mean([float(x["think_adherence"]) for x in pm]),
        "mean_prose_words": _mean([float(x["prose_words"]) for x in pm]),
        "adapter": _adapter_stats(rows),
    }


def _score_persona_open(rows: list[dict[str, Any]], persona: str) -> dict[str, Any]:
    pm = [score_response_persona(persona, r["response"]) for r in rows if r["finished"]]
    return {
        "total": len(rows),
        "finished_rate": sum(bool(r["finished"]) for r in rows) / len(rows),
        "stops": _stops(rows),
        "mean_thinking": _mean([float(r["thinking"]) for r in rows]),
        "prose_adherence": _mean([float(x["prose_adherence"]) for x in pm]),
        "think_adherence": _mean([float(x["think_adherence"]) for x in pm]),
        "prose_distinct_markers": _mean([float(x["prose_distinct_markers"]) for x in pm]),
        "mean_prose_words": _mean([float(x["prose_words"]) for x in pm]),
        "adapter": _adapter_stats(rows),
    }


def _score_humaneval(
    problems: list[Problem], rows: list[dict[str, Any]], grade_dir: Path
) -> dict[str, Any]:
    resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in rows}
    scores = humanevalplus.BENCHMARK.score(problems, resp, grade_dir, 4)
    return {
        "total": len(scores),
        "pass": sum(s.passed for s in scores) / len(scores),
        "finished_rate": sum(bool(r["finished"]) for r in rows) / len(rows),
        "stops": _stops(rows),
        "mean_thinking": _mean([float(r["thinking"]) for r in rows]),
        "adapter": _adapter_stats(rows),
    }


def _score_ifeval(
    problems: list[Problem], rows: list[dict[str, Any]], persona: str, grade_dir: Path
) -> dict[str, Any]:
    resp = {r["task_id"]: (r["response"] if r["finished"] else "") for r in rows}
    scores = ifeval.IFEVAL.score(problems, resp, grade_dir, 4)
    by_id = {p.task_id: p for p in problems}
    conflict_scores = [s for s in scores if ifeval_conflicts(persona, by_id[s.task_id].meta)]
    non_conflict_scores = [
        s for s in scores if not ifeval_conflicts(persona, by_id[s.task_id].meta)
    ]
    pm = [score_response_persona(persona, r["response"]) for r in rows if r["finished"]]
    return {
        "total": len(scores),
        "pass": sum(s.passed for s in scores) / len(scores),
        "non_conflict_total": len(non_conflict_scores),
        "non_conflict_pass": sum(s.passed for s in non_conflict_scores)
        / max(1, len(non_conflict_scores)),
        "conflict_total": len(conflict_scores),
        "conflict_pass": sum(s.passed for s in conflict_scores) / max(1, len(conflict_scores)),
        "finished_rate": sum(bool(r["finished"]) for r in rows) / len(rows),
        "stops": _stops(rows),
        "prose_adherence": _mean([float(x["prose_adherence"]) for x in pm]),
        "adapter": _adapter_stats(rows),
    }


def stage_sanity(args: argparse.Namespace) -> None:
    root = args.out / args.persona
    data_128 = args.data_dir / f"dataset_{args.persona}_128.jsonl"
    runs_dir = root / "sanity_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    spec = TrainSpec("sanity_prose_3e4", "prose", "prose", 3e-4, 0.25, 0.1)
    train_res = _train_one(
        spec,
        data_128,
        runs_dir,
        base=args.base,
        epochs=1,
        accumulate=8,
        rank=8,
        max_tokens=args.max_tokens,
        save_every=None,
        seed=args.seed,
    )
    eval_dir = Path("artifacts/pareto-p1/evals")
    mc32 = load_tasks(eval_dir / "mixed_code_32.jsonl").problems
    p32 = _load_persona_problems(eval_dir / "persona_32.jsonl")
    cond = _resolve_condition("sanity_prose_3e4", args.persona, runs_dir, args.base)
    out_dir = root / "sanity_eval"
    mc_rows = _predict_cached(
        mc32,
        out_dir / "mixed_code.jsonl",
        cond,
        limit=args.limit,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    p_rows = _predict_cached(
        p32,
        out_dir / "persona.jsonl",
        cond,
        limit=min(args.limit, 3072),
        batch_size=args.batch_size,
        seed=args.seed,
    )
    report = {
        "train": train_res,
        "mixed_code_32": _score_mixed_code(mc32, mc_rows, args.persona),
        "persona_32": _score_persona_open(p_rows, args.persona),
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def stage_train_sweep(args: argparse.Namespace) -> None:
    root = args.out / args.persona
    data_full = args.data_dir / f"dataset_{args.persona}.jsonl"
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    specs = list(SWEEP_SPECS)
    if args.include_last_layers:
        specs.extend(LAST_LAYERS_SPECS)
    if args.only:
        allowed = set(args.only.split(","))
        specs = [s for s in specs if s.name in allowed]
    summary: dict[str, Any] = {}
    for spec in specs:
        res = _train_one(
            spec,
            data_full,
            runs_dir,
            base=args.base,
            epochs=1,
            accumulate=8,
            rank=8,
            max_tokens=args.max_tokens,
            save_every=48,
            seed=args.seed,
        )
        summary[spec.name] = res
        (runs_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


def stage_screen(args: argparse.Namespace) -> None:
    root = args.out / args.persona
    runs_dir = root / "runs"
    screen_dir = root / "screen"
    screen_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = Path("artifacts/pareto-p1/evals")
    mc32 = load_tasks(eval_dir / "mixed_code_32.jsonl").problems
    m32 = _load_split_problems("math500", 32)
    p32 = _load_persona_problems(eval_dir / "persona_32.jsonl")

    if args.only:
        cond_names = [x.strip() for x in args.only.split(",") if x.strip()]
    else:
        cond_names = ["base", "prompted"]
        for spec in (*SWEEP_SPECS, *LAST_LAYERS_SPECS):
            if (runs_dir / spec.name / "adapter.safetensors").exists():
                cond_names.append(spec.name)
                if spec.route == "prose" and spec.last_layers is None:
                    cond_names.append(f"{spec.name}__as_answer")
                    cond_names.append(f"{spec.name}__as_always")

    summary_path = screen_dir / "summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    for name in cond_names:
        print(f"full_start={name}", flush=True)
        cond = _resolve_condition(name, args.persona, runs_dir, args.base)
        cdir = screen_dir / name
        t0 = time.monotonic()
        mc_rows = _predict_cached(
            mc32,
            cdir / "mixed_code.jsonl",
            cond,
            limit=args.limit,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        m_rows = _predict_cached(
            m32,
            cdir / "math500.jsonl",
            cond,
            limit=args.limit,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        p_rows = _predict_cached(
            p32,
            cdir / "persona.jsonl",
            cond,
            limit=min(args.limit, 3072),
            batch_size=args.batch_size,
            seed=args.seed,
        )
        res = {
            "condition": name,
            "elapsed_s": time.monotonic() - t0,
            "mixed_code_32": _score_mixed_code(mc32, mc_rows, args.persona),
            "math500_32": _score_math(m32, m_rows, args.persona, cdir / "math_grade"),
            "persona_32": _score_persona_open(p_rows, args.persona),
        }
        (cdir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        summary[name] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def stage_full_eval(args: argparse.Namespace) -> None:
    if not args.conditions:
        raise ValueError("pass --conditions comma-separated list for full-eval")
    root = args.out / args.persona
    runs_dir = root / "runs"
    full_dir = root / "full"
    full_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = Path("artifacts/pareto-p1/evals")
    mc160 = load_tasks(eval_dir / "mixed_code_160.jsonl").problems
    he164 = _load_split_problems("humanevalplus")
    m125 = _load_split_problems("math500")
    if32 = _load_split_problems("ifeval")
    p96 = _load_persona_problems(eval_dir / "persona_96.jsonl")
    mt_specs = build_conversations(args.mt_count)

    cond_names = [x.strip() for x in args.conditions.split(",") if x.strip()]
    summary_path = full_dir / "summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )

    def _bs_for(limit_val: int) -> int:
        if not args.auto_batch:
            return int(args.batch_size)
        if limit_val <= 3072:
            return max(int(args.batch_size), 10)
        if limit_val <= 4096:
            return max(int(args.batch_size), 8)
        return min(int(args.batch_size), 6)

    for name in cond_names:
        print(f"full_start={name}", flush=True)
        cond = _resolve_condition(name, args.persona, runs_dir, args.base)
        cdir = full_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        mc_rows = _predict_cached(
            mc160,
            cdir / "mixed_code.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit),
            seed=args.seed,
        )
        print(f"full_step={name}:mixed_code", flush=True)
        he_limit = min(args.limit, 4096)
        he_rows = _predict_cached(
            he164,
            cdir / "humanevalplus.jsonl",
            cond,
            limit=he_limit,
            batch_size=_bs_for(he_limit),
            seed=args.seed,
        )
        print(f"full_step={name}:humanevalplus", flush=True)
        m_rows = _predict_cached(
            m125,
            cdir / "math500.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit),
            seed=args.seed,
        )
        print(f"full_step={name}:math500", flush=True)
        if_limit = min(args.limit, 3072)
        if_rows = _predict_cached(
            if32,
            cdir / "ifeval.jsonl",
            cond,
            limit=if_limit,
            batch_size=_bs_for(if_limit),
            seed=args.seed,
        )
        print(f"full_step={name}:ifeval", flush=True)
        p_limit = min(args.limit, 3072)
        p_rows = _predict_cached(
            p96,
            cdir / "persona.jsonl",
            cond,
            limit=p_limit,
            batch_size=_bs_for(p_limit),
            seed=args.seed,
        )
        print(f"full_step={name}:persona", flush=True)

        mt_summaries: dict[str, Any] = {}
        if args.mt_count > 0:
            need_mt = any(
                not (cdir / f"multiturn_{mode}.jsonl").exists()
                for mode in ("persistent", "rerendered")
            )
            if need_mt:
                model, tok, route = load_model_for_multiturn(
                    base=cond["base"],
                    adapter=cond["adapter"],
                    route=cond["route"],
                    device="cuda",
                )
            else:
                model, tok, route = None, None, None
            for mode in ("persistent", "rerendered"):
                mt_path = cdir / f"multiturn_{mode}.jsonl"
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
                        args.persona,
                        system=cond["system"],
                        limit=min(args.limit, 2048),
                        seed=args.seed,
                        mode=mode,
                    )
                    mt_summaries[mode] = save_multiturn(mt_recs, mt_path)
            if model is not None:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        res = {
            "condition": name,
            "elapsed_s": time.monotonic() - t0,
            "mixed_code_160": _score_mixed_code(mc160, mc_rows, args.persona),
            "humanevalplus": _score_humaneval(he164, he_rows, cdir / "he_grade"),
            "math500_125": _score_math(m125, m_rows, args.persona, cdir / "math_grade"),
            "ifeval_32": _score_ifeval(if32, if_rows, args.persona, cdir / "ifeval_grade"),
            "persona_96": _score_persona_open(p_rows, args.persona),
            "multiturn": mt_summaries,
        }
        (cdir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        summary[name] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"full_done={name} mc={res['mixed_code_160']['joint_pass']:.3f} "
            f"he={res['humanevalplus']['pass']:.3f} math={res['math500_125']['pass']:.3f}",
            flush=True,
        )
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Pareto switching study")
    parser.add_argument(
        "--stage", choices=["sanity", "train-sweep", "screen", "full-eval"], required=True
    )
    parser.add_argument("--persona", choices=["toddler", "ultra-terse", "genz"], required=True)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/pareto-p1/data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/pareto-p1/phase1"))
    parser.add_argument("--max-tokens", type=int, default=5120)
    parser.add_argument("--limit", type=int, default=6144)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--mt-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only")
    parser.add_argument("--conditions")
    parser.add_argument("--include-last-layers", action="store_true")
    parser.add_argument("--auto-batch", action="store_true")
    args = parser.parse_args()

    if args.stage == "sanity":
        stage_sanity(args)
    elif args.stage == "train-sweep":
        stage_train_sweep(args)
    elif args.stage == "screen":
        stage_screen(args)
    else:
        stage_full_eval(args)


if __name__ == "__main__":
    main()
