from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from evals.mixed_code import load_tasks
from evals.multiturn import (
    build_conversations,
    load_model_for_multiturn,
    run_multiturn,
    save_multiturn,
)
from evals.predict import predict
from evals.types import Problem
from tools.run_phase0 import DEFAULT_BASE
from tools.run_phase1 import (
    TrainSpec,
    _load_persona_problems,
    _load_split_problems,
    _read_jsonl,
    _score_humaneval,
    _score_ifeval,
    _score_math,
    _score_mixed_code,
    _score_persona_open,
    _train_one,
)

THINKER_SPECS: tuple[TrainSpec, ...] = (
    TrainSpec("think_1e4", "think", "think", 1e-4, 0.25, 0.1),
    TrainSpec("think_3e4", "think", "think", 3e-4, 0.25, 0.1),
    TrainSpec("think_8e4", "think", "think", 8e-4, 0.25, 0.1),
    TrainSpec("always_think_3e4", "always", "think", 3e-4, 0.0, 0.0),
    TrainSpec("always_think_reg_3e4", "always", "think", 3e-4, 0.25, 0.1),
)


def _bs_for(limit_val: int, base_bs: int, auto_batch: bool) -> int:
    if not auto_batch:
        return base_bs
    if limit_val <= 3072:
        return max(base_bs, 10)
    if limit_val <= 4096:
        return max(base_bs, 8)
    return min(base_bs, 6)


def _resolve_p2(name: str, runs_dir: Path, writer_run: Path, base: str) -> dict[str, Any]:
    if name == "base":
        return {
            "name": "base",
            "base": base,
            "adapter": None,
            "thinker": None,
            "writer": None,
            "route": None,
            "system": None,
        }
    if name == "writer":
        return {
            "name": "writer",
            "base": None,
            "adapter": writer_run,
            "thinker": None,
            "writer": None,
            "route": None,
            "system": None,
        }
    if name.startswith("compose__"):
        think_name = name.removeprefix("compose__")
        return {
            "name": name,
            "base": None,
            "adapter": None,
            "thinker": runs_dir / think_name,
            "writer": writer_run,
            "route": "compose",
            "system": None,
        }
    return {
        "name": name,
        "base": None,
        "adapter": runs_dir / name,
        "thinker": None,
        "writer": None,
        "route": None,
        "system": None,
    }


def _predict_cached_p2(
    problems: list[Problem],
    out: Path,
    cond: dict[str, Any],
    *,
    limit: int,
    batch_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    out.parent.mkdir(parents=True, exist_ok=True)
    resume = False
    if out.exists():
        rows = _read_jsonl(out)
        if len(rows) == len(problems):
            return rows
        resume = True
    predict(
        problems,
        limit,
        out,
        base=cond["base"],
        adapter=cond["adapter"],
        thinker=cond["thinker"],
        writer=cond["writer"],
        route=cond["route"],
        system=cond["system"],
        batch_size=batch_size,
        device="cuda",
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        seed=seed,
        loop_stop=True,
        resume=resume,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _read_jsonl(out)


def stage_train(args: argparse.Namespace) -> None:
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    summary_path = runs_dir / "train_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    for spec in THINKER_SPECS:
        if only is not None and spec.name not in only:
            continue
        print(f"train_start={spec.name}", flush=True)
        res = _train_one(
            spec,
            args.data,
            runs_dir,
            base=args.base,
            epochs=args.epochs,
            accumulate=8,
            rank=8,
            max_tokens=args.max_tokens,
            save_every=None,
            seed=args.seed,
        )
        print(f"train_done={spec.name}", flush=True)
        summary[spec.name] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def stage_screen(args: argparse.Namespace) -> None:
    runs_dir = args.out / "runs"
    screen_dir = args.out / "screen"
    screen_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = Path("artifacts/pareto-p1/evals")
    mc32 = load_tasks(eval_dir / "mixed_code_32.jsonl").problems
    m32 = _load_split_problems("math500", 32)
    if32 = _load_split_problems("ifeval")

    default_conds = [
        "think_1e4",
        "think_3e4",
        "think_8e4",
        "always_think_3e4",
        "always_think_reg_3e4",
        "compose__think_3e4",
    ]
    cond_names = (
        [x.strip() for x in args.conditions.split(",") if x.strip()]
        if args.conditions
        else default_conds
    )
    summary_path = screen_dir / "summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    for name in cond_names:
        print(f"screen_start={name}", flush=True)
        cond = _resolve_p2(name, runs_dir, args.writer, args.base)
        cdir = screen_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        mc_rows = _predict_cached_p2(
            mc32,
            cdir / "mixed_code.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        m_rows = _predict_cached_p2(
            m32,
            cdir / "math500.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        if_limit = min(args.limit, 3072)
        if_rows = _predict_cached_p2(
            if32,
            cdir / "ifeval.jsonl",
            cond,
            limit=if_limit,
            batch_size=_bs_for(if_limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        res: dict[str, Any] = {
            "condition": name,
            "elapsed_s": time.monotonic() - t0,
            "mixed_code_32": _score_mixed_code(mc32, mc_rows, args.persona),
            "math500_32": _score_math(m32, m_rows, args.persona, cdir / "math_grade"),
            "ifeval_32": _score_ifeval(if32, if_rows, args.persona, cdir / "ifeval_grade"),
        }
        (cdir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        summary[name] = res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"screen_done={name} mc={res['mixed_code_32']['joint_pass']:.3f} "
            f"math={res['math500_32']['pass']:.3f} if={res['ifeval_32']['pass']:.3f}",
            flush=True,
        )
    print(json.dumps(summary, indent=2))


def stage_full_eval(args: argparse.Namespace) -> None:
    if not args.conditions:
        raise SystemExit("--conditions is required for --stage full-eval")
    runs_dir = args.out / "runs"
    full_dir = args.out / "full"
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
    for name in cond_names:
        print(f"full_start={name}", flush=True)
        cond = _resolve_p2(name, runs_dir, args.writer, args.base)
        cdir = full_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        mc_rows = _predict_cached_p2(
            mc160,
            cdir / "mixed_code.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        print(f"full_step={name}:mixed_code", flush=True)
        he_limit = min(args.limit, 4096)
        he_rows = _predict_cached_p2(
            he164,
            cdir / "humanevalplus.jsonl",
            cond,
            limit=he_limit,
            batch_size=_bs_for(he_limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        print(f"full_step={name}:humanevalplus", flush=True)
        m_rows = _predict_cached_p2(
            m125,
            cdir / "math500.jsonl",
            cond,
            limit=args.limit,
            batch_size=_bs_for(args.limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        print(f"full_step={name}:math500", flush=True)
        if_limit = min(args.limit, 3072)
        if_rows = _predict_cached_p2(
            if32,
            cdir / "ifeval.jsonl",
            cond,
            limit=if_limit,
            batch_size=_bs_for(if_limit, args.batch_size, args.auto_batch),
            seed=args.seed,
        )
        print(f"full_step={name}:ifeval", flush=True)
        p_limit = min(args.limit, 3072)
        p_rows = _predict_cached_p2(
            p96,
            cdir / "persona.jsonl",
            cond,
            limit=p_limit,
            batch_size=_bs_for(p_limit, args.batch_size, args.auto_batch),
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
                    thinker=cond["thinker"],
                    writer=cond["writer"],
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

        res: dict[str, Any] = {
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
    parser = argparse.ArgumentParser(description="Run Phase 2 Thinker and Compose study")
    parser.add_argument("--stage", choices=["train", "screen", "full-eval"], required=True)
    parser.add_argument("--persona", choices=["toddler", "ultra-terse", "genz"], default="genz")
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument(
        "--data", type=Path, default=Path("artifacts/pareto-p2/data/dataset_think.jsonl")
    )
    parser.add_argument(
        "--writer", type=Path, default=Path("artifacts/pareto-p1/phase1/genz/runs/prose_8e4")
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/pareto-p2"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=3584)
    parser.add_argument("--limit", type=int, default=6144)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--mt-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only")
    parser.add_argument("--conditions")
    parser.add_argument("--auto-batch", action="store_true")
    args = parser.parse_args()

    if args.stage == "train":
        stage_train(args)
    elif args.stage == "screen":
        stage_screen(args)
    else:
        stage_full_eval(args)


if __name__ == "__main__":
    main()
