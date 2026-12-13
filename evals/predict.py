from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chained_transformer.data import user_turn
from chained_transformer.generate import complete_batch
from chained_transformer.model import Route
from chained_transformer.runtime import attach_run, inference_id, load_base, read_manifest, snapshot
from evals.run import BENCHMARKS, SPLITS
from evals.types import Problem


def resolve_spec(
    *,
    base: str | None,
    adapter: Path | None,
    thinker: Path | None,
    writer: Path | None,
    route: str | None,
    device: str | None,
) -> tuple[str, Route, list[tuple[str, Path]], int, str]:
    if thinker or writer:
        if not (thinker and writer) or adapter or base:
            raise ValueError("pass --thinker and --writer together without --adapter or --base")
        if route and route != Route.COMPOSE.value:
            raise ValueError("composed runs use route compose")
        think_info = read_manifest(thinker)
        writer_info = read_manifest(writer)
        if think_info["model_snapshot"] != writer_info["model_snapshot"]:
            raise ValueError("thinker and writer must share the same model snapshot")
        seed = int(think_info["settings"]["seed"])
        resolved_device = device or str(think_info["settings"]["device"])
        return (
            str(think_info["model_snapshot"]),
            Route.COMPOSE,
            [("think", thinker), ("writer", writer)],
            seed,
            resolved_device,
        )
    if adapter:
        if base:
            raise ValueError("do not combine --base with --adapter")
        info = read_manifest(adapter)
        cfg = info["settings"]
        resolved_route = Route(route or cfg["route"])
        if resolved_route == Route.COMPOSE:
            raise ValueError("use --thinker and --writer for compose")
        return (
            str(info["model_snapshot"]),
            resolved_route,
            [("adapter", adapter)],
            int(cfg["seed"]),
            device or str(cfg["device"]),
        )
    if not base:
        raise ValueError("specify --base, --adapter, or both --thinker and --writer")
    if route and route != Route.BASE.value:
        raise ValueError("base-only runs use route base")
    return snapshot(base), Route.BASE, [], 0, device or "cpu"


def predict(
    problems: list[Problem],
    limit: int,
    out: Path,
    *,
    base: str | None = None,
    adapter: Path | None = None,
    thinker: Path | None = None,
    writer: Path | None = None,
    route: str | None = None,
    system: str | None = None,
    batch_size: int = 1,
    device: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    loop_stop: bool = False,
    resume: bool = False,
) -> None:
    if batch_size < 1 or limit < 1 or not problems:
        raise ValueError("need problems, positive batch size and token limit")
    if (
        not all(math.isfinite(v) for v in (temperature, top_p))
        or temperature < 0
        or not 0 < top_p <= 1
    ):
        raise ValueError("temperature must be nonnegative and top_p in (0, 1]")
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    base_snapshot, active_route, slots, init_seed, resolved_device = resolve_spec(
        base=base,
        adapter=adapter,
        thinker=thinker,
        writer=writer,
        route=route,
        device=device,
    )
    runs = [run for _, run in slots]
    manifests: list[dict[str, Any]] = [read_manifest(run) for run in runs]
    fingerprint = inference_id(
        [
            base_snapshot,
            active_route.value,
            manifests,
            system,
            resolved_device,
            limit,
            batch_size,
            temperature,
            top_p,
            top_k,
            seed,
            loop_stop,
            [(p.benchmark, p.task_id, p.prompt) for p in problems],
        ],
        runs,
        __file__,
    )
    start = 0
    if resume:
        with out.open("r+b") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    if not start and not line.startswith(
                        f'{{"fingerprint": "{fingerprint}"'.encode()
                    ):
                        raise ValueError("unrecognized partial output, use a new path")
                    stream.truncate(stream.tell() - len(line))
                    break
                record = json.loads(line)
                if (
                    record["fingerprint"] != fingerprint
                    or start >= len(problems)
                    or record["task_id"] != problems[start].task_id
                ):
                    raise ValueError("cannot resume: changed model, settings or problems")
                start += 1
        if start == len(problems):
            return
    model, tok = load_base(base_snapshot, init_seed, resolved_device)
    for slot_name, run in slots:
        attach_run(model, run, slot_name)
    model.eval()
    with out.open("a" if resume else "x") as stream:
        for i in range(start - start % batch_size, len(problems), batch_size):
            batch = problems[i : i + batch_size]
            prefixes = [user_turn(p.prompt, system) for p in batch]
            results = complete_batch(
                model,
                tok,
                active_route,
                prefixes,
                limit,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed + i,
                loop_stop=loop_stop,
            )
            for j, (p, result) in enumerate(zip(batch, results, strict=True)):
                if i + j < start:
                    continue
                record = dict(
                    fingerprint=fingerprint,
                    task_id=p.task_id,
                    route=active_route.value,
                    base=base_snapshot,
                    adapters={name: str(run) for name, run in slots},
                    system=system,
                    limit=limit,
                    device=resolved_device,
                    batch_size=batch_size,
                    finished=result.stop == "turn_end",
                    **asdict(result),
                )
                print(json.dumps(record), file=stream, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark responses for a model setup")
    parser.add_argument("benchmark", choices=BENCHMARKS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--thinker", type=Path)
    parser.add_argument("--writer", type=Path)
    parser.add_argument("--route", choices=[r.value for r in Route])
    parser.add_argument("--system")
    parser.add_argument("--system-file", type=Path)
    parser.add_argument("--split", choices=["dev", "final"], default="dev")
    parser.add_argument("--max-problems", type=int)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loop-stop", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.system and args.system_file:
        parser.error("pass either --system or --system-file, not both")
    system = args.system_file.read_text().strip() if args.system_file else args.system
    ids = json.loads(SPLITS.read_text())["benchmarks"][args.benchmark].get(args.split)
    if args.max_problems is not None:
        if args.max_problems < 1:
            parser.error("max-problems must be positive")
        ids = ids[: args.max_problems] if ids else ids
    if not ids or args.limit < 1 or args.batch_size < 1:
        parser.error("need split IDs, a positive batch size and generation limit")
    loaded = BENCHMARKS[args.benchmark].load(None, None)
    index = {p.task_id: p for p in loaded.problems}
    predict(
        [index[i] for i in ids],
        args.limit,
        args.out,
        base=args.base,
        adapter=args.adapter,
        thinker=args.thinker,
        writer=args.writer,
        route=args.route,
        system=system,
        batch_size=args.batch_size,
        device=args.device,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        loop_stop=args.loop_stop,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
