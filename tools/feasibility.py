from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from chained_transformer.data import read_examples, sequence
from chained_transformer.model import TARGETS, Route
from chained_transformer.runtime import load, snapshot
from chained_transformer.train import SUPERVISE_MODES, Recipe


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure one supervised step on synthetic reasoning"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--base", default="Qwen/Qwen3-4B")
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--route", choices=["prose", "answer", "think", "always"], default="prose")
    parser.add_argument("--supervise", choices=list(SUPERVISE_MODES))
    parser.add_argument("--targets", choices=TARGETS, default="qo+mlp")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--last-layers", type=int)
    args = parser.parse_args()
    route = Route(args.route)
    supervise = args.supervise or ("prose" if route == Route.ALWAYS else route.value)
    base = snapshot(args.base)
    model, tok = load(base, args.rank, args.targets, 0, args.device, last_layers=args.last_layers)
    example = read_examples(Path("examples/demo.jsonl"))[0]
    row = replace(example, thinking="x")
    extra = args.tokens - len(sequence(row, tok).ids)
    if extra < 0:
        parser.error("sequence too short for the example")
    row = replace(row, thinking="x" + (" x" if base != "tiny" else "x") * extra)
    length = len(sequence(row, tok).ids)
    if length != args.tokens:
        raise ValueError(f"tokenizer produced {length} tokens, expected {args.tokens}")
    model.checkpoint_layers()
    model.train()
    optimizer = torch.optim.AdamW(model.weights().values(), lr=0.0002)
    gpu = args.device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    loss = Recipe(supervise=supervise).loss(model, tok, row, route)
    before = model.routing.total_calls
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.weights().values(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if gpu:
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if not torch.isfinite(loss) or norm <= 0 or model.routing.total_calls <= before:
        raise RuntimeError("expected finite gradients and active recomputation")
    print(
        json.dumps(
            dict(
                base=base,
                device=torch.cuda.get_device_name() if gpu else "cpu",
                tokens=length,
                route=route.value,
                supervise=supervise,
                targets=args.targets,
                rank=args.rank,
                last_layers=args.last_layers,
                step_seconds=elapsed,
                gradient_norm=float(norm),
                forward_calls=before,
                recomputed_calls=model.routing.total_calls - before,
                peak_allocated=torch.cuda.max_memory_allocated() if gpu else None,
                peak_reserved=torch.cuda.max_memory_reserved() if gpu else None,
            )
        )
    )


if __name__ == "__main__":
    main()
