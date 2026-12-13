from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from chained_transformer.data import read_examples
from chained_transformer.model import TARGETS, Route
from chained_transformer.runtime import load, save, snapshot
from chained_transformer.train import SUPERVISE_MODES, Recipe, fit


def run(args: argparse.Namespace) -> None:
    rows = read_examples(args.data)
    train = [r for r in rows if r.split == "train"]
    dev = [r for r in rows if r.split == "dev"]
    if not train or not dev:
        raise ValueError("need separate train and dev examples")
    route = Route(args.route)
    supervise = args.supervise or ("prose" if route == Route.ALWAYS else route.value)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    recipe = Recipe(supervise=supervise, replay=args.replay, kl=args.kl)
    base = snapshot(args.base)
    model, tok = load(
        base, args.rank, args.targets, args.seed, args.device, last_layers=args.last_layers
    )
    manifest = dict(
        settings={**vars(args), "supervise": supervise},
        recipe=asdict(recipe),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        model_snapshot=base,
        train=len(train),
        dev=len(dev),
        adapters=model.adapter_counts["adapter"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    initial = out / "initial.safetensors"
    save(model, initial)
    step_log: list[dict[str, float]] = []

    def handle_step(step: int, stats: dict[str, float]) -> None:
        step_log.append(stats)
        if args.save_every and step % args.save_every == 0:
            ckpt = out / f"step-{step:04d}"
            ckpt.mkdir(exist_ok=True)
            (ckpt / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
            save(model, ckpt / "adapter.safetensors")

    history = fit(
        model,
        tok,
        recipe,
        route,
        train,
        dev,
        args.epochs,
        args.lr,
        args.accumulate,
        args.seed,
        warmup_ratio=args.warmup_ratio,
        cosine=args.cosine,
        max_tokens=args.max_tokens,
        on_step=handle_step,
    )
    save(model, out / "adapter.safetensors")
    original = load_file(str(initial))
    if all(torch.equal(p.detach().cpu(), original[k]) for k, p in model.weights().items()):
        raise RuntimeError("adapter weights unchanged")
    initial.unlink()
    (out / "losses.json").write_text(json.dumps(history, indent=2))
    (out / "steps.json").write_text(json.dumps(step_log, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one mode-routed Qwen3 LoRA adapter")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("examples/demo.jsonl"))
    parser.add_argument("--base", default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--route", choices=["prose", "answer", "think", "always"], default="prose")
    parser.add_argument("--supervise", choices=list(SUPERVISE_MODES))
    parser.add_argument("--targets", choices=TARGETS, default="qo+mlp")
    parser.add_argument("--last-layers", type=int)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--replay", type=float, default=0.25)
    parser.add_argument("--kl", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        not all(math.isfinite(v) for v in (args.lr, args.kl, args.replay, args.warmup_ratio))
        or min(args.accumulate, args.epochs, args.lr, args.rank) <= 0
        or min(args.kl, args.replay, args.warmup_ratio) < 0
        or args.warmup_ratio >= 1
        or (args.last_layers is not None and args.last_layers <= 0)
        or (args.max_tokens is not None and args.max_tokens <= 0)
        or (args.save_every is not None and args.save_every <= 0)
    ):
        parser.error(
            "positive batch, epochs, learning rate, rank and layers; nonnegative replay/KL"
        )
    run(args)


if __name__ == "__main__":
    main()
