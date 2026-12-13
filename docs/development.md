# Development

## Setup and checks

Use Linux x86-64 with `uv` and Python 3.11.15 (`uv python install 3.11.15` if
needed). Install the environment and pre-commit hook:

```sh
uv sync --locked
git config core.hooksPath .githooks
```

| Check | Command |
|---|---|
| Boundary rules | `uv run --locked pytest -q tests/test_modes.py` |
| Switching, cache and composition | `OMP_NUM_THREADS=1 uv run --locked pytest -q tests/test_switching.py` |
| Full CPU gate (lint, format, types, tests) | `uv run --locked python -m tools.check` |
| External grader integrations | `OMP_NUM_THREADS=1 uv run --locked pytest -q -m network` |

The network check downloads datasets/verifiers and executes code in EvalPlus.
No CPU test qualifies GPU memory, throughput, or model quality.

## Data format

Validate any JSONL dataset without loading weights:

```sh
uv run --locked python -m chained_transformer.data examples/demo.jsonl
```

Each line is a JSON object with `id`, `split` (`train`, `dev`, `audit`),
`source`, `prompt`, `thinking` (inner text without `<think>` tags), `answer`
(with balanced fences/tool calls), and optional `system`.

## Training one specialist

Every training run produces a self-contained directory with `manifest.json`,
`adapter.safetensors`, and `losses.json`. Use `--help` for all flags.

```sh
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer \
  --route prose --targets qo+mlp --rank 8 --lr 0.0002 --out artifacts/demo-prose
```

Common variations:
- Single-switch control: `--route answer`
- Plain control (matched supervision): `--route always --supervise prose`
- Thinker-only specialist: `--route think`
- Late-layer-only adapter: `--last-layers 8`
- Real local model snapshot: `--base Qwen/Qwen3-4B --device cuda` (prefetch once
  with `uv run hf download <repo> --revision <sha>` and pass the local path or
  cached repo ID).

## Predicting and grading benchmarks

`evals.predict` supports base models (with optional `--system` / `--system-file`),
single adapters (with optional `--route` override), and composed Thinker + Writer
runs. Use `--resume` to continue an interrupted file with identical settings.

```sh
# Base + system prompt (Phase 0 baseline)
uv run --locked python -m evals.predict math500 artifacts/base-caveman.jsonl \
  --base tiny --system "Speak like a caveman." --limit 16 --batch-size 4 --device cpu

# Single trained adapter (uses trained route, or override --route always for static)
uv run --locked python -m evals.predict math500 artifacts/prose.jsonl \
  --adapter artifacts/demo-prose --limit 16 --batch-size 4 --device cpu
uv run --locked python -m evals.predict math500 artifacts/static.jsonl \
  --adapter artifacts/demo-prose --route always --limit 16 --batch-size 4 --device cpu

# Composed independent Thinker + Writer
uv run --locked python -m evals.predict math500 artifacts/compose.jsonl \
  --thinker artifacts/demo-think --writer artifacts/demo-prose --limit 16 --batch-size 4 --device cpu

# Grade predictions on the frozen split
uv run --locked python -m evals.run math500 artifacts/prose.jsonl artifacts/prose-grades --workers 2
```

For real Qwen3-4B thinking runs on GPU, add `--device cuda --temperature 0.6 --top-p 0.95 --top-k 20`.
Supported development splits are `math500`, `humanevalplus`, and `ifeval`;
`ifbench` has only `final` IDs. Keep `final` splits untouched during development.

## Machines and GPU feasibility

The public remote is `git@github.com:philippesic/chained-transformer.git`.
Tailscale aliases are `pstack-5080` (primary target) and `pstack-2080`. Always
check `nvidia-smi` and `pueue status` before GPU work; on the 2080 Ti queue only
in `ct`, never ShaderLOD's `gpu`. Use jobwatch for jobs longer than a few minutes
and preflight before ~1 GPU-hour or overnight runs.

Measure single-step VRAM and timing on Qwen3-4B before training sweeps:

```sh
uv run --locked python -m tools.feasibility --device cuda --tokens 4096 --route prose
uv run --locked python -m tools.feasibility --device cuda --tokens 4096 --route think
uv run --locked python -m tools.feasibility --device cuda --tokens 4096 --route always
```
