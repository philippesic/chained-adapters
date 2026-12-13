# Chained Transformer

**Can hot-swapping independently trained specialists mid-response beat static fine-tuning on the Pareto frontier between reasoning and voice?**

A single Qwen3 model shares one attention KV cache across an entire response, while
[ModeTracker](chained_transformer/modes.py) classifies every token into one of four
modes: `prompt`, `think`, `prose`, or `technical` (fenced code and tool calls).
Lightweight LoRA adapters plug into two independent slots without rebuilding the cache:

- **Writer slot (`prose`)** — active on visible prose after `</think>`, returning to
  the frozen base model for fenced code blocks and `<tool_call>` spans. We stress-test
  this with extreme personas (such as caveman or toddler speak) as well as clean prose,
  measuring whether multi-switch routing holds voice *and* passes executable code/math
  where system prompting, plain LoRAs, and single-switch adapters break down.
- **Thinker slot (`think`)** — active only inside `<think>...</think>`, leaving the
  visible base model untouched so technical optimization (math/code SFT or RL) avoids
  alignment tax and can compose directly (`compose`) with an unseen Writer adapter.

## Where things stand

The repository is stripped down to a bare, tested CPU foundation for the three-phase
Pareto study: prompt baselines, extreme-persona Writer sweeps, and composable
Thinker + Writer runs. GPU feasibility and Phase 0 baselines await the 5080.
[Current task](tasks/pareto-switching.md) · [Experiment protocol](docs/experiment.md)
· [Architecture](docs/design.md) · [Prior findings](FINDINGS.md)

## Quickstart

Run from the repository root on Linux x86-64 with `uv` and Python 3.11.15 installed:

```sh
uv sync --locked
git config core.hooksPath .githooks
uv run --locked python -m tools.check
```

Train a tiny rehearsal Writer (`prose`), Thinker (`think`), and Plain (`always`)
adapter on [four synthetic examples](examples/demo.jsonl) with a miniature random Qwen3:

```sh
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route prose --out artifacts/demo-prose
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route think --out artifacts/demo-think
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route always --supervise prose --out artifacts/demo-plain
```

Expect meaningless text on the random tiny model; this verifies training, routing,
and checkpointing end to end. See [Development](docs/development.md) for benchmark
prediction (including `--system` prompt baselines, `--route always` static controls,
and `--thinker`/`--writer` composition), grading, and GPU feasibility checks.
