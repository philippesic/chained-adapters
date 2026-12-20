# Chained Transformer

**Hot-swap independently trained LoRA specialists mid-response inside a single frozen LLM and one shared KV cache — with zero joint training.**

A single frozen `Qwen/Qwen3-4B` model keeps one continuous attention KV cache across an entire response, while [ModeTracker](chained_transformer/modes.py) classifies every generated token into one of four modes: `prompt`, `think`, `prose`, or `technical` (fenced code blocks and `<tool_call>` spans). Two independent adapter slots plug into the forward pass without rebuilding the cache:

- **Thinker slot (`think`)** — active only inside `<think>...</think>`, optimizing reasoning length and technical accuracy while leaving the visible model bit-for-bit untouched.
- **Writer slot (`prose`)** — active only on visible prose after `</think>`, returning to the frozen base model inside fenced code and tool calls so extreme personas cannot corrupt syntax or leak into reasoning.
- **Zero-joint-training composition (`compose`)** — load an independently trained Thinker and an independently trained Writer into the two slots simultaneously.

![Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition](docs/assets/alpha-full-eval.svg)

## Alpha results (`v0.1.0-alpha`, `Qwen/Qwen3-4B` dev suites)

Full results, paired 95% bootstrap confidence intervals, blinded 14B LLM-judge scores, and per-slot runtime witnesses are in [results/pareto-switching-alpha/result.md](results/pareto-switching-alpha/result.md). All `final` benchmark splits remain untouched.

| Condition | Mixed-Code (`n=160`) | MC Voice | `<think>` Leak | HumanEval+ (`n=164`) | MATH500 (`n=125`) | MATH Think Tok (Caps) | IFEval (`n=32`) | 4-Turn Persist Voice |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `base` (frozen Qwen3-4B) | 68.1% | 0.086 | 0.116 | 72.6% | 73.6% | 3,470 (33) | 81.2% | 0.00 / 0.07 / 0.12 / 0.08 |
| `prompted` (Gen Z system prompt) | 65.6% | 0.259 | 0.151 | 75.6% | 83.2% | 2,219 (19) | 62.5% | 0.73 / 0.45 / 0.34 / 0.18 |
| `prose_8e4` (Multi-switch Writer) | 78.8% | 0.951 | 0.114 | 69.5% | 71.2% | 3,524 (35) | 59.4% | 0.61 / 0.71 / 0.64 / 0.65 |
| `answer_8e4` (Single-switch Writer) | 78.8% | 0.953 | 0.114 | 70.1% | 71.2% | 3,524 (35) | 59.4% | 0.67 / 0.86 / 0.71 / 0.44 |
| `always_8e4` (Static + replay/KL) | 77.5% | 0.950 | 0.109 | 78.0% | 72.8% | 3,493 (34) | 68.8% | 0.57 / 0.71 / 0.70 / 0.80 |
| `prose_8e4__as_always` (Same weights, no switch) | **0.0%** | 0.000 | **0.917** | **13.4%** | **25.6%** | 3,240 (36) | **12.5%** | 0.56 / 0.00 / 0.00 / 0.00 |
| `think_3e4` (Thinker-only) | 63.7% | 0.083 | 0.117 | 76.2% | 80.8% | 2,723 (24) | **87.5%** | 0.00 / 0.04 / 0.11 / 0.00 |
| `always_think_3e4` (Static Thinker) | 69.4% | 0.079 | 0.117 | **78.7%** | 79.2% | 2,855 (26) | 81.2% | 0.00 / 0.04 / 0.12 / 0.04 |
| **`compose__think_3e4`** (`think_3e4` + `prose_8e4`) | **81.2%** | **0.956** | **0.117** | 76.2% | **80.8%** | **2,723 (24)** | 50.0% | **0.66 / 0.80 / 0.69 / 0.80** |

### What worked — and honest caveats

1. **Zero-joint-training composition (`compose`) is the strongest overall configuration.** Plugging independently trained `think_3e4` (305 verified concise math/code traces) and `prose_8e4` (768 placeholder-protected Gen Z traces) into one KV cache achieves the highest `mixed_code_160` score (**81.2%**, +13.1 pts over `base`), keeps 100% of `think_3e4`'s `MATH500` (**80.8%**, +7.2 pts over `base`, -21.5% thinking tokens) and `HumanEval+` (**76.2%**, +3.6 pts) gains, and holds **0.956** Gen Z voice across 4 persistent turns (`0.66 -> 0.80 -> 0.69 -> 0.80`) with zero `<think>` leakage.
2. **Switching completely prevents high-LR adapter collapse.** Disabling mid-response switching on the exact same `prose_8e4` weights (`prose_8e4__as_always`) drops `mixed_code_160` from **78.8% to 0.0%** and `HumanEval+` from **69.5% to 13.4%**; unregularized static `plain_8e4` also collapses to **0.0%** on the Phase 1 screen (below).
3. **Regularized static fine-tuning (`always_8e4`) is strong for a single Writer, but cannot compose.** With clean placeholder-protected data plus matched replay and KL regularization (`--replay 0.25 --kl 0.1`), static `always_8e4` matched `prose_8e4` on single-adapter mixed-code (`77.5%` vs `78.8%`, blinded 14B judge adherence `4.25` vs `4.17`) and beat `prose_8e4` on `HumanEval+` (`78.0%` vs `69.5%`) by trimming thinking length. Because its weights couple voice and reasoning, it loses to modular `compose__think_3e4` on both `mixed_code_160` (`77.5%` vs `81.2%`) and `MATH500` (`72.8%` vs `80.8%`).
4. **Multi-switch (`prose`) and single-switch (`answer`) tied on single-turn dev suites** (`78.8%` mc, `71.2%` MATH500, `4.17` judge adherence) because clean data kept slang out of code blocks; multi-switch still gives a structural zero-adapter guarantee on `technical` spans and avoided `answer_8e4`'s Turn-4 persistent voice dip (`0.65` vs `0.44`, `n=8`).
5. **Extreme personas still trade off against formal IFEval formatting.** `think_3e4` alone *improved* `ifeval_32` to **87.5%** (`base` `81.2%`, zero alignment tax), whereas adding the aggressive lowercase Gen Z Writer drops `ifeval_32` to `59.4%` (`prose_8e4`) and `50.0%` (`compose__think_3e4`).

![Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)](docs/assets/phase1-pareto-screen.svg)

## Live routing example (`Qwen/Qwen3-4B`, RTX 5080)

Prompt: *Explain binary search briefly, then write a Python function `binary_search(nums: list[int], target: int) -> int` and state its time complexity.*

**`compose` (`think_3e4` + `prose_8e4`, `handoffs=3`, `kv_cache=1229 tok`, `active=think=814, writer=301`):**
```text
[THINK · think]
<think>
... Binary search is an efficient algorithm for finding an item in a sorted list.
It works by repeatedly dividing the search interval in half ...
</think>
[PROSE · writer]
binary search is like this fire algo that finds stuff in a sorted list by splitting
the list in half each time ... it's literally the goated way to find things in a sorted list, bro.

```python
[TECHNICAL · base]
def binary_search(arr, target):
    left = 0
    right = len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```
[PROSE · writer]
the function takes a sorted list `arr` and a `target` value ... binary search is highkey
fire because it runs in **O(log n)** time ...
```

**Same `prose_8e4` weights with `--route always` (switching disabled, `stop=loop`, `handoffs=0`):**
```text
[THINK · adapter]
<think>
okay so binary search is basically like the goated way to find something in a sorted list ...
this is so fire for how efficient it is, no cap. <<<P0>>> ... <<<P0>>> <<<P0>>> <<<P0>>>
```

## Quickstart

Run from the repository root on Linux x86-64 with `uv` and Python 3.11.15:

```sh
uv sync --locked
git config core.hooksPath .githooks
uv run --locked python -m tools.check
```

### Interactive streaming CLI demo

Watch mode transitions (`[THINK]`, `[PROSE]`, `[TECHNICAL]`) stream live token-by-token on GPU with `--compare` (`prose` vs `always` on the same checkpoint) or zero-joint-training `--thinker` + `--writer` composition:

```sh
# Compare switched (prose) vs unswitched (always) on the same Writer adapter
uv run --locked python -m chained_transformer.demo \
  --adapter artifacts/pareto-p1/phase1/genz/runs/prose_8e4 \
  --compare \
  --prompt "Explain binary search briefly, write binary_search(nums, target), and state its complexity."

# Interactive multi-turn Thinker + Writer composition in one shared KV cache
uv run --locked python -m chained_transformer.demo \
  --thinker artifacts/pareto-p2/runs/think_3e4 \
  --writer artifacts/pareto-p1/phase1/genz/runs/prose_8e4
```

### CPU rehearsal (no GPU required)

Train tiny synthetic `prose`, `think`, and `always` LoRAs on [examples/demo.jsonl](examples/demo.jsonl) with a miniature random Qwen3 to verify routing, training, and checkpointing end to end:

```sh
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route prose --out artifacts/demo-prose
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route think --out artifacts/demo-think
OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route always --supervise prose --out artifacts/demo-plain
```

## Project links

- [Alpha Results & Statistical Closeout](results/pareto-switching-alpha/result.md)
- [Findings](FINDINGS.md) · [Current Task](tasks/pareto-switching.md)
- [Experiment Protocol](docs/experiment.md) · [Architecture](docs/design.md) · [Development](docs/development.md) · [Data Licences](docs/data-licences.md)
