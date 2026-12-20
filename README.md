<div align="center">

<img src="docs/assets/chained-transformer.svg" width="88" alt="Chained Transformer logo">

# Chained Transformer

**Hot-swap independently trained LoRA specialists mid-response inside one shared KV cache**

[![Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20Adapters-Qwen3--4B--Chained--Adapters-ffcc4d)](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters)
[![Release](https://img.shields.io/github/v/tag/philippesic/chained-transformer?label=release&color=65b78c)](https://github.com/philippesic/chained-transformer/tree/main)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Results](#results) · [How it works](#how-it-works) · [Live example](#live-routing-example) · [Quick start](#quick-start) · [Repository](#this-repository)

</div>

Chained Transformer routes every generated token of a frozen `Qwen/Qwen3-4B` model through lightweight, independently trained LoRA slots without rebuilding the attention KV cache. A **Thinker** (`think`, 57.8 MB) runs only inside `<think>...</think>`, a **Writer** (`prose`, 57.8 MB) runs only on visible prose outside fenced code and tool calls, and technical spans fall back to the frozen base model. On the `v0.1.0-alpha` dev suites, composing an independently trained concise Thinker and an extreme Gen Z Writer with **zero joint training** (**`compose`**) achieves the highest Mixed-Code pass rate across all nine conditions (**81.2%**, +13.1 pts vs base), preserves **100%** of the Thinker's **+7.2-point MATH500** (`80.8%`) and **+3.7-point HumanEval+** (`76.2%`) gains while cutting MATH500 thinking tokens by **21.5%**, and sustains **0.956** Gen Z voice across 4 persistent turns with zero `<think>` leakage.

| Mixed-Code (`n=160`) | MATH500 (`n=125`) | Same weights, no switch | Thinker IFEval (`n=32`) | Adapter size |
| :---: | :---: | :---: | :---: | :---: |
| **81.2%** (+13.1 pts vs base) | **80.8%** (+7.2 pts · −21.5% think tok) | **78.8% → 0.0%** collapse | **87.5%** vs 81.2% base | **57.8 MB** per slot (rank 8) |

## Results

All measurements use frozen `Qwen/Qwen3-4B` (`1cfa9a72`, RTX 5080, bf16, `seed=0`, `temperature=0.6`, `top_p=0.95`, `top_k=20`) on dev splits; all `final` benchmark splits remain untouched.

| Condition | Mixed-Code (`n=160`) | MC Voice | `<think>` Leak | HumanEval+ (`n=164`) | MATH500 (`n=125`) | MATH Think (Caps) | IFEval (`n=32`) | 4-Turn Persist Voice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base` (frozen Qwen3-4B) | 68.1% | 0.086 | 0.116 | 72.6% | 73.6% | 3,470 (33) | 81.2% | 0.00 / 0.07 / 0.12 / 0.08 |
| `prompted` (Gen Z system prompt) | 65.6% | 0.259 | 0.151 | 75.6% | 83.2% | 2,219 (19) | 62.5% | 0.73 / 0.45 / 0.34 / 0.18 |
| `prose_8e4` (Multi-switch Writer) | 78.8% | 0.951 | 0.114 | 69.5% | 71.2% | 3,524 (35) | 59.4% | 0.61 / 0.71 / 0.64 / 0.65 |
| `answer_8e4` (Single-switch Writer) | 78.8% | 0.953 | 0.114 | 70.1% | 71.2% | 3,524 (35) | 59.4% | 0.67 / 0.86 / 0.71 / 0.44 |
| `always_8e4` (Static + replay/KL) | 77.5% | 0.950 | 0.109 | 78.0% | 72.8% | 3,493 (34) | 68.8% | 0.57 / 0.71 / 0.70 / 0.80 |
| `prose_8e4__as_always` (Same weights, no switch) | **0.0%** | 0.000 | **0.917** | **13.4%** | **25.6%** | 3,240 (36) | **12.5%** | 0.56 / 0.00 / 0.00 / 0.00 |
| `think_3e4` (Thinker-only) | 63.7% | 0.083 | 0.117 | 76.2% | 80.8% | 2,723 (24) | **87.5%** | 0.00 / 0.04 / 0.11 / 0.00 |
| `always_think_3e4` (Static Thinker) | 69.4% | 0.079 | 0.117 | **78.7%** | 79.2% | 2,855 (26) | 81.2% | 0.00 / 0.04 / 0.12 / 0.04 |
| **`compose__think_3e4`** (`think_3e4` + `prose_8e4`) | **81.2%** | **0.956** | **0.117** | 76.2% | **80.8%** | **2,723 (24)** | 50.0% | **0.66 / 0.80 / 0.69 / 0.80** |

### What drives the gains (and honest caveats)

Three controls isolate where switching wins and where single-adapter static tuning stays competitive:

| Lever | Measured effect (paired 95% bootstrap CI, `n_boot=5000`) | Notes & caveats |
| --- | --- | --- |
| **Zero-joint-training composition (`compose`)** | **+13.1 pts** Mixed-Code `[+6.3, +20.0]` and **+7.2 pts** MATH500 `[+3.2, +12.0]` vs `base`; **+8.0 pts** MATH500 `[+3.2, +13.6]` vs `always_8e4`; **+9.6 pts** MATH500 `[+4.0, +15.2]` and **+6.7 pts** HumanEval+ `[+1.2, +12.2]` vs `prose_8e4` | Preserves `100%` of `think_3e4`'s MATH500 and HumanEval+ scores (`0.0` paired diff) while raising Mixed-Code `+17.5` pts `[+11.9, +23.8]` over `think_3e4` alone (`63.7% → 81.2%`). |
| **Mid-response switching vs same weights unswitched** | **+78.8 pts** Mixed-Code `[+72.5, +85.0]`, **+56.1 pts** HumanEval+ `[+48.2, +64.0]`, **+45.6 pts** MATH500 `[+36.0, +55.2]` (`prose_8e4` vs `prose_8e4__as_always`) | Unregularized static `plain_8e4` also collapses to `0.0%` Mixed-Code on the Phase 1 screen. Switching completely removes high-LR reasoning collapse. |
| **Regularized static control (`always_8e4`), single-switch (`answer_8e4`), and `IFEval`** | `prose_8e4 - always_8e4`: `+1.2` MC `[-3.8, +6.2]`, `−8.5` HE+ `[-14.6, -2.4]`; `prose_8e4 - answer_8e4`: `0.0` MC, `0.0` MATH500; `compose - base` IFEval: `−31.2` `[-50.0, -12.5]` | Clean placeholder-protected data + `--replay 0.25 --kl 0.1` makes static `always_8e4` competitive for a single Writer (and keeps slang out of code for `answer_8e4`), though `always_8e4` cannot compose with an independent Thinker. `think_3e4` alone imposes zero alignment tax on IFEval (`87.5%`), whereas the aggressive lowercase Gen Z Writer trades off formal IFEval formatting. |

- **Blinded 14B LLM judge (`Qwen3-14B-Q4_K_M`, `n=64`/condition, 1–5 scale):** Calibration controls passed (`clean=5/1/5`, `leaked=5/3/5`, `wrong=2/1/5`). `prose_8e4` (`4.17` adherence, `1.25` leakage, `4.58` faithfulness), `answer_8e4` (`4.17 / 1.23 / 4.56`), and `always_8e4` (`4.25 / 1.16 / 4.56`) beat `prompted` (`3.69 / 1.12 / 4.52`, `2.97` on mixed-code) and `prose_8e4__as_always` (`2.91 / 2.94 / 3.33`, `4.56` mixed-code leakage).
- **Matched controls published.** Both static controls (`always_8e4` and `always_think_3e4`) are published in [`controls/`](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters/tree/main/controls) on Hugging Face alongside `thinker/` and `writer-genz/` so every comparison can be rerun directly.

The [model card](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters) and [alpha result closeout](results/pareto-switching-alpha/result.md) carry the complete paired intervals, blinded judge breakdowns, per-slot runtime witnesses, and limitations.

![Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition](docs/assets/alpha-full-eval.svg)

![Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)](docs/assets/phase1-pareto-screen.svg)

## How it works

A single frozen `Qwen/Qwen3-4B` trunk maintains one continuous attention KV cache across the full turn (and across multi-turn sessions). Both training and autoregressive decoding share [ModeTracker](chained_transformer/modes.py), a deterministic token-level state machine that assigns each token to one of four modes and routes the forward pass through the active LoRA slot in [ChainedModel](chained_transformer/model.py):

| Mode | Trigger | `prose` route | `think` route | `compose` route | Adapter config |
| --- | --- | --- | --- | --- | --- |
| `prompt` | System & user turns | frozen base | frozen base | frozen base | — |
| `think` | Inside `<think>...</think>` | frozen base | `think` LoRA | `think` LoRA | Rank 8 `qo+mlp` (180 layers, 57.8 MB) |
| `prose` | Visible answer text | `writer` LoRA | frozen base | `writer` LoRA | Rank 8 `qo+mlp` (180 layers, 57.8 MB) |
| `technical` | Fenced code blocks & `<tool_call>` | frozen base | frozen base | frozen base | 0 adapter calls (structural isolation) |

**Verified runtime slot isolation.** Every evaluation JSONL records exact per-slot token counts and adapter call counts. On `mixed_code_160`, `base` and `prompted` log `0` adapter calls; `prose_8e4` fires on all `27,239` `prose` tokens and `0` `think`/`technical` tokens; and `compose__think_3e4` executes the exact same `303,140` `think` tokens as `think_3e4` bit-for-bit, fires `writer` on all `27,294` `prose` tokens, and runs all `15,020` `technical` code tokens on the frozen base.

**Training.** Both specialists are rank-8 `qo+mlp` LoRAs trained on compact, licence-audited on-policy datasets (`--replay 0.25 --kl 0.1`, warmup + cosine schedule, selective `lm_head` projection): `writer-genz` (`prose_8e4`) trained for 1 epoch (96 steps, lr `8e-4`) on 768 placeholder-protected prose rewrites, and `thinker` (`think_3e4`) trained for 2 epochs (78 steps, lr `3e-4`) on 305 best-of-3 shortest execution-verified math and Python traces ([data card](release/DATA_CARD.md)).

## Live routing example

Real RTX 5080 output from `python -m chained_transformer.demo` (`Qwen/Qwen3-4B`, `seed=0`) on: *"Explain binary search briefly, then write a Python function `binary_search(nums: list[int], target: int) -> int` and state its time complexity."*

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

**Same `prose_8e4` weights with `--route always` (switching disabled, `stop=loop`, `handoffs=0`, `active=adapter=1082`):**
```text
[THINK · adapter]
<think>
okay so binary search is basically like the goated way to find something in a sorted list ...
this is so fire for how efficient it is, no cap. <<<P0>>> ... <<<P0>>> <<<P0>>> <<<P0>>>
```

## Quick start

You need Linux x86-64, Python `3.11.15`, and `uv` (GPU runs tested on RTX 5080 with PyTorch `2.14.0+cu130`; CPU rehearsal needs no GPU).

1. Install dependencies and run the CPU test gate:

   ```sh
   git clone https://github.com/philippesic/chained-transformer
   cd chained-transformer
   uv sync --locked
   uv run --locked python -m tools.check
   ```

2. Run the live streaming CLI directly from [Hugging Face](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters) (automatically downloads `Qwen/Qwen3-4B` and the 57.8 MB LoRA adapters on first run):

   ```sh
   # Interactive multi-turn Thinker + Writer composition in one shared KV cache
   uv run --locked python -m chained_transformer.demo \
     --thinker hf://philippesic/Qwen3-4B-Chained-Adapters/thinker \
     --writer hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz

   # Side-by-side: switched (prose) vs unswitched (always) on the exact same Writer weights
   uv run --locked python -m chained_transformer.demo \
     --adapter hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz \
     --compare \
     --prompt "Explain binary search briefly, write binary_search(nums, target), and state its complexity."
   ```

3. Or run a 30-second CPU-only rehearsal on a miniature random Qwen3 (`examples/demo.jsonl`):

   ```sh
   OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route prose --out artifacts/demo-prose
   OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route think --out artifacts/demo-think
   OMP_NUM_THREADS=2 uv run --locked python -m chained_transformer --route always --supervise prose --out artifacts/demo-plain
   ```

## This repository

The repository contains the full runtime, `ModeTracker`, training loop, Phase 1/Phase 2 dataset builders and evaluation harnesses, streaming CLI demo, and standalone plot generators.

| Task | Guide |
| --- | --- |
| Set up the environment and run checks | [Development](docs/development.md) |
| Understand handoffs, slots, and shared KV cache | [Architecture](docs/design.md) |
| Read the three-phase Pareto study design & stop rules | [Experiment protocol](docs/experiment.md) |
| Inspect alpha numbers, paired CIs, judge scores, and witnesses | [Alpha result closeout](results/pareto-switching-alpha/result.md) |
| Review dataset provenance, exclusions, and licences | [Data card](release/DATA_CARD.md) · [Licence ledger](docs/data-licences.md) |
| Browse prior findings and active task state | [Findings](FINDINGS.md) · [Current task](tasks/pareto-switching.md) |

Model weights, raw benchmark outputs, and intermediate datasets live under the gitignored `artifacts/` directory. The `results/` directory keeps the full research record, including negative and mixed results.

**What you can reproduce from public material.** Live `compose` and `--compare` inference using the published adapters on [Hugging Face](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters), the full evaluation and grading suite on public dev splits (HumanEval+, MATH500, IFEval, and the in-repo mixed-code/persona/multi-turn generators), and end-to-end Phase 1/Phase 2 retraining from the permissive prompt sources documented in [release/DATA_CARD.md](release/DATA_CARD.md).

## Compatibility

Tested on Linux x86-64 with one NVIDIA RTX 5080 (16 GB VRAM), PyTorch `2.14.0+cu130`, and `Qwen/Qwen3-4B` (`1cfa9a72`). The published adapters target `Qwen/Qwen3-4B` only and require `chained_transformer` (which routes per-token adapter slots inside the forward pass); they are not standard PEFT adapters for static merging.

## Acknowledgements

- [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B).
- Training and benchmark sources credited in [DATA_CARD.md](release/DATA_CARD.md) and [NOTICE](release/NOTICE.md), including `nvidia/OpenCodeInstruct`, `bigcode/self-oss-instruct-sc2-exec-filter-50k`, `OpenAssistant/oasst2`, EvalPlus HumanEval+, MATH-500, and IFEval / IFBench.

## Citation

```text
@software{pesic2026chainedtransformer,
  author = {Pesic, Philip},
  title  = {Chained Transformer: hot-swapping independently trained LoRA specialists inside one shared KV cache},
  year   = {2026},
  url    = {https://github.com/philippesic/chained-transformer}
}
```

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](release/NOTICE.md). Copyright 2026 Philip Pesic.
