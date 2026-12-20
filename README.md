<div align="center">

<img src="docs/assets/chained-adapters.svg" width="88" alt="Chained Adapters logo">

# Chained Adapters

**Switch LoRA adapters mid-response on Qwen3-4B**

[![Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20Adapters-Qwen3--4B--Chained--Adapters-ffcc4d)](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters)
[![Release](https://img.shields.io/github/v/tag/philippesic/chained-adapters?label=release&color=65b78c)](https://github.com/philippesic/chained-adapters/tree/main)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Live example](#live-routing-example) · [Repository](#this-repository)

</div>

Ask for an explanation, a Python function and a summary. The **Thinker** works through the problem, the **Writer** explains it in Gen Z slang, and frozen `Qwen/Qwen3-4B` writes the fenced code. The Writer then picks up where it left off. All three share one attention cache (KV cache), so the model keeps the full context at every switch.

The two adapters train separately. Combining them without further training gave the highest Mixed-Code pass rate of nine setups (**81.2%** vs **68.1%** for base) and matched the Thinker alone on math and Python. **For strict instructions, prefer the Thinker alone.** Adding the Writer dropped IFEval from **87.5%** to **50.0%**. These are single-seed dev results.

## Quick start

Use Linux x86-64, Python `3.11.15` and `uv`. We tested the live demo on an RTX 5080 (16 GB) with PyTorch `2.14.0+cu130`. For a CPU-only rehearsal, skip step 2.

1. Install the runtime and run the CPU checks.

   ```sh
   git clone https://github.com/philippesic/chained-adapters
   cd chained-adapters
   uv sync --locked
   uv run --locked python -m tools.check
   ```

2. Choose a demo. The first run downloads the base model and requested [adapters](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters). Use `/stats` to inspect the session and `/quit` to exit.

   ```sh
   # Interactive multi-turn Thinker + Writer composition in one shared KV cache
   uv run --locked python -m chained_adapters.demo \
     --thinker hf://philippesic/Qwen3-4B-Chained-Adapters/thinker \
     --writer hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz

   # Side-by-side: switched (prose) vs unswitched (always) on the exact same Writer weights
   uv run --locked python -m chained_adapters.demo \
     --adapter hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz \
     --compare \
     --prompt "Explain binary search briefly, write binary_search(nums, target), and state its complexity."
   ```

3. To check training and routing in about 30 seconds on CPU, use the tiny random Qwen3 and `examples/demo.jsonl`. These runs produce no meaningful answers.

   ```sh
   OMP_NUM_THREADS=2 uv run --locked python -m chained_adapters --route prose --out artifacts/demo-prose
   OMP_NUM_THREADS=2 uv run --locked python -m chained_adapters --route think --out artifacts/demo-think
   OMP_NUM_THREADS=2 uv run --locked python -m chained_adapters --route always --supervise prose --out artifacts/demo-plain
   ```

## Results

We tested `v0.1.0-alpha` on one frozen model (`Qwen/Qwen3-4B`, `1cfa9a72`), one seed (`0`) and one full-evaluation persona (Gen Z). All scores use dev splits. **The `final` benchmark splits remain untouched.**

Mixed-Code checks whether the Python passes tests and the answer includes prose before and after the code. Voice measures Gen Z style separately, averaged over finished Mixed-Code answers. Parentheses give sample sizes.

| Setup | Mixed-Code (160) | Voice | HumanEval+ (164) | MATH500 (125) | IFEval (32) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 68.1% | 0.086 | 72.6% | 73.6% | 81.2% |
| Gen Z system prompt | 65.6% | 0.259 | 75.6% | 83.2% | 62.5% |
| Thinker | 63.7% | 0.083 | 76.2% | 80.8% | 87.5% |
| Writer | 78.8% | 0.951 | 69.5% | 71.2% | 59.4% |
| Static Writer | 77.5% | 0.950 | 78.0% | 72.8% | 68.8% |
| **Thinker + Writer** | 81.2% | 0.956 | 76.2% | 80.8% | 50.0% |

Compared with base, composition gained **13.1 percentage points** on Mixed-Code (paired 95% bootstrap interval +6.3 to +20.0) and **7.2 points** on MATH500 (+3.2 to +12.0). Mean MATH500 thinking fell **21.5%**, from 3,470 to 2,723 tokens. The model hit the token limit 24 times, down from 33.

### When does switching help?

- **Use the Writer where it trained.** Running the same `prose_8e4` weights on every token dropped Mixed-Code from 78.8% to 0.0%. The model got stuck in `<think>`.
- **A dedicated static Writer is competitive.** Trained with replay and KL regularization, `always_8e4` scored higher than the routed Writer on HumanEval+. It also controls reasoning, so it cannot run as trained alongside an independent Thinker. The Mixed-Code lead for composition over this control was uncertain (+3.8 points, 95% interval −0.6 to +8.8).
- **Switching back for code gave no clear single-turn advantage.** On clean dev data, repeated switching (`prose_8e4`) and switching once after thinking (`answer_8e4`) effectively tied. Both scored 78.8% on Mixed-Code. Only `prose` guarantees the Writer stays off during fenced code and tool calls.
- **Style can interfere with instructions.** The Thinker alone (`think_3e4`) improved IFEval over base in this small sample. The lowercase Gen Z style conflicts with casing and punctuation rules, and performance also fell on prompts without an obvious conflict.

The [full alpha report](results/pareto-switching-alpha/result.md) covers all nine setups, paired intervals, four-turn conversations, blinded judging and adapter counts.

![Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition](docs/assets/alpha-full-eval.svg)

## How it works

Training and decoding use the same [ModeTracker](chained_adapters/modes.py). As the model crosses a boundary, [ChainedModel](chained_adapters/model.py) changes which adapter runs on the next forward pass. Previously cached tokens stay in place.

| Part of the conversation | Active in `compose` |
| --- | --- |
| System and user prompts | Frozen base |
| `<think>...</think>` | Thinker |
| Visible prose | Writer |
| Fenced code and `<tool_call>` spans | Frozen base |

On Mixed-Code, the Thinker processed the same 303,140 tokens alone and in composition. The Writer handled all 27,294 prose tokens in composition. The runtime recorded zero adapter calls on the 15,020 technical tokens and zero calls throughout the base and prompted runs.

Each specialist is a 57.8 MB rank-8 LoRA. The Thinker learned from 305 verified math and Python traces. The Writer learned from 768 rewrites with code and math protected by placeholders. See the [data card](release/DATA_CARD.md) for selection and verification.

![Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)](docs/assets/phase1-pareto-screen.svg)

## Live routing example

In this RTX 5080 demo (`seed=0`), we asked for binary search, Python code and its complexity. The excerpt shows three handoffs in one 1,229-token cache (814 Thinker tokens, 301 Writer tokens).

```text
[THINK · think]
... It works by repeatedly dividing the search interval in half ...
[PROSE · writer]
binary search is like this fire algo that finds stuff in a sorted list by splitting
the list in half each time ...
[TECHNICAL · base]
def binary_search(arr, target):
    left = 0
    right = len(arr) - 1
    ...
[PROSE · writer]
... binary search is highkey fire because it runs in **O(log n)** time ...
```

With the Writer alone on every token (`--route always`), the demo stopped in a loop after zero handoffs and 1,082 active adapter tokens.

```text
[THINK · adapter]
<think>
okay so binary search is basically like the goated way to find something in a sorted list ...
this is so fire for how efficient it is, no cap. <<<P0>>> ... <<<P0>>> <<<P0>>> <<<P0>>>
```

## This repository

The [published adapters](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters) require the `chained_adapters` runtime and target only `Qwen/Qwen3-4B`. Static PEFT merging removes the switches.

| Task | Guide |
| --- | --- |
| Set up the environment and run checks | [Development](docs/development.md) |
| Understand handoffs, slots, and shared KV cache | [Architecture](docs/design.md) |
| Read the three-phase Pareto study design & stop rules | [Experiment protocol](docs/experiment.md) |
| Check scores, confidence intervals and runtime logs | [Alpha report](results/pareto-switching-alpha/result.md) |
| Review dataset provenance, exclusions, and licences | [Data card](release/DATA_CARD.md) · [Licence ledger](docs/data-licences.md) |
| Browse prior findings and active task state | [Findings](FINDINGS.md) · [Current task](tasks/pareto-switching.md) |

The repository includes dataset builders, training scripts and dev evaluations. Local checkpoints, intermediate data and raw outputs stay in the ignored `artifacts/` directory.

## Acknowledgements

- [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B).
- Training and benchmark sources credited in [DATA_CARD.md](release/DATA_CARD.md) and [NOTICE](release/NOTICE.md), including `nvidia/OpenCodeInstruct`, `bigcode/self-oss-instruct-sc2-exec-filter-50k`, `OpenAssistant/oasst2`, EvalPlus HumanEval+, MATH-500, and IFEval / IFBench.

## Citation

```text
@software{pesic2026chainedadapters,
  author = {Pesic, Philip},
  title  = {Chained Adapters: Switching LoRA specialists mid-response on Qwen3-4B},
  year   = {2026},
  url    = {https://github.com/philippesic/chained-adapters}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](release/NOTICE.md). Copyright 2026 Philip Pesic.
