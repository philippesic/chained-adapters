---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: adapter
pipeline_tag: text-generation
datasets:
- bigcode/self-oss-instruct-sc2-exec-filter-50k
- nvidia/OpenCodeInstruct
- OpenAssistant/oasst2
tags:
- lora
- adapter
- qwen3
- specialist-switching
- composable-adapters
- chained-adapters
- kv-cache
---

# Chained Adapters for Qwen3-4B

These 57.8 MB LoRA adapters switch during a single response from [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B). Both use the same KV cache, so you can pair a concise Thinker with a Gen Z Writer without training them together.

| Choose | What runs |
| --- | --- |
| `thinker/` alone | The Thinker handles `<think>...</think>`. The base model writes the answer. |
| `writer-genz/` alone | The base model reasons. The Writer adds lowercase slang to visible prose. |
| Both (`compose`) | The Thinker reasons and the Writer explains. The base model handles fenced code and tool calls. |

**For strict formatting, start with the Thinker alone.** On 32 IFEval dev prompts it scored 87.5%, up from 81.2% for base. The Writer scored 59.4% alone and 50.0% in composition.

## Use

Use the [Chained Adapters runtime](https://github.com/philippesic/chained-adapters) on Linux x86-64 with Python `3.11.15` and `uv`. We tested on an NVIDIA RTX 5080 with PyTorch `2.14.0+cu130`.

```sh
git clone https://github.com/philippesic/chained-adapters
cd chained-adapters
uv sync --locked
```

The demo downloads the pinned base model and requested adapters on first use. Run one command at a time. Type `/stats` for session counts or `/quit` to exit.

```sh
# Thinker only
uv run --locked python -m chained_adapters.demo \
  --adapter hf://philippesic/Qwen3-4B-Chained-Adapters/thinker

# Interactive multi-turn Thinker + Writer composition inside one shared KV cache
uv run --locked python -m chained_adapters.demo \
  --thinker hf://philippesic/Qwen3-4B-Chained-Adapters/thinker \
  --writer hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz

# Side-by-side: switched (prose) vs unswitched (always) on the exact same Writer weights
uv run --locked python -m chained_adapters.demo \
  --adapter hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz \
  --compare \
  --prompt "Explain binary search briefly, write binary_search(nums, target), and state its complexity."
```

For the Writer alone, omit `--compare` from the last command. The demo reads the default route from the adapter manifest.

**Do not merge these specialists into the base model with PEFT.** Applying `writer-genz/` to every token (`--route always`) trapped the model in `<think>` and dropped Mixed-Code from 78.8% to 0.0%. For an always-on Writer, use the separately trained `controls/writer-genz-static/`.

## Dev results

We tested `v0.1.0-alpha` on frozen `Qwen/Qwen3-4B` only, with one seed (`0`) and one fully evaluated persona (Gen Z). All `final` benchmark splits remain untouched. Column headings include sample sizes.

| Setup | Mixed-Code (160) | HumanEval+ (164) | MATH500 (125) | IFEval (32) |
| --- | ---: | ---: | ---: | ---: |
| Base | 68.1% | 72.6% | 73.6% | 81.2% |
| Thinker | 63.7% | 76.2% | 80.8% | 87.5% |
| Writer | 78.8% | 69.5% | 71.2% | 59.4% |
| **Both** | 81.2% | 76.2% | 80.8% | 50.0% |
| Static Writer | 77.5% | 78.0% | 72.8% | 68.8% |
| Static Thinker | 69.4% | 78.7% | 79.2% | 81.2% |

- **Thinker + Writer** scored highest on Mixed-Code across nine setups, matching the Thinker on MATH500 and HumanEval+. The combined model used 21.5% fewer thinking tokens on MATH500 than base (2,723 vs 3,470 on average).
- The combined model scored **0.956 for Gen Z style** on finished Mixed-Code answers. The separate four-turn test scored 0.66, 0.80, 0.69 and 0.80 across eight conversations. The reasoning leakage score was 0.117 vs 0.116 for base. The blinded judge covered Phase 1 only.
- **Static Writer** (`always_8e4`) trained with replay and KL regularization. It was competitive on Mixed-Code and beat the routed Writer on HumanEval+, but its always-on route cannot accommodate an independent Thinker.
- **Repeated switching** (`prose_8e4`) and a single switch after thinking (`answer_8e4`) effectively tied on clean single-turn dev suites. Repeated switching keeps the Writer off during fenced code and tool calls.

See the [full report](https://github.com/philippesic/chained-adapters/blob/main/results/pareto-switching-alpha/result.md) for paired confidence intervals, judge scores, runtime counts and reproduction steps.

![Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition](assets/alpha-full-eval.svg)

![Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)](assets/phase1-pareto-screen.svg)

## Files and verification

All four checkpoints use the Apache-2.0 base model at revision `1cfa9a7208912126459214e8b04321603b3df60c`. Each contains 180 rank-8 LoRA pairs in bf16, covering `q_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj` in all 36 layers.

| Folder | Training run | Default route |
| --- | --- | --- |
| `thinker/` | `think_3e4` | `think` |
| `writer-genz/` | `prose_8e4` | `prose` |
| `controls/writer-genz-static/` | `always_8e4` | `always` |
| `controls/thinker-static/` | `always_think_3e4` | `always` |

For a full download, run `sha256sum -c SHA256SUMS` from the snapshot root. For individual files, compare against these hashes or the [full manifest](SHA256SUMS).

| Folder | SHA-256 of `adapter.safetensors` |
| --- | --- |
| `thinker/` | `cae3b2bdf3a16e9fbbef617d449034809cb47eee1e8f11316014063bdad29cb1` |
| `writer-genz/` | `dafeb97ac1056244fffb4748ffac6b845eb3085794c814a73fcae86cefb1461b` |
| `controls/writer-genz-static/` | `04e4c8e20e0664894926d05c1f457fdada0a5430099f8abd5acee2d6091fcac7` |
| `controls/thinker-static/` | `6ddf1558b70a8e7fff1c408a8fcc517211bc98831e9034c2c8f52f55761f450c` |

## Training and licence

The Thinker trained on 305 verified math and Python traces. The Writer trained on 768 prose rewrites with technical content protected by placeholders. See the [data card](DATA_CARD.md) for sources and exclusions.

The adapters use [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
