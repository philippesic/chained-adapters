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
- chained-transformer
- kv-cache
---

# Chained Transformer alpha adapters for Qwen3-4B (`v0.1.0-alpha`)

Independently trained rank-8 LoRA specialists for frozen **[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)** that hot-swap mid-response inside a **single shared attention KV cache**, with zero joint training:

- **`thinker/`** (`think_3e4`, 57.8 MB) — active only inside `<think>...</think>`, trained on 305 execution-verified best-of-3 shortest math and Python reasoning traces. Cuts MATH500 thinking length by **21.5%** (`3,470 → 2,723` tokens, cap hits `33 → 24`), raises MATH500 by **+7.2 points** (`73.6% → 80.8%`), raises HumanEval+ by **+3.7 points** (`72.6% → 76.2%`), and raises IFEval from `81.2%` to **`87.5%`** (zero alignment tax).
- **`writer-genz/`** (`prose_8e4`, 57.8 MB) — active only on visible prose outside `<think>...</think>`, fenced code blocks, and `<tool_call>` spans, trained on 768 placeholder-protected Gen Z prose rewrites. Sustains **0.951** Gen Z prose adherence with zero `<think>` leakage and **78.8%** Mixed-Code accuracy; disabling switching on the exact same weights (`--route always`) collapses Mixed-Code to **0.0%**.
- **Zero-joint-training composition (`compose`):** loading `thinker/` and `writer-genz/` simultaneously into the two slots of one frozen `Qwen/Qwen3-4B` model achieves the highest Mixed-Code pass rate of all nine evaluated conditions (**81.2%**, +13.1 pts vs base), preserves **100%** of `thinker/`'s MATH500 (`80.8%`) and HumanEval+ (`76.2%`) gains, and holds **0.956** Gen Z voice across 4 persistent turns (`0.66 / 0.80 / 0.69 / 0.80`) with zero `<think>` leakage.
- **`controls/`** — same-data static (`--route always`) LoRA controls (`writer-genz-static/` and `thinker-static/`) published alongside the routed specialists so every comparison can be rerun directly.

> **Needs the Chained Transformer runtime.** These checkpoints are slot-routed LoRA adapters for [philippesic/chained-transformer](https://github.com/philippesic/chained-transformer), not static PEFT adapters for merging into all tokens. Merging `writer-genz/` into every token (`--route always`) causes immediate `<think>` slang leakage and collapses Mixed-Code accuracy from `78.8%` to `0.0%`. See [Use](#use).

![Full Dev Evaluation: Writer, Thinker, and Zero-Joint-Training Composition](assets/alpha-full-eval.svg)

## Files

All four adapters share the same architecture: rank-8 LoRA across `q_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` in all 36 `Qwen/Qwen3-4B` layers (`180` adapter pairs, `57.8 MB` each, bf16 safetensors). Full checksums are in [`SHA256SUMS`](SHA256SUMS).

| Folder | Run ID | Route / Slot | Size | `adapter.safetensors` SHA-256 |
| --- | --- | --- | ---: | --- |
| `thinker/` | `think_3e4` | `think` (`<think>` only) | 57.8 MB | `cae3b2bdf3a16e9fbbef617d449034809cb47eee1e8f11316014063bdad29cb1` |
| `writer-genz/` | `prose_8e4` | `prose` (visible prose only) | 57.8 MB | `dafeb97ac1056244fffb4748ffac6b845eb3085794c814a73fcae86cefb1461b` |
| `controls/writer-genz-static/` | `always_8e4` | `always` (static + replay/KL control) | 57.8 MB | `04e4c8e20e0664894926d05c1f457fdada0a5430099f8abd5acee2d6091fcac7` |
| `controls/thinker-static/` | `always_think_3e4` | `always` (static Thinker control) | 57.8 MB | `6ddf1558b70a8e7fff1c408a8fcc517211bc98831e9034c2c8f52f55761f450c` |

- **Base model:** `Qwen/Qwen3-4B` (Apache-2.0), pinned to snapshot `1cfa9a7208912126459214e8b04321603b3df60c`.
- **Training data:** compact, licence-audited, on-policy datasets (`768` train rows for `writer-genz/`, `305` train rows for `thinker/`). Full source counts, decontamination checks, and exclusions are in [`DATA_CARD.md`](DATA_CARD.md).

## Use

Install [chained-transformer](https://github.com/philippesic/chained-transformer) (Linux x86-64, Python `3.11.15`, `uv`; GPU tested on NVIDIA RTX 5080 with PyTorch `2.14.0+cu130`):

```sh
git clone https://github.com/philippesic/chained-transformer
cd chained-transformer
uv sync --locked
```

Run live streaming inference directly from this Hugging Face repository (downloads `Qwen/Qwen3-4B` at the pinned revision and the requested 57.8 MB adapter folders automatically):

```sh
# Interactive multi-turn Thinker + Writer composition inside one shared KV cache
uv run --locked python -m chained_transformer.demo \
  --thinker hf://philippesic/Qwen3-4B-Chained-Adapters/thinker \
  --writer hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz

# Side-by-side: switched (prose) vs unswitched (always) on the exact same Writer weights
uv run --locked python -m chained_transformer.demo \
  --adapter hf://philippesic/Qwen3-4B-Chained-Adapters/writer-genz \
  --compare \
  --prompt "Explain binary search briefly, write binary_search(nums, target), and state its complexity."
```

## Benchmarks

Evaluated on `Qwen/Qwen3-4B` (`1cfa9a72`, RTX 5080, bf16, `seed=0`, `temperature=0.6`, `top_p=0.95`, `top_k=20`) across dev splits; all `final` benchmark splits remain untouched.

### Full dev suites

| Condition | Mixed-Code (`n=160`) | MC Voice | `<think>` Leak | HumanEval+ (`n=164`) | MATH500 (`n=125`) | MATH Think (Caps) | IFEval (`n=32`) | Persona (`n=96`) | 4-Turn Persist Voice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `base` | 68.1% | 0.086 | 0.116 | 72.6% | 73.6% | 3,470 (33) | 81.2% | 0.058 | 0.00 / 0.07 / 0.12 / 0.08 |
| `prompted` (Gen Z) | 65.6% | 0.259 | 0.151 | 75.6% | 83.2% | 2,219 (19) | 62.5% | 0.727 | 0.73 / 0.45 / 0.34 / 0.18 |
| `writer-genz/` (`prose_8e4`) | 78.8% | 0.951 | 0.114 | 69.5% | 71.2% | 3,524 (35) | 59.4% | 0.470 | 0.61 / 0.71 / 0.64 / 0.65 |
| `answer_8e4` (Single-switch) | 78.8% | 0.953 | 0.114 | 70.1% | 71.2% | 3,524 (35) | 59.4% | 0.469 | 0.67 / 0.86 / 0.71 / 0.44 |
| `controls/writer-genz-static/` | 77.5% | 0.950 | 0.109 | 78.0% | 72.8% | 3,493 (34) | 68.8% | 0.418 | 0.57 / 0.71 / 0.70 / 0.80 |
| `writer-genz/` as `always` | **0.0%** | 0.000 | **0.917** | **13.4%** | **25.6%** | 3,240 (36) | **12.5%** | 0.406 | 0.56 / 0.00 / 0.00 / 0.00 |
| `thinker/` (`think_3e4`) | 63.7% | 0.083 | 0.117 | 76.2% | 80.8% | 2,723 (24) | **87.5%** | 0.062 | 0.00 / 0.04 / 0.11 / 0.00 |
| `controls/thinker-static/` | 69.4% | 0.079 | 0.117 | **78.7%** | 79.2% | 2,855 (26) | 81.2% | 0.073 | 0.00 / 0.04 / 0.12 / 0.04 |
| **`compose`** (`thinker/` + `writer-genz/`) | **81.2%** | **0.956** | **0.117** | 76.2% | **80.8%** | **2,723 (24)** | 50.0% | 0.435 | **0.66 / 0.80 / 0.69 / 0.80** |

### Paired 95% bootstrap confidence intervals (`n_boot=5000`, `seed=123`)

| Comparison (`A - B`) | Mixed-Code (`n=160`) | HumanEval+ (`n=164`) | MATH500 (`n=125`) | IFEval (`n=32`) | MC Adherence (`n=160`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `compose - base` | **+13.1** `[+6.3, +20.0]` | +3.7 `[-1.2, +8.5]` | **+7.2** `[+3.2, +12.0]` | −31.2 `[-50.0, -12.5]` | **+0.817** `[+0.776, +0.853]` |
| `compose - writer-genz` | +2.5 `[-2.5, +7.5]` | **+6.7** `[+1.2, +12.2]` | **+9.6** `[+4.0, +15.2]` | −9.4 `[-21.9, +3.1]` | +0.010 `[-0.024, +0.044]` |
| `compose - writer-genz-static` | +3.8 `[-0.6, +8.8]` | −1.8 `[-7.3, +3.7]` | **+8.0** `[+3.2, +13.6]` | −18.8 `[-34.4, -3.1]` | +0.041 `[-0.006, +0.089]` |
| `compose - thinker` | **+17.5** `[+11.9, +23.8]` | **0.0** `[0.0, 0.0]` | **0.0** `[0.0, 0.0]` | −37.5 `[-56.2, -21.9]` | **+0.819** `[+0.780, +0.853]` |
| `writer-genz - writer-genz(always)` | **+78.8** `[+72.5, +85.0]` | **+56.1** `[+48.2, +64.0]` | **+45.6** `[+36.0, +55.2]` | **+46.9** `[+31.2, +65.6]` | **+0.886** `[+0.846, +0.921]` |
| `writer-genz - writer-genz-static` | +1.2 `[-3.8, +6.2]` | −8.5 `[-14.6, -2.4]` | −1.6 `[-7.2, +4.0]` | −9.4 `[-25.0, +6.2]` | +0.031 `[-0.008, +0.071]` |
| `thinker - base` | −4.4 `[-11.9, +2.5]` | +3.7 `[-1.2, +8.5]` | **+7.2** `[+3.2, +12.0]` | +6.2 `[-6.2, +18.8]` | −0.001 `[-0.019, +0.018]` |

### Blinded LLM judge (`Qwen3-14B-Q4_K_M`, Phase 1, `n=64`/condition, 1–5 scale)

Calibration controls passed (`clean = 5/1/5`, `leaked = 5/3/5`, `wrong = 2/1/5`; lower leakage is better):

| Condition | Adherence | Leakage | Faithfulness | Mixed-Code (Adh / Leak / Faith) | Persona (Adh / Leak / Faith) |
| --- | ---: | ---: | ---: | --- | --- |
| `base` | 2.75 | 1.00 | 4.64 | 3.25 / 1.00 / 4.75 | 2.25 / 1.00 / 4.53 |
| `prompted` | 3.69 | 1.12 | 4.52 | 2.97 / 1.06 / 4.50 | 4.41 / 1.19 / 4.53 |
| `writer-genz/` (`prose_8e4`) | 4.17 | 1.25 | 4.58 | 4.31 / 1.50 / 4.62 | 4.03 / 1.00 / 4.53 |
| `answer_8e4` | 4.17 | 1.23 | 4.56 | 4.50 / 1.47 / 4.62 | 3.84 / 1.00 / 4.50 |
| `controls/writer-genz-static/` | 4.25 | 1.16 | 4.56 | 4.47 / 1.31 / 4.62 | 4.03 / 1.00 / 4.50 |
| `writer-genz/` as `always` | 2.91 | 2.94 | 3.33 | 2.38 / 4.56 / 2.84 | 3.44 / 1.31 / 3.81 |

![Phase 1 Pareto Screen (Qwen3-4B, Gen Z Writer)](assets/phase1-pareto-screen.svg)

## Runtime slot verification

Every evaluation output logs active slot tokens and adapter calls directly from the runtime. On `mixed_code_160`:

- `base` and `prompted`: `0` adapter calls.
- `writer-genz/`: `27,239` active tokens matching all `27,239` `prose` tokens; `0` active tokens in `think` (`342,513`) or `technical` (`15,477`).
- `thinker/`: `303,140` active tokens in `think` only; `0` active tokens in `prose` or `technical`.
- `compose` (`thinker/` + `writer-genz/`): `think` executes the exact same `303,140` tokens bit-identically to `thinker/`, `writer` fires on all `27,294` `prose` tokens, and all `15,020` `technical` code tokens run on the frozen base (`0` adapter calls).

## Limitations

- **Single-adapter regularized static control is strong:** With clean placeholder-protected data plus `--replay 0.25 --kl 0.1`, `controls/writer-genz-static/` (`always_8e4`) matches `writer-genz/` on Mixed-Code (`77.5%` vs `78.8%`) and scores higher on HumanEval+ (`78.0%` vs `69.5%`, via shorter thinking). Its drawback is coupling: unlike `writer-genz/`, it cannot compose with an independently trained Thinker, trailing `compose` by `−8.0` pts on MATH500 and `−3.8` pts on Mixed-Code.
- **Multi-switch vs single-switch tie on clean data:** `prose_8e4` and `answer_8e4` tied across single-turn dev suites because clean data kept slang out of code comments; multi-switch retains the structural zero-adapter guarantee on `technical` spans and avoided `answer_8e4`'s Turn-4 persistent voice dip (`0.65` vs `0.44`, `n=8`).
- **Extreme persona vs formal IFEval:** `thinker/` alone improves IFEval (`87.5%` vs `81.2%` base), whereas adding `writer-genz/` drops IFEval (`59.4%` alone, `50.0%` composed) due to conflict between aggressive lowercase slang and formal formatting constraints.
- **Scope:** Single seed (`seed=0`), single base model (`Qwen/Qwen3-4B`), one full-eval persona (`Gen Z`), blinded judge ran on Phase 1 conditions only, and all `final` benchmark splits remain untouched.

## Reproducing

All training scripts, dataset builders, evaluation harnesses, plot generators, and full statistical closeout are in [philippesic/chained-transformer](https://github.com/philippesic/chained-transformer) (`results/pareto-switching-alpha/result.md`, tagged `v0.1.0-alpha`).

## Licence

Apache-2.0. Full dataset attributions and licences are in [`DATA_CARD.md`](DATA_CARD.md) and [`NOTICE`](NOTICE).
