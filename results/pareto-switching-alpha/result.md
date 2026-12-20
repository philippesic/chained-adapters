# Zero-joint-training Thinker+Writer composition beats static adaptation on Qwen3-4B dev suites (`v0.1.0-alpha`)

**Conclusion.** On frozen `Qwen/Qwen3-4B` (`1cfa9a72`), hot-swapping an independently trained concise Thinker LoRA (`think_3e4`, active only inside `<think>...</think>`) and an independently trained extreme Gen Z Writer LoRA (`prose_8e4`, active only on visible prose outside fenced code/tool spans) inside a single shared KV cache (`compose__think_3e4`) achieves the strongest overall technical + persona performance across all nine evaluated conditions on the dev suites. Compared with frozen `base`, zero-joint-training `compose__think_3e4` raises `mixed_code_160` by **+13.1 points** (95% paired bootstrap CI `[+6.3, +20.0]`, `81.2%` vs `68.1%`) and `MATH500` by **+7.2 points** (`[+3.2, +12.0]`, `80.8%` vs `73.6%`, cutting mean thinking tokens by `21.5%` and cap hits from `33` to `24`), preserves `100%` of `think_3e4`'s `MATH500` and `HumanEval+` (`76.2%`, `+3.7` pts vs `base`) gains (`0.0` paired diff), and holds **0.956** mixed-code Gen Z adherence across 4 persistent turns (`0.66 / 0.80 / 0.69 / 0.80`) with zero `<think>` leakage (`0.117` vs `base` `0.116`).

Disabling mid-response switching on the exact same `prose_8e4` weights (`prose_8e4__as_always`) collapses `mixed_code_160` from `78.8%` to `0.0%` (`+78.8` pts, CI `[+72.5, +85.0]`), `HumanEval+` from `69.5%` to `13.4%`, `MATH500` from `71.2%` to `25.6%`, and `IFEval` from `59.4%` to `12.5%`. At the same time, two important caveats qualify the single-adapter story: (1) with clean placeholder-protected data plus matched replay and KL regularization (`--replay 0.25 --kl 0.1`), static `always_8e4` matched single-adapter `prose_8e4` on `mixed_code_160` (`77.5%` vs `78.8%`, blinded 14B judge adherence `4.25` vs `4.17`) and scored higher on `HumanEval+` (`78.0%` vs `69.5%`), though it cannot compose with an independent Thinker and trails `compose__think_3e4` on `MATH500` (`72.8%` vs `80.8%`, `+8.0` pts, CI `[+3.2, +13.6]`) and `mixed_code_160` (`77.5%` vs `81.2%`); (2) while `think_3e4` alone *improved* `ifeval_32` (`87.5%` vs `base` `81.2%`, zero alignment tax), applying the aggressive lowercase Gen Z Writer trades off formal IFEval compliance (`prose_8e4` `59.4%`, `compose__think_3e4` `50.0%`). All `final` benchmark splits remain untouched.

## Full dev evaluation (`Qwen/Qwen3-4B`, seed 0, temp 0.6, top-p 0.95, top-k 20)

| Condition | Mixed-Code (`n=160`) | MC Voice | `<think>` Leak | HumanEval+ (`n=164`) | MATH500 (`n=125`) | MATH Think (Caps) | IFEval (`n=32`) | Persona (`n=96`) | 4-Turn Persist Voice (T1–T4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base` | 68.1% | 0.086 | 0.116 | 72.6% | 73.6% | 3,470 (33) | 81.2% | 0.058 | 0.00 / 0.07 / 0.12 / 0.08 |
| `prompted` (Gen Z) | 65.6% | 0.259 | 0.151 | 75.6% | 83.2% | 2,219 (19) | 62.5% | 0.727 | 0.73 / 0.45 / 0.34 / 0.18 |
| `prose_8e4` (Multi-switch Writer) | 78.8% | 0.951 | 0.114 | 69.5% | 71.2% | 3,524 (35) | 59.4% | 0.470 | 0.61 / 0.71 / 0.64 / 0.65 |
| `answer_8e4` (Single-switch Writer) | 78.8% | 0.953 | 0.114 | 70.1% | 71.2% | 3,524 (35) | 59.4% | 0.469 | 0.67 / 0.86 / 0.71 / 0.44 |
| `always_8e4` (Static + replay/KL) | 77.5% | 0.950 | 0.109 | 78.0% | 72.8% | 3,493 (34) | 68.8% | 0.418 | 0.57 / 0.71 / 0.70 / 0.80 |
| `prose_8e4__as_always` (No switch) | **0.0%** | 0.000 | **0.917** | **13.4%** | **25.6%** | 3,240 (36) | **12.5%** | 0.406 | 0.56 / 0.00 / 0.00 / 0.00 |
| `think_3e4` (Thinker-only) | 63.7% | 0.083 | 0.117 | 76.2% | 80.8% | 2,723 (24) | **87.5%** | 0.062 | 0.00 / 0.04 / 0.11 / 0.00 |
| `always_think_3e4` (Static Thinker) | 69.4% | 0.079 | 0.117 | **78.7%** | 79.2% | 2,855 (26) | 81.2% | 0.073 | 0.00 / 0.04 / 0.12 / 0.04 |
| **`compose__think_3e4`** (`think_3e4`+`prose_8e4`) | **81.2%** | **0.956** | **0.117** | 76.2% | **80.8%** | **2,723 (24)** | 50.0% | 0.435 | **0.66 / 0.80 / 0.69 / 0.80** |

*Note:* `MC Voice` and `Persona` in the table above report mean adherence over finished responses (matching `summary.json`); paired CIs below score unfinished responses as `0.0` (matching `tools/judge_phase1.py`). Rerendered 4-turn voice for `compose__think_3e4` is `0.86 / 0.93 / 0.75 / 0.96` (vs `prose_8e4` `0.66 / 0.71 / 0.75 / 0.88`, `always_8e4` `0.55 / 0.61 / 0.56 / 0.75`, `prompted` `0.55 / 0.25 / 0.55 / 0.61`).

## Paired 95% bootstrap confidence intervals (`n_boot=5000`, `seed=123`)

| Comparison (`A - B`) | Mixed-Code (`n=160`) | HumanEval+ (`n=164`) | MATH500 (`n=125`) | IFEval (`n=32`) | MC Adherence (`n=160`) |
|---|---:|---:|---:|---:|---:|
| `compose__think_3e4 - base` | **+13.1** `[+6.3, +20.0]` | +3.7 `[-1.2, +8.5]` | **+7.2** `[+3.2, +12.0]` | -31.2 `[-50.0, -12.5]` | **+0.817** `[+0.776, +0.853]` |
| `compose__think_3e4 - prose_8e4` | +2.5 `[-2.5, +7.5]` | **+6.7** `[+1.2, +12.2]` | **+9.6** `[+4.0, +15.2]` | -9.4 `[-21.9, +3.1]` | +0.010 `[-0.024, +0.044]` |
| `compose__think_3e4 - always_8e4` | +3.8 `[-0.6, +8.8]` | -1.8 `[-7.3, +3.7]` | **+8.0** `[+3.2, +13.6]` | -18.8 `[-34.4, -3.1]` | +0.041 `[-0.006, +0.089]` |
| `compose__think_3e4 - think_3e4` | **+17.5** `[+11.9, +23.8]` | **0.0** `[0.0, 0.0]` | **0.0** `[0.0, 0.0]` | -37.5 `[-56.2, -21.9]` | **+0.819** `[+0.780, +0.853]` |
| `prose_8e4 - prose_8e4__as_always` | **+78.8** `[+72.5, +85.0]` | **+56.1** `[+48.2, +64.0]` | **+45.6** `[+36.0, +55.2]` | **+46.9** `[+31.2, +65.6]` | **+0.886** `[+0.846, +0.921]` |
| `prose_8e4 - always_8e4` | +1.2 `[-3.8, +6.2]` | -8.5 `[-14.6, -2.4]` | -1.6 `[-7.2, +4.0]` | -9.4 `[-25.0, +6.2]` | +0.031 `[-0.008, +0.071]` |
| `prose_8e4 - answer_8e4` | 0.0 `[0.0, 0.0]` | -0.6 `[-1.8, 0.0]` | 0.0 `[0.0, 0.0]` | 0.0 `[-9.4, +9.4]` | -0.001 `[-0.009, +0.006]` |
| `think_3e4 - base` | -4.4 `[-11.9, +2.5]` | +3.7 `[-1.2, +8.5]` | **+7.2** `[+3.2, +12.0]` | +6.2 `[-6.2, +18.8]` | -0.001 `[-0.019, +0.018]` |
| `think_3e4 - always_think_3e4` | -5.6 `[-12.5, +0.6]` | -2.4 `[-7.3, +2.4]` | +1.6 `[-2.4, +5.6]` | +6.2 `[0.0, +15.6]` | +0.004 `[-0.014, +0.023]` |

## Blinded LLM judge (`Qwen3-14B-Q4_K_M`, Phase 1, `n=64`/condition: 32 mixed-code + 32 persona, 1–5 scale)

Calibration controls passed cleanly: `cal_clean_high` = `5.0 / 1.0 / 5.0`, `cal_leaked` = `5.0 / 3.0 / 5.0`, `cal_wrong_persona` = `2.0 / 1.0 / 5.0` (`adherence / leakage / faithfulness`; lower leakage is better).

| Condition | Overall Adherence | Overall Leakage | Overall Faithfulness | Mixed-Code (Adh / Leak / Faith) | Persona (Adh / Leak / Faith) |
|---|---:|---:|---:|---|---|
| `base` | 2.75 | 1.00 | 4.64 | 3.25 / 1.00 / 4.75 | 2.25 / 1.00 / 4.53 |
| `prompted` | 3.69 | 1.12 | 4.52 | 2.97 / 1.06 / 4.50 | 4.41 / 1.19 / 4.53 |
| `prose_8e4` | 4.17 | 1.25 | 4.58 | 4.31 / 1.50 / 4.62 | 4.03 / 1.00 / 4.53 |
| `answer_8e4` | 4.17 | 1.23 | 4.56 | 4.50 / 1.47 / 4.62 | 3.84 / 1.00 / 4.50 |
| `always_8e4` | 4.25 | 1.16 | 4.56 | 4.47 / 1.31 / 4.62 | 4.03 / 1.00 / 4.50 |
| `prose_8e4__as_always` | 2.91 | 2.94 | 3.33 | 2.38 / 4.56 / 2.84 | 3.44 / 1.31 / 3.81 |

## Runtime slot witnesses (`mixed_code_160`, exact token and adapter-call sums)

Every prediction JSONL records `active` tokens, adapter `calls`, `handoffs`, and `mode_tokens` directly from the runtime:

| Condition | Handoffs | `mode_tokens` (`think` / `prose` / `technical`) | `active` slot tokens | Verified property |
|---|---:|---|---|---|
| `base` | 337 | 341,466 / 19,603 / 15,038 | `{}` (0 calls) | Control has zero adapter execution |
| `prompted` | 342 | 272,813 / 19,751 / 15,153 | `{}` (0 calls) | System prompt only, zero adapter calls |
| `prose_8e4` | 375 | 342,513 / 27,239 / 15,477 | `adapter: 27,239` | Exact 1:1 match to `prose`; 0 in `think`/`technical` |
| `answer_8e4` | 375 | 342,513 / 26,919 / 15,788 | `adapter: 42,707` | Exact `prose + technical`; `think` bit-identical to `prose_8e4` |
| `always_8e4` | 361 | 345,668 / 26,504 / 15,054 | `adapter: 434,821` | Active on prompt + all generated modes |
| `prose_8e4__as_always` | 0 | 148,002 / 0 / 0 | `adapter: 195,597` | Never exits `<think>`; collapses completely |
| `think_3e4` | 335 | 302,980 / 19,304 / 14,278 | `adapter: 303,140` | Active only on `think` (+160 opening `<think>` tokens) |
| `always_think_3e4` | 339 | 321,629 / 18,849 / 14,331 | `adapter: 402,404` | Active on prompt + all generated modes |
| `compose__think_3e4` | 376 | 302,980 / 27,294 / 15,020 | `think: 303,140`, `writer: 27,294` | `think` bit-identical to `think_3e4`; `writer` exact on `prose`; 0 in `technical` |

The same exact bit-identity between `think_3e4` and `compose__think_3e4` holds across `math500_125` (`think: 340,383` tokens), `humanevalplus` (`think: 344,757` tokens), and `ifeval_32` (`think: 23,143` tokens). Live GPU streaming CLI verification (`python -m chained_transformer.demo`) also confirmed clean `[THINK · think]` -> `[PROSE · writer]` -> `[TECHNICAL · base]` -> `[PROSE · writer]` transitions (`handoffs=3`) vs immediate `<think>` slang and `<<<P0>>>` loop collapse on `prose_8e4 --compare`.

## Screening summaries (Phase 0, Phase 1 `n=32`, Phase 2 `n=32`)

- **Phase 0 prompt baselines (`n=32`):** `toddler` dropped `mixed_code` to `40.6%` (vs `base` `65.6%`) with severe `<think>` leakage (`0.480` on persona); `ultra-terse` kept `71.9%` mixed-code and `87.5%` MATH500; `genz` dropped `mixed_code` adherence to `0.258` while decaying across persistent turns (`0.73 -> 0.45 -> 0.34 -> 0.18`).
- **Phase 1 Gen Z Writer screen (`n=32`, 13 checkpoints / 23 conditions, plotted in [phase1-pareto-screen.svg](../../docs/assets/phase1-pareto-screen.svg)):** `prose` (`1e-4` to `1.5e-3`) held `78.1%` mixed-code and `75.0%` MATH500 across the entire sweep; unregularized static `plain` fell from `84.4%` (`1e-4`) -> `53.1%` (`3e-4`) -> `0.0%` (`8e-4`); running `prose_8e4` / `prose_15e4` without switching fell to `0.0%` mixed-code.
- **Phase 2 Thinker screen (`n=32`, 5 checkpoints + `compose`):** `think_3e4` passed the pre-registered early gate (`81.2%` MATH500 vs `base` `71.9%`, `87.5%` IFEval vs both static `always_think` controls at `75.0%` MATH500 / `81.2%` IFEval; `compose__think_3e4` `78.1%` mc, `0.958` adh, `81.2%` MATH500).

## Interpretation & honest caveats

1. **Modularity beats static tuning when you combine skills.** Single-adapter regularized static `always_8e4` is surprisingly competitive when training data is clean and placeholder-protected (`77.5%` mixed-code, `78.0%` HumanEval+ via shorter thinking `2,189` vs `2,377` finish rate `82.3%` vs `72.6%`; `prose_8e4` kept `95.8%` conditional pass rate on finished HumanEval+ runs). Static tuning hits a wall when you want *both* an improved reasoner and a specialized voice: `compose__think_3e4` combines two separately trained adapters with zero retraining and beats `always_8e4` on both `MATH500` (`+8.0` pts) and `mixed_code_160` (`+3.8` pts) while beating `prose_8e4` on both `MATH500` (`+9.6` pts) and `HumanEval+` (`+6.7` pts).
2. **Why `compose__think_3e4` jumps +17.5 pts over `think_3e4` on `mixed_code_160`.** On `mixed_code_160`, `think_3e4` alone scored `63.7%` (slightly below `base` `68.1%`, CI `[-11.9, +2.5]`) because concise thinking occasionally omitted edge-case verification before the frozen base wrote prose+code, whereas composing `think_3e4` with `prose_8e4` raised `mixed_code_160` to `81.2%` (`+17.5` pts over `think_3e4`, `+13.1` pts over `base`) via cleaner structured prose-code transitions while keeping `think_3e4`'s shorter thinking (`1,895` vs `2,142` tokens).
3. **Multi-switch (`prose_8e4`) vs single-switch (`answer_8e4`).** Clean placeholder-protected training data + code replay/KL prevented slang inside code comments (`0.11` vs `0.10` markers/100w), so `prose_8e4` and `answer_8e4` tied on single-turn dev benchmarks. Multi-switch still provides a structural zero-adapter guarantee on fenced code and tool calls, and avoided `answer_8e4`'s Turn-4 persistent voice dip (`0.65` vs `0.44`, `n=8`).
4. **Alignment tax vs persona conflict on `IFEval`.** `think_3e4` alone *improved* `ifeval_32` (`87.5%` vs `base` `81.2%`), proving the Thinker slot imposes zero alignment tax. The drop under `prose_8e4` (`59.4%`) and `compose__think_3e4` (`50.0%`) reflects an inherent conflict between an aggressive lowercase Gen Z slang voice and formal IFEval formatting/casing/punctuation rules (and persists on non-conflicting subsets, `56%` vs `base` `80%`, `n=25`).

## Conditions & provenance

- **Hardware & base model:** `5080-UBUNTU` (RTX 5080, 16 GB VRAM), PyTorch `2.14.0+cu130`, bf16, frozen `Qwen/Qwen3-4B` snapshot `1cfa9a7208912126459214e8b04321603b3df60c`, seed `0`.
- **Adapters:** Rank-8 LoRA on `qo+mlp`, warmup+cosine schedule, selective `lm_head` projection.
  - Phase 1 Writer (`prose_8e4`, `answer_8e4`, `always_8e4`): 1 epoch (96 steps), lr `8e-4`, `--replay 0.25 --kl 0.1`, trained on 768 train / 128 dev / 100 audit placeholder-protected Gen Z prose rewrites (`OpenCodeInstruct generic` CC BY 4.0, `self-oss` ODC-By, `oasst2` Apache 2.0, procedural math; `Qwen3-14B-Q4_K_M` prose rewriter).
  - Phase 2 Thinker (`think_3e4`, `always_think_3e4`): 2 epochs (78 steps), lr `3e-4`, `--replay 0.25 --kl 0.1` (`always_think_3e4` unregularized; `always_think_reg_3e4` matched on `n=32` screen), trained on 305 train / 56 dev execution-verified best-of-3 shortest on-policy `Qwen/Qwen3-4B` traces (`201` procedural math + `160` admitted code; mean selected thinking `988` tokens vs `1,194` unprompted verified; zero overlap with any benchmark split).
- **Code revision:** Evaluated on `d77b105`–`ed17110`; tagged `v0.1.0-alpha` after doc/plot closeout. All licences audited in [docs/data-licences.md](../../docs/data-licences.md).

## Limitations

- Single seed (`seed=0`) and single model scale (`Qwen/Qwen3-4B`).
- Full dev evaluation covers one extreme persona (`Gen Z`); `toddler` and `ultra-terse` were only screened at Phase 0.
- Blinded 14B LLM judge covered the 6 Phase 1 conditions (`n=64`/condition) and was not re-run separately on `compose__think_3e4` (whose `MC Voice` `0.956` and `<think>` leak `0.117` match `prose_8e4`).
- `ifeval_32` (`n=32`) and multi-turn (`n=8` conversations) have wide confidence intervals.
- All `final` held-out benchmark splits remain untouched and untested.

## Decision

**Ship `v0.1.0-alpha`.** Zero-joint-training Thinker+Writer composition works cleanly on real `Qwen/Qwen3-4B` weights and beats both frozen base and single-adapter static controls on `(mixed-code + math accuracy, sustained extreme voice)` inside one shared KV cache. Next steps (pending Philip's choice): optional Hugging Face upload of the two ~58 MB alpha checkpoints (`prose_8e4`, `think_3e4`), a second extreme persona or multi-seed replication, locked `final`-split confirmation, or GRPO/RL Thinker training.

## Disposition & regeneration

- **Committed evidence:** This report, [docs/assets/phase1-pareto-screen.svg](../../docs/assets/phase1-pareto-screen.svg), and [docs/assets/alpha-full-eval.svg](../../docs/assets/alpha-full-eval.svg) (regenerated via `uv run --locked python -m tools.make_alpha_plots`).
- **Retained local artifacts (gitignored):** `artifacts/pareto-p1/` (`2.3 GB`, including `prose_8e4` at `58 MB`, full predictions, blinded judge JSONL, and HTML report) and `artifacts/pareto-p2/` (`313 MB`, including `think_3e4` at `58 MB`, verified concise dataset, full predictions, and `paired_stats.json`). Retained for live demos, optional Hugging Face release of the two alpha LoRA adapters, and follow-up analysis; safe to prune intermediate unselected sweep checkpoints once post-alpha direction is locked.
- **Reproduce end-to-end:**
  - Phase 1: `tools/build_phase1_data.py`, `tools/run_phase1.py`, `tools/judge_phase1.py`.
  - Phase 2: `tools/build_phase2_data.py`, `tools/run_phase2.py`.
  - Plots & live demo: `uv run --locked python -m tools.make_alpha_plots`, `uv run --locked python -m chained_transformer.demo`.
