# Pareto-optimal specialist switching

## Goal

Test whether hot-swapping independently trained LoRA or MLP specialists inside a
single Qwen3 forward pass and shared KV cache beats static adaptation along the
**(style/persona strength, technical accuracy)** and **(technical gain, behavior
preservation)** Pareto frontiers.

Two complementary slots share one frozen base model:
- **Writer slot** (`prose` mode): runs on visible prose after `</think>` and
  returns to the frozen base for fenced code and `<tool_call>`. Stress-test with
  extreme voices (such as caveman or toddler speak) alongside clean prose so
  interference is sharp and evaluation is mostly objective.
- **Thinker slot** (`think` mode): runs only inside `<think>...</think>`, leaving
  the visible Writer frozen to optimize math and code without alignment tax, then
  composing independently trained Thinker and Writer adapters with zero joint
  training (`compose` mode).

See the [experiment protocol](../docs/experiment.md) and
[architecture](../docs/design.md).

## Authorized

- 2026-12-12 — Philip approved pivoting from the dual-audience blind-ballot Writer
  study to this Pareto-switching and composable-specialists direction, recording
  the plan, and refactoring the repo down to a bare usable state.
- 2026-12-13 — Philip authorized full overnight RTX 5080 execution through
  Phase 0 and Phase 1 to reach an initial usable Pareto signal, with personas
  **toddler**, **ultra-terse**, and **Gen Z**, deferring tool-call training rows
  (reallocated to mixed coding) and incorporating `gpt-6.3-astra`'s plan review.
- 2026-12-18 — Philip authorized full alpha-release execution covering both
  **Phase 1 Writer** (full dev eval + blinded judge) and **Phase 2 Thinker +
  zero-joint-training `compose`**, plus an interactive streaming demo CLI,
  updated docs/plots, push to `origin/main`, and `v0.1.0-alpha` tag.

## Done when

1. **Phase 0 (Prompt baseline):** Qwen3-4B with persona system prompts
   (`toddler`, `ultra-terse`, `genz`) is measured on mixed prose+code, dev
   MATH500, persona-only prompts, and multi-turn conversations to identify where
   prompting leaks into reasoning or collapses under difficulty.
2. **Phase 1 (Extreme-persona Writer Pareto frontier):** Sweeping update strength
   across `plain` (`always`), single-switch (`answer`, matched `--supervise
   prose`), multi-switch (`prose`), and same-weight `prose`/`answer`/`always`
   evaluations resolves whether mid-response switching dominates static
   adaptation on `(persona adherence, technical accuracy)` on genuinely mixed
   prose+code and regression benchmarks.
3. **Phase 2 (Unchained Thinker + composition):** Deferred until Phase 1 verdict.

Record a go, revision or stop decision after each phase before scaling.

## State

- 2026-12-13 — `5080-UBUNTU` RTX 5080 (16 GB VRAM) verified active with PyTorch
  2.14.0+cu130 and cached `Qwen/Qwen3-4B` (`1cfa9a72`).
- 2026-12-13 — Reviewed plan with `gpt-6.3-astra`; implemented P0 engineering
  fixes (selective `lm_head` projection with gradient equivalence tests, compact
  top-k sampling, warmup+cosine schedule, max-token guard, repetition loop stop,
  single-fingerprint grading, tilde fence alignment) and built `evals/persona.py`,
  `evals/mixed_code.py`, and `evals/multiturn.py`.
- 2026-12-13 — GPU feasibility verified on `Qwen/Qwen3-4B` (`qo+mlp`, rank 8):
  4,096 tokens = 10.05 GB allocated; 6,144 tokens = 10.97 GB allocated.
- 2026-12-14 — Phase 0 screen (`toddler`, `ultra-terse`, `genz` vs `base`) and
  Phase 1 Gen Z data (`768` train / `128` dev / `100` audit), 13-checkpoint LoRA
  sweep, and 23-condition `n=32` screen completed in `artifacts/pareto-p1/`.
  `prose_8e4` holds `78.1%` mixed-code / `75.0%` MATH500 / `0.952` mc adherence /
  `0.543` persona adherence with bit-identical thinking; `prose_8e4__as_always`
  and `plain_8e4` collapse to `0.0%` mixed-code. `always_3e4` (with replay+KL)
  is strong on `n=32` mixed-code (`84.4%`) but loses MATH500 (`68.8%`, `65.6%`
  at `8e-4`) and persona adherence (`0.43`); `prose` and `answer` are tied at
  `n=32`.
- 2026-12-18 — **Preflight (Phase 1 full eval + Phase 2 Thinker & Compose):**
  - *Question & decision:* (1) On full dev suites (`160` mixed-code, `164`
    HumanEval+, `125` MATH500, `32` IFEval, `96` persona, `8×4` multi-turn) +
    blinded judge, does `prose_8e4` beat static `always`/`plain` and hold or
    improve on `answer`? (2) Does a concise execution-verified `think`-only LoRA
    (best-of-3 shortest verified on permissive procedural math + admitted code,
    zero benchmark overlap) cut Qwen3-4B's 28% MATH500 cap-hit rate, preserve
    IFEval vs `--route always`, and compose cleanly (`compose`) with `prose_8e4`
    at zero joint training?
  - *Preconditions & pilot:* On `math500_32`, `base` solved 23/23 finished
    problems (`100%`) and failed solely via 9 token-cap hits (`mean_thinking`
    3,725), giving direct headroom for concise thinking. Decode throughput pilot
    on RTX 5080: `bs=4` 233 tok/s (8.60 GB), `bs=8` 447 tok/s (9.18 GB),
    `bs=12` 571 tok/s (9.80 GB), `bs=16` 714 tok/s (10.38 GB); `--auto-batch`
    uses `6 / 8 / 10` for `6144 / 4096 / 3072` limits.
  - *Runtime witness & controls:* Every prediction JSONL logs per-slot `active`
    tokens, `calls`, `handoffs`, and `mode_tokens` (`base`/`prompted` = 0 active;
    `think` = `think` only; `prose` = `prose` only; `compose` = both `think` and
    `writer`).
  - *Early gate & kill criteria:* Run Phase 2 data + 5-checkpoint train + `n=32`
    screen (`~90 min`) first. Proceed to Phase 2 full eval + compose if best
    `think_*` reduces mean thinking `>= 25%` or raises `math500_32 >= 78%` while
    holding `mixed_code_32 >= 65.6%` and `ifeval_32` within 3 pts of `base`, and
    `compose` hits `mc_adh >= 0.85` with zero thinking leakage; otherwise revise
    before spending full-eval budget. Stall threshold 20m; fail on OOM/Traceback.

## Next

1. Generate Phase 2 verified concise Thinker dataset (`480` problems × `3` draws)
   via `jobwatch` and run Phase 2 train + `n=32` screen + `compose` early gate.
2. Build interactive streaming CLI demo (`chained_transformer/demo.py`) + tests
   while GPU runs.
3. Run full Phase 1 + Phase 2 dev evals, blinded judge, and Pareto plots.
4. Update `README.md`, `FINDINGS.md`, `tasks/pareto-switching.md`, run
   `tools.check` + `jobwatch done-check`, commit, push `main`, and tag
   `v0.1.0-alpha`.
