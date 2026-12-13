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

## Next

1. Complete decode timing preflight and oracle checks for mixed-code benchmark.
2. Run Phase 0 cheap screen (`toddler`, `ultra-terse`, `genz` vs. `base`) on
   32 mixed-code + 32 math + 32 persona + 8x4 multi-turn; pick sharpest persona.
3. Build verified on-policy Phase 1 Writer dataset (128-row sanity check ->
   768 train / 128 dev / 100 audit) with placeholder-protected prose rewrites,
   post-rewrite verification, and 100-row audit.
4. Run Phase 1 Pareto sweep (`prose`, `answer`, `always`, same-weight ablations)
   and report 2D Pareto frontier + go/revise/stop verdict.
