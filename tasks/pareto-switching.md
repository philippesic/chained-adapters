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

2026-12-12 — Philip approved pivoting from the dual-audience blind-ballot Writer
study to this Pareto-switching and composable-specialists direction, recording the
plan, and refactoring the repo down to a bare usable state. GPU runs on the 5080
(Phase 0 prompt baseline, feasibility check, Phase 1 Pareto sweep, Phase 2
Thinker training) require a separate go once the 5080 is reachable.

## Done when

1. **Phase 0 (Prompt baseline):** Qwen3-4B with persona system prompts
   (`caveman`, `toddler`, `ultra-terse`) is measured on dev MATH500, HumanEval+
   and IFEval (plus a multi-turn stability check) to identify where prompting
   leaks into reasoning or collapses under difficulty.
2. **Phase 1 (Extreme-persona Writer Pareto frontier):** Sweeping update strength
   across `plain` (`always`), single-switch (`answer`), multi-switch (`prose`),
   and `static` (Writer weights on `always`) resolves whether mid-response
   switching dominates static adaptation on `(persona adherence, technical
   accuracy)`.
3. **Phase 2 (Unchained Thinker + composition):** An independently trained
   `think`-only specialist improves technical accuracy while leaving visible
   behavior intact, and composes cleanly (`compose`) with an unseen Writer
   adapter without joint training.

Record a go, revision or stop decision after each phase before scaling.

## State

- 2026-12-12 — Philip decided to reframe the project around Pareto-frontier
  specialist switching: stress-testing the Writer slot with extreme personas
  (caveman, toddler) alongside clean prose, and pairing it with a Thinker-only
  slot whose technical training leaves the visible Writer untouched.
- 2026-12-12 — Repo refactored to a bare usable state on CPU:
  - Retired the dual-audience `Pair`, DPO, `evals/compare.py`, `evals/rate.py`,
    and `evals/review.py` blind-ballot machinery.
  - Generalized `ModeTracker` to four explicit modes (`prompt`, `think`, `prose`,
    `technical`) and `ChainedModel` to named LoRA slots with optional
    `--last-layers` support and six routes (`base`, `prose`, `answer`, `think`,
    `always`, `compose`).
  - Updated `evals/predict.py` to support base + `--system` prompt baselines,
    single adapters with optional `--route` overrides (`static` control),
    composable `--thinker` + `--writer` runs, and optional sampling.
  - Offline CPU gate passes (`uv run --locked python -m tools.check`).
- 2026-12-11 — The 5080 was offline in T3, timed out over Tailscale and had no
  LAN route. Check machine availability before proposing GPU work.

## Next

When the 5080 is reachable and Philip authorizes GPU work:
1. Run `tools.feasibility` on Qwen3-4B at 4,096 tokens for `prose`, `think`, and
   `always`.
2. Run the Phase 0 zero-training prompt baseline (`evals.predict --base
   Qwen/Qwen3-4B --system ...`) on dev MATH500, HumanEval+ and IFEval to map
   where system-prompted personas lose accuracy or drop character.
3. Build a ~500–1,000 example rewritten-prose dataset from Qwen3-4B's own
   verified thinking and code for one extreme persona and run the Phase 1 Pareto
   sweep (`always` vs. `answer` vs. `prose`).
