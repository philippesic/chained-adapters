# Experiment protocol: Pareto-optimal specialist switching

Static fine-tuning, replay, and weight merging often suffice when two objectives
agree (such as accurate reasoning and polite assistant prose). Mid-response
switching earns its keep only where static weights hit a **Pareto wall**—when
pushing one skill (an extreme persona or aggressive technical optimization)
degrades the other.

Instead of comparing one checkpoint per method, every phase traces a **2D Pareto
curve** by sweeping update strength (learning rate, steps, or rank) and checking
whether routed switching dominates static controls at matched strength.

## Conditions and controls

Every comparison draws from the same frozen Qwen3 snapshot and reports actual
per-slot adapter activity alongside benchmark scores:

| Condition | Route | What changes | What we learn |
|---|---|---|---|
| Base | `base` | No adapter, no persona prompt | Starting accuracy and voice |
| Prompted Base | `base` + `--system` | Persona instruction in system prompt | Zero-training baseline; exposes leakage into `<think>` or multi-turn collapse |
| Plain | `always` | Adapter trained and active on every token (with replay/KL) | Best static fine-tuning baseline |
| Static | `always` (on Writer checkpoint) | Exact Writer weights active everywhere | Isolates switching value with weights held fixed |
| Single-Switch | `answer` | Adapter active on everything after `</think>` (incl. code) | [Staged Decoding](https://arxiv.org/abs/2602.24210) control; tests whether returning to base for code helps |
| Multi-Switch Writer | `prose` | Adapter active only on visible prose; base on `<think>`, code, tools | Candidate Writer architecture |
| Thinker-Only | `think` | Adapter active only inside `<think>...</think>` | Candidate anti-alignment-tax Thinker |
| Composed | `compose` | Independent `think` + `prose` adapters in one KV cache | Zero-joint-training modularity |

An optional `--last-layers N` sweep tests whether restricting hot-swapped
adapters to upper layers reduces KV-cache drift across prose-to-code and
multi-turn transitions without hurting style strength.

## Three phases

### Phase 0: Prompt baseline (zero training)

Before training any adapter, measure Qwen3-4B with 2–3 persona system prompts
(such as `caveman`, `toddler`, `ultra-terse`) on dev MATH500, HumanEval+ and
IFEval, plus a short multi-turn probe.

- Measure both **technical pass rate** and **persona adherence** (and whether
  persona leaks into `<think>` or code blocks, or drops off on harder problems
  and later turns).
- If prompting already hits the target persona with zero accuracy loss and
  multi-turn stability, raise the difficulty or strictness of the voice before
  training.

### Phase 1: Extreme-persona Writer Pareto frontier

1. **Clean data construction.** Generate verified Qwen3-4B answers with thinking
   enabled. Keep the original `<think>` trace and all fenced code / tool blocks
   verbatim. Rewrite only the visible prose into the target persona (starting
   with ~500–1,000 examples). Validate every row with `chained_transformer.data`
   and check [data licences](data-licences.md) and benchmark overlap.
2. **Strength sweep.** Train `plain` (`always`), `single-switch` (`answer`), and
   `multi-switch` (`prose`) across 3–4 learning rates from gentle to aggressive
   (plus `static` by evaluating the `prose` checkpoint under `--route always`).
3. **Evaluate the 2D frontier.**
   - **X-axis (persona strength):** automated style/lexical classifier or rubric
     on visible prose, verified by a small human spot check.
   - **Y-axis (technical integrity):** executable code pass rate (dev HumanEval+
     first; an untouched code benchmark for final claims), dev MATH500, and
     explanation faithfulness (prose preserves the final answer and does not
     contradict the code block).

**Go criterion for Phase 1:** At a persona strength where the voice is clearly
sustained, `prose` stays within 5 points of `base` on technical benchmarks while
`plain` and `static` drop meaningfully below it—and `prose` preserves code
blocks better than `answer` (single-switch). If `plain` matches `prose` along
the whole curve, prefer the simpler method or increase conflict strength.

### Phase 2: Unchained Thinker and zero-joint-training composition

1. **Freeze the Writer, train the Thinker.** Train a `think`-only specialist
   (`--route think`) on verifiable math/code reasoning data (SFT or later RLVR)
   alongside a matched `plain` (`always`) control across 3 update strengths.
2. **Evaluate the 2D frontier.**
   - **X-axis (technical gain):** dev MATH500 and executable code pass rate.
   - **Y-axis (behavior preservation):** IFEval strict/loose compliance on the
     final answer, non-thinking behavior (bit-identical to base by construction
     when `think` is off), and thinking-drift failures (cases where the frozen
     base Writer misreads or garbles the Thinker's reasoning).
3. **Composition test.** Load the best `think` checkpoint and an independently
   trained Phase 1 `prose` checkpoint together via `--thinker ... --writer ...`
   (`compose`) with zero joint training. Check whether technical gains and
   persona adherence both survive inside one shared KV cache.

**Keep splits independent.** [Frozen splits](../evals/data/benchmark-splits.json)
reserve unseen `final` IDs. HumanEval+ has been inspected in earlier work and is
development-only; select an untouched executable code test before any final
claim. Use matched sampling (Qwen3 thinking defaults: temperature 0.6, top-p
0.95, top-k 20) and repeated draws for final numbers.

## Prior work and positioning

Mid-response adapter activation is already established; our claim must rest on
the Pareto trade-off and composable multi-switch behavior:

- [Activated LoRA (aLoRA)](https://arxiv.org/abs/2512.17910) and
  [PEFT #2609](https://github.com/huggingface/peft/pull/2609) establish
  single-handoff KV-cache reuse after an invocation string.
- [Staged Decoding](https://arxiv.org/abs/2602.24210) swaps LoRA adapters once
  at `</think>` for reasoning-trace vs. final-answer control (our `answer`
  control).
- [MoLoRA](https://arxiv.org/abs/2603.15965) routes independently trained LoRAs
  per token via vocabulary or learned gating.
- [MoL2](https://www.mindlab.im/updates/serving-causal-encoder-decoder-models-with-mol2)
  restricts adapters to upper layers/FFNs to keep a shared global KV cache
  across frequent mid-generation switches (informing our `--last-layers` option).
- [Caramelo](https://ia-caramelo.com/paper) shows a plain style LoRA trained on
  clean rewritten base drafts can preserve reasoning—why Phase 1 sweeps update
  strength and tests extreme personas rather than assuming polite prose causes
  interference.
- [PRISM](https://arxiv.org/abs/2603.18507) and
  [AO-DA](https://doi.org/10.48550/arxiv.2610.09772) document that persona
  prompts and persona-heavy context degrade coding, math, and structured logic.
