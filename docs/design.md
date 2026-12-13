# Architecture

A frozen Qwen3 base model shares one attention KV cache across every turn and
every span. Lightweight LoRA adapters attach to selected linear projections and
activate token by token according to a deterministic state machine—never
rebuilding the cache.

## Token modes and handoffs

[ModeTracker](../chained_transformer/modes.py) is the single source of truth
shared by training and decoding. Feeding each decoded token piece updates its
state and returns the `Mode` used to predict the **next** token:

| Text just read | Next-token `Mode` |
|---|---|
| System turn, user turn, `<|im_end|>`, `<|im_start|>` | `prompt` |
| `<|im_start|>assistant\n` and reasoning before `</think>` | `think` |
| First assistant `</think>`, closing fence `\n`, or `</tool_call>` | `prose` |
| Opening fence through `\n`, or `<tool_call>` outside a fence | `technical` |

Three or more backticks or tildes on their own line open a fence; a matching run
at least as long on a line by itself closes it. Inline code and equations stay
in `prose`. Chat markers inside system or user turns stay in `prompt`. An
unclosed block resets cleanly at `<|im_end|>`.

## Routes and adapter slots

[ChainedModel](../chained_transformer/model.py) wraps target projections
(`mlp`, `qo+mlp`, or `all`, across all layers or only `--last-layers N`) with
`SwitchedLinear`. Each wrapped projection holds a `ModuleDict` of zero-initialized
LoRA adapters (`down` and `up`) keyed by slot name.

| `Route` | Active mapping (`Mode -> slot`) | Purpose |
|---|---|---|
| `base` | `{}` | Frozen base control (zero adapter calls) |
| `prose` | `prose -> adapter` | Multi-switch Writer (base on `think` and `technical`) |
| `answer` | `prose, technical -> adapter` | Single-switch post-`</think>` control |
| `think` | `think -> adapter` | Thinker-only specialist (frozen visible output) |
| `always` | all modes `-> adapter` | Plain fine-tune or Static control |
| `compose` | `think -> think`, `prose -> writer` | Independent Thinker + Writer in one KV cache |

Adapter weights are saved under slot-agnostic parameter names
(`layers.{i}.{proj}.{down,up}.weight`), so any trained checkpoint can be loaded
into `"adapter"`, `"think"`, or `"writer"`—even when composed adapters have
different ranks, target projections, or `--last-layers` depths. Every forward
pass verifies exact per-slot call counts against the active mask. Activation
checkpointing saves and restores the active routing mask during backward
recomputation.

## Data and supervised training

[Example](../chained_transformer/data.py) rows hold `id`, `split` (`train`,
`dev`, `audit`), `source`, `prompt`, `thinking`, `answer`, and optional `system`.
Validation rejects empty fields, injected chat markers, unclosed code or tool
blocks, duplicate IDs, and prompts crossing splits.

[Recipe](../chained_transformer/train.py) trains one adapter with SFT over the
selected `--supervise` span (`prose`, `answer`, or `think`):

- Primary loss is mean negative log likelihood over the supervised mode(s).
- Optional `--replay` and `--kl` preservation terms average separately over each
  non-target assistant mode (`think`, `prose`, `technical`), skipping `think`
  under `prose` and `answer` routes where the adapter never executes before
  `</think>`. Separate averaging keeps long thinking traces from diluting
  shorter code or prose preservation signals.
- Logit projection runs in 128-token checkpointed chunks to bound VRAM.

## Inference and evaluation

- [Session](../chained_transformer/generate.py) handles incremental cached
  decoding (including multi-turn continuity) and verifies cache identity and
  length after every step.
- `complete_batch` runs left-padded batched decoding with greedy or seeded
  top-k/top-p sampling and tracks per-slot `active` token counts and `calls`.
- [predict](../evals/predict.py) generates resumable benchmark JSONL files for
  base (`--base`, with optional `--system`), single adapter (`--adapter`, with
  optional `--route` override for the `static` control), or composed runs
  (`--thinker` + `--writer`).
- [run](../evals/run.py) grades frozen splits for MATH500, HumanEval+, IFEval,
  and IFBench (`final` only), treating unfinished or cap-hit rows as failures.
