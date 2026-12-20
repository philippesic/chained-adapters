# Chained Adapters training data

The [Qwen3-4B alpha release](https://huggingface.co/philippesic/Qwen3-4B-Chained-Adapters) (`v0.1.0-alpha`) uses two datasets. Each static control trained on the same examples as its routed counterpart.

**External datasets supplied prompts only.** Frozen `Qwen/Qwen3-4B` (`1cfa9a72`, Apache-2.0) generated the reasoning and answers. `Qwen3-14B-Q4_K_M` (Apache-2.0) rewrote visible prose for the Writer.

| Dataset | Train | Dev | Audit | Total | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| `dataset_genz.jsonl` | 768 | 128 | 100 | 996 | `328f0d524d68a6d9…` |
| `dataset_think.jsonl` | 305 | 56 | — | 361 | `e3f6f21cbb2348e9…` |

## Phase 1 · Gen Z Writer

For `prose_8e4` and `always_8e4`, the builder replaced code blocks, inline code, math and identifiers with placeholders. The rewriter changed only the visible prose. The builder then restored the protected text verbatim. Every admitted example passed an execution or verification check.

| Source | Train | Total (train/dev/audit) | Licence | Use |
| --- | ---: | ---: | --- | --- |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | 220 | 284 | ODC-BY | code prompts (validated bank) |
| `OpenAssistant/oasst2` (English human root turns) | 174 | 225 | Apache-2.0 | open conversation prompts |
| In-repo procedural computable math | 153 | 192 | Apache-2.0 | exact-ground-truth math |
| `nvidia/OpenCodeInstruct` (`generic` domain only) | 151 | 206 | CC BY 4.0 | code prompts (validated bank) |
| In-repo procedural structured prompts | 70 | 89 | Apache-2.0 | mixed formatting / structured tasks |
| **Total** | **768** | **996** | | |

## Phase 2 · Thinker

For `think_3e4` and `always_think_3e4`, Qwen3-4B generated three solutions per problem across 240 procedural math and 240 code problems. Of 1,440 attempts, 800 passed verification. The builder kept the shortest verified trace for each of 361 solved problems.

A prompt asking for concise reasoning produced 323 of the selected traces. Selected traces averaged 988 thinking tokens, compared with 1,194 for verified attempts without that instruction.

| Source | Train | Total (train/dev) | Licence | Use |
| --- | ---: | ---: | --- | --- |
| In-repo procedural computable math (`seed=303`) | 173 | 201 | Apache-2.0 | exact-ground-truth math |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | 75 | 94 | ODC-BY | execution-verified Python tasks |
| `nvidia/OpenCodeInstruct` (`generic` domain only) | 57 | 66 | CC BY 4.0 | execution-verified Python tasks |
| **Total** | **305** | **361** | | |

## Attribution and split checks

See the [release notice](https://github.com/philippesic/chained-adapters/blob/main/release/NOTICE.md) for source links and the [licence ledger](https://github.com/philippesic/chained-adapters/blob/main/docs/data-licences.md) for admission criteria.

- Both phases excluded the `algorithmic` domain of `nvidia/OpenCodeInstruct` (TACO/APPS), `exercism`, `OpenThoughts3`, `GSM8K`, `Hendrycks MATH`, `Dolly` and `StackExchange`.
- Training prompts were disjoint from HumanEval+, MATH500, IFEval, `mixed_code_160` and `persona_96`. Code families stayed in separate splits. For `oasst2`, hash buckets below 15 went to `eval_persona` and buckets at or above 15 supplied train, dev and audit prompts.
- All `final` benchmark splits in `evals/data/benchmark-splits.json` remain untouched.

## Coverage limits

The Writer learned one synthetic voice. Its lowercase slang can conflict with formal casing and punctuation requirements. The Thinker trained only on math and Python.
