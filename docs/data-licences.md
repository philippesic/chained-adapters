# Data licence ledger

As of 2026-12-20, the following permissive sources are admitted for the Phase 1
Writer and Phase 2 Thinker Pareto-switching studies (all previously audited in the
[December 3 audit](../results/data-licences.md)):

| Material | Licence | Decision & constraints |
|---|---|---|
| `nvidia/OpenCodeInstruct` (`generic` domain only, via `validated-stage1.jsonl` / `validated-evalsplits.jsonl`) | CC BY 4.0 | Admitted with attribution. Exclude `algorithmic` (TACO/APPS). Keep train and held-out families strictly disjoint. |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` (via code bank) | ODC-By | Admitted with attribution. Keep train and held-out families strictly disjoint. |
| `OpenAssistant/oasst2` (English human root prompts only) | Apache 2.0 | Admitted with notice. Filter deleted, URLs, and pasted third-party material. Partition prompt hash buckets strictly across `eval_persona` (`<15`), `train`/`dev`/`audit` (`>=15`). |
| Procedural computable math/STEM prompts (generated in-repo) | Original / project | Admitted. Computable exact ground truth; zero overlap with MATH-500, GSM8K, or AoPS. |
| On-policy `Qwen/Qwen3-4B` thinking+answer traces & `Qwen3-14B` prose rewrites | Apache 2.0 | Admitted. Frozen `Qwen/Qwen3-4B` snapshot `1cfa9a7208912126459214e8b04321603b3df60c`; `Qwen3-14B-Q4_K_M` rewriter kept separate from evaluation. |
| `exercism` prompts, `OpenThoughts3`, `GSM8K`, `Hendrycks MATH`, `Dolly`, `StackExchange` | Excluded / pending | Excluded from Phase 1 and Phase 2 training. |
| Earlier private edits (`artifacts/writing/`) | Private | Keep private and unreferenced. |
| Benchmarks, including [split reservations](../evals/data/benchmark-splits.json) | Evaluation only | Never train. Preserve all `final` splits untouched and run overlap checks before training. |

For every admitted source, record intended use, provenance, revision, file
hashes, permissions, attribution, and exclusions, and reference it in each row's
`source` field. Release training requires permissive terms, known provenance,
and no known third-party claim.

The [December 3 audit](../results/data-licences.md) records the earlier code and
writing experiments, including exclusions and unresolved decisions.
