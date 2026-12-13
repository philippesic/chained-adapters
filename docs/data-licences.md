# Data licence ledger

As of 2026-12-12, the only inputs admitted for code rehearsal are the
[four synthetic examples](../examples/demo.jsonl). No real persona, prose, or
Thinker training set has been admitted for the new study.

| Material | Decision |
|---|---|
| Rewritten persona / prose examples | Pending creation and review. Record prompt source, base model snapshot, rewriter model, and split provenance before training. |
| Math / code Thinker training data | Pending selection and licence review. Check training overlap against all benchmark splits before admitting. |
| Earlier private edits (`artifacts/writing/`) | Keep private and unreferenced until provenance and rights are explicitly re-verified. |
| Benchmarks, including retired sets | Evaluation only. Preserve [split reservations](../evals/data/benchmark-splits.json) and check for training overlap. |

For every admitted source, record intended use, provenance, revision, file
hashes, permissions, attribution, and exclusions, and reference it in each row's
`source` field. Release training requires permissive terms, known provenance,
and no known third-party claim.

The [December 3 audit](../results/data-licences.md) records the earlier code and
writing experiments, including exclusions and unresolved decisions.
