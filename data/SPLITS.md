# Split policy

Split at the highest relevant dependency level, not random individual rows.

- All texts from the same synthetic person stay in one partition.
- All metadata-condition variants of the same underlying case family stay in one partition.
- All fragments from one source question/conversation and near-duplicate cluster stay together.
- Longitudinal bundles cannot be split across partitions.
- Hold out scenario families, templates and generator families for robustness tests.
- Keep a fresh-seed locked test inaccessible to candidates, recursive improvers and prompt authors.
- Do not use locked test for few-shot examples, prompt optimization, retrieval indexing, model selection or iterative feedback.
- Record split algorithm, grouping keys, seed, data version and hashes. The locked split manifest is evaluator-only.

Suggested partitions: development-train, development-validation, locked-test, and external-source-test. Exact proportions depend on sample size and label prevalence; choose after power and coverage analysis. Keep paired metadata conditions together so comparisons are paired.
