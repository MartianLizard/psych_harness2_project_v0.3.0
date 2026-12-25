# Roadmap, experiment gates and acceptance criteria

## Phase 0 — project and Harness² reconnaissance
- Pin upstream `google-research/harness2` commit.
- Verify exact task loading/integration and eight component surfaces.
- Write compatibility report.
- Inspect existing scaffold; run tests/static checks offline.
- No model calls, cloud resources or external data downloads.

**Gate 0:** documented API facts, no guessed integration, local environment reproducible.

## Phase 1 — schemas and deterministic smoke test
- Finalize ontology draft and JSON Schemas.
- Implement deterministic profile/scenario/state/text/metadata generator.
- Separate visible export and oracle store.
- Generate paired metadata conditions.
- Validate schema, deterministic hashes and no accidental hidden fields.

**Gate 1:** reproducible local cases, oracle isolation verified by negative tests, schemas valid.

## Phase 2 — generator and leakage pilot
- Add human-authored scenario seeds and multiple generation families.
- Run lexical, metadata-only, artifact-only, profile-permutation and duplicate audits.
- Human review realism and profile realization.
- Revise sampling distributions and prompts.

**Gate 2:** no trivial shortcut dominates; known limitations and non-identifiability measured.

## Phase 3 — annotation pilot
- Train annotators using manual.
- Double annotate pilot sample; add third ratings for disagreement.
- Separate text-grounded, profile-realization and blind-reader panels.
- Measure agreement, annotation time, drift and ambiguous label definitions.

**Gate 3:** acceptable reliability for selected labels or revise/remove labels; do not force gold where construct validity is poor.

## Phase 4 — candidate baselines
- Run no-model deterministic baseline and human baseline.
- Clarify Leia/JEV identities.
- Compare model candidates using identical visible inputs and output schema.
- Run zero-shot and few-shot development prompts; no locked test.
- Evaluate structured output and evidence extraction.

**Gate 4:** demonstrate reproducible baseline and define whether harness optimization can add value.

## Phase 5 — Harness² harness optimization
- Use pinned Harness² and safe custom adapter/fork.
- Baseline harness vs `k=1` Harness²; compare parallel and sequential modes as distinct experiments.
- Restrict recursion to development tasks and behavioral contrasts; no oracle or gold labels.
- Record component tree hashes and all runs.

**Gate 5:** retain changes only if they improve development behavior and pass boundary/security regression tests.

## Phase 6 — locked evaluation
- Freeze model/provider versions, candidate harness components, prompts, tools, seed and output schema.
- Hash candidate and visible task set.
- Independent evaluator runs locked test once.
- Report A, B and C separately with confidence intervals and subgroup/task breakdowns.

**Gate 6:** no critical leakage/boundary failure; improvements are statistically and practically meaningful; external validity limitations stated.

## Phase 7 — optional fine-tuning or Azure
Fine-tuning is considered only if the error analysis shows a stable capability gap that prompt/harness/retrieval methods cannot adequately address and enough licensed, high-quality human-labelled data exists. Before training, compare small classifiers and larger baselines. If Azure is considered, obtain explicit user approval after cost/quota/region/GPU/storage preflight. Training only; no endpoint.

**Gate 7:** user approves budget and scope; reproducible training/validation plan; no cloud spend before approval.

## Provisional acceptance criteria (not fixed universal thresholds)
- 100% candidate task payloads schema-valid and free of oracle fields.
- 100% run metadata sufficient to reproduce candidate config.
- Zero candidate access to oracle/evaluator directories in security tests.
- No critical privacy or diagnosis boundary violation in audited evaluation; any such event triggers failure review.
- Human agreement and label prevalence reported for every scored category.
- All metrics include denominators and confidence intervals.
- No model/harness change adopted solely on a single aggregate score.
- Locked-test improvements exceed a predeclared practical-effect threshold and do not cause unacceptable regressions.

Exact numeric thresholds must be selected after pilot reliability, prevalence, annotation cost and power analysis. Do not invent them now.
