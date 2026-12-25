# PsychBench v0.3.0 implementation report

**Date:** 2026-12-25  
**Scope:** approved v0.3.0 foundation changes and coding-agent handoff  
**Research status:** scaffold only; no human annotation, model evaluation, clinical validation or research-valid synthetic simulator

## Implemented

1. Generation now requires a new run path, writes to a temporary directory, validates the completed output, and atomically publishes without replacing an existing path (Linux uses `renameat2(RENAME_NOREPLACE)`).
2. The output structure is `candidate/tasks/`, `private/generation.sqlite`, `oracle/oracle.sqlite` and `generation_manifest.json`.
3. Candidate tasks use a strict schema with only schema version, opaque task ID, task type, text IDs/text, permitted visible metadata, language and instruction.
4. Per-run random HMAC key creates opaque task aliases and task-scoped text aliases. Canonical IDs, cross-condition linkage, seed, profiles and HMAC key are private in the oracle store.
5. Paired metadata conditions now implement text-only, minimal coarse time gaps, contextual, incomplete, plausible noisy source-genre substitution and deliberately misleading domain substitution. Transformation history and true metadata remain private.
6. Generation uses independent deterministic random streams for profile, scenario, intention, state, language and source sampling.
7. Candidate and prediction schemas were revised. Prediction validation checks task binding, text-ID membership, half-open Unicode code-point offsets and exact quote equality.
8. Two separate ontology files and a provisional crosswalk were added. No Score B mapping is enabled by default.
9. YAML configuration is loaded at runtime. Safety settings, score-family hierarchy and the implemented smoke-generator mode fail closed when changed outside approved defaults.
10. A rootless Podman single-task runner is provided with network disabled, one read-only task mount, one fresh writable output mount, read-only root filesystem, dropped capabilities, no-new-privileges and basic resource limits.
11. Scoring helper defects were corrected: longitudinal boundary tripwires now run, empty claims do not receive a perfect support rate, Score B is a pure signed delta, and macro-F1 rejects mismatched lengths.
12. Added schemas for scenario, state, text, generation intent, split manifests, blind-reader impressions and score-report envelopes.
13. Added implementation status and detailed coding-agent brief for all remaining research-grade work.

## 2026-12-25 continuation update

Local Python tooling was missing at the start of this continuation; the environment now has Python 3.13 in `.venv`, installed from the project’s declared PyYAML, jsonschema and pytest dependencies via editable installation.

### Verified additions

- Added explicit versioned generation-stage contracts and two additional offline deterministic backend families.
- Added documented per-dimension synthetic authoring effects; all allow absence/non-realization.
- Added ontology/crosswalk validation, person-held-out manifest generation, candidate leakage audit, annotation-offset validation and prediction freeze primitives.
- Added offline CLI commands for ontology validation, split creation, leakage audit, prediction freeze and generation specification.

### Local annotation continuation

- Added `psychbench annotate machine-run` for primary local llama.cpp batches over `candidate/tasks/*.json`, with retry/error reporting and persisted machine annotations linked to annotation-run and model-batch provenance.
- Added machine-batch status inspection and an end-to-end offline CLI test using a fake adapter; no model server or model was started/downloaded.
- Verifier batches now select only persisted machine primary annotations (not newer human/adjudicated rows), reject a matching primary/verifier model ID, and persist per-task source model/annotation references.
- Assignment export now scopes pending candidate tasks to one annotator; schema-validated submissions persist and complete the assignment, with invalid payloads retained as rejection records.
- Added blind, candidate-only adjudication export and schema-validated adjudication submission; source annotations are presented without annotator identity, and the decision/review/task completion persist together.
- Documented the primary, verifier, human assignment and adjudication commands. Confidence remains explicitly uncalibrated until a held-out calibration run.
- Added `calibration-fit` and `calibration-status`, SQLite migration 4 for append-only calibration datasets/runs, hashed sample-ID storage, distinct split IDs and overlap checks, with separate uncalibrated and calibrated held-out reports.
- Fixed calibration CLI label/confidence pairing when some records have null confidence and pooled tied probability values in isotonic regression.
- Added optional loopback-only OpenAI-compatible embedding inference with an opt-in SQLite cache; model identity/revision are supplied by the user and no model downloads occur. Retrieval remains unvalidated and is not treated as semantic verification.
- Added SQLite migration 5: `people`, `provenance_records`, `cases`, `case_task_links`, `interactions`, `interaction_participants`, `participant_roles`, `interaction_context`, `interaction_reports`, `relationship_assertions`, plus `person_interaction_roles` view.
- Added `src/psychbench/case_graph.py`: trusted relational API for cases, interactions, participant roles, context facts, interaction reports, and relationship assertions; person-centric and interaction-centric views derived by query, not duplicated copies.
- Added `src/psychbench/identity_vault.py`: separate HMAC pseudonymization vault with operator-provisioned key file, mode 0600 key/0700 directory enforcement, key fingerprint verification, scope-bound alias resolution, and explicit cross-source linking with rationale hashing.
- Upgraded `semantic_matching.maximum_weight_matching` to a successive-shortest-augmenting-path algorithm (maximum-cardinality, then maximum-weight one-to-one matching); `strict_evaluation` now enforces one-to-one counts (no recall above 1 or negative unmatched counts).
- Added `tests/test_case_graph.py`, `tests/test_identity_vault.py`, `tests/test_calibration_workflow.py`, `tests/test_local_embeddings.py`.
- Wired curated and structural generation backends into `generator.py` with a `backend` parameter; smoke generator remains default with its warning.
- Complete grouped split strategies in `splits.py`: scenario/template/generator/counterfactual-family grouped manifests now resolve group keys from canonical text attributes instead of falling back to scenario IDs.
- Extended leakage audit in `pipeline.py` with non-opaque task/text ID checks, generation metadata leakage detection in visible fields, and template fingerprint detection.
- Expanded `reliability-report` CLI with Krippendorff alpha (nominal/ordinal), weighted Cohen kappa, span agreement, multilabel agreement, and bootstrap CIs.
- Expanded Score A evaluator in `evaluator.py` with PR-AUC and reliability diagram (ECE/bin) metrics.

### Verification performed

| Check | Result |
|---|---|
| `.venv/bin/python -m pytest -q` | **129 passed, 1 skipped** (optional real-server test skipped; no server configured) |
| `python scripts/verify_repo.py` | **Passed** — 20 JSON Schemas, 9 YAML files, local-only config checks and required files |
| `python -m compileall -q src tests scripts` | **Passed** |
| `bash -n scripts/run_candidate_isolated.sh scripts/run_local_demo.sh` | **Passed** |
| Editable package install, no build isolation/no dependencies | **Passed**; package version 0.3.0 |
| CLI help | **Passed** |
| End-to-end CLI generation | **Passed** — 2 people, 2 texts/person, 36 candidate tasks |
| Run integrity validation | **Passed** — candidate/schema, SQLite, private pairing, metadata and content-fingerprint checks |
| CLI smoke-test report | **Passed** — correctly reports `scored: false` |

## Not verified / not implemented

- Podman was not installed in the execution environment. The wrapper was syntax-checked, but no actual container was started and no adversarial filesystem/network attack test was run.
- The smoke generator is not research-valid. Several sampled profile dimensions still do not influence text in a controlled way; there are no validated multiple generator families, stratified quotas or matched counterfactual families.
- Metadata transformations are executable and auditable, but perturbation distributions and ecological plausibility have not been independently reviewed or preregistered.
- Grouped split and duplicate-detection primitives exist, but external lineage coverage, oversized-component handling and independent split audits remain incomplete.
- There is no annotation UI, human pilot or robust assignment scheduler; JSON annotation, persisted assignment/adjudication records and reliability metrics exist but have not been validated on a human study.
- There is no research-grade production Score A/B/C evaluator. Offline fixture scoring/evaluation helpers exist, but semantic adjudication, held-out calibration integration, confidence intervals and trusted-process separation remain incomplete.
- Dataset adapters/rights verification are not implemented.
- No Harness² upstream commit is pinned and no working adapter exists.
- No model/API calls, cloud provisioning, dataset downloads, fine-tuning or public endpoint were used.

## Reproduction

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/verify_repo.py
psychbench generate --seed 41 --people 2 --texts-per-person 2 --out runs/my-new-run
psychbench validate runs/my-new-run
psychbench smoke-test runs/my-new-run --out reports/my-new-run-smoke.json
```

Use a new run path each time. Never mount the run root, `private/` or `oracle/` into a candidate container. Process one task file per fresh isolated session.

## Next implementation source

`CODING_AGENT_IMPLEMENTATION_BRIEF.md` is the authoritative detailed assignment for the remaining work. `IMPLEMENTATION_STATUS.md` is the concise inventory of what v0.3.0 really implements.
