# File map and implementation status

| Path | Purpose | Status |
|---|---|---|
| `AGENT_HANDOFF.md` | Research framing, constraints and rationale | Authoritative project context; design remains broader than code |
| `CODING_AGENT_IMPLEMENTATION_BRIEF.md` | Ordered coding-agent work with acceptance criteria | Current implementation assignment |
| `IMPLEMENTATION_STATUS.md` | Implemented versus incomplete features | Current code-status authority |
| `NEXT_AGENT_TASK.md` | Quick agent entry point | Updated for v0.3.0 |
| `DECISIONS.md` | User-approved and working decisions | Includes v0.3.0 implementation choices |
| `docs/` | Benchmark, generation, scoring, provenance, annotation, governance and Harness² specifications | Design specifications, not proof of implementation |
| `schemas/case.schema.json` | Strict candidate task contract | Implemented and used by candidate export validation |
| `schemas/prediction.schema.json` | Structured candidate prediction | Schema implemented; complete evaluator pending |
| `schemas/annotation.schema.json`, `schemas/human_annotation_submission.schema.json` | Text-grounded annotation record and human submission contract | Submission schema is used by assignment CLI; full pilot protocol remains unvalidated |
| `schemas/calibration_records.schema.json` | Held-out confidence calibration input contract | Used by `calibration-fit`; sample overlap is also checked against stable sample IDs |
| `schemas/realization.schema.json` | Profile-to-text realization track | Draft schema; independent panel workflow pending |
| `schemas/reader_impression.schema.json` | Blind-reader impressions | Draft schema; panel workflow pending |
| `schemas/profile.schema.json` | Oracle-only profile | Draft schema |
| `schemas/scenario.schema.json`, `state.schema.json`, `text.schema.json`, `generation_intent.schema.json` | Canonical generation records | Draft schemas; some generation records stored in SQLite |
| `schemas/metadata_condition.schema.json` | Oracle-only metadata transform audit | Draft schema; runtime audit stored in SQLite |
| `schemas/split_manifest.schema.json` | Grouped split contract | Draft schema; split generator pending |
| `schemas/score_report.schema.json` | Score report envelope | Draft schema; evaluator pending |
| `schemas/experiment.schema.json` | Experiment provenance | Draft schema; full experiment runner pending |
| `src/psychbench/config.py` | YAML loading and local-only fail-closed checks | Implemented for generator startup |
| `src/psychbench/generator.py` | Atomic deterministic smoke generation, private SQLite stores, candidate publisher | Implemented smoke fixture only; not a research-valid generator |
| `src/psychbench/validation.py` | Candidate schema and run-integrity validation | Implemented for v0.3 run format |
| `src/psychbench/scoring.py` | Metric helpers and lexical safety tripwire | Helpers only; not a semantic/production evaluator |
| `src/psychbench/cli.py` | Generation, validation, scoring, local model, human assignment/submission, adjudication and calibration/matching commands | Offline workflow primitives implemented; research-grade evaluation and human-pilot operations remain incomplete |
| `src/psychbench/local_embeddings.py` | Loopback OpenAI-compatible embedding inference with optional SQLite cache | Configurable local adapter; a model/checkpoint and threshold still require independent validation |
| `data/decision_questions.yaml` | Questions and thresholds for 13 labels | Draft; not expert-reviewed, thresholds not fitted |
| `data/goemotions_mapping.yaml` | Checksums and label mapping for GoEmotions | Approximate; covers 4 of 13 labels |
| `data/reference_mappings.yaml` | Checksums and label mappings for six more datasets | Approximate; adds calm, belonging, fairness, uncertainty, loss of control and safety |
| `src/psychbench/decision_models.py` | Provider-neutral questions, strict answer checks and batching | Implemented |
| `src/psychbench/ollama_decisions.py` | Loopback Ollama `/v1/systemone` adapter; refuses remote models | Tested with a simulated server only |
| `src/psychbench/gemini_decisions.py` | Gemini Decision 2 adapter for validated synthetic runs | Locked by default; tested with a simulated server only |
| `src/psychbench/decision_pipeline.py` | Sentence splitting, screening, quote location, status check and rules | Implemented; label quality unknown |
| `configs/decision_pipeline.yaml` | Local models, roles, label search and routing | Unfitted placeholders; model names are examples |
| `src/psychbench/decision_config.py` | Strict loading of that file | Implemented |
| `src/psychbench/ollama_client.py` | Shared Ollama requests and local-model check | Tested with a simulated server only |
| `src/psychbench/ollama_embeddings.py` | Local embeddings with cache and space check | Tested with a simulated server only |
| `src/psychbench/label_retrieval.py` | Candidate labels by similarity, and its benchmark | Implemented; off by default |
| `src/psychbench/decision_cascade.py` | Second opinion, verifier, correction and final rules | Implemented; benefit unknown |
| `src/psychbench/decision_history.py` | Append-only history and human decisions | Implemented |
| `src/psychbench/decision_calibration.py` | Per-model, per-label calibration | Implemented; nothing fitted on a real model |
| `src/psychbench/decision_runs.py` | Batch execution and persistence for `annotate decision-run` | Implemented |
| `src/psychbench/reference_datasets.py` | `decision-evaluate` against seven local datasets | Implemented; no real model evaluated |
| `src/psychbench/concern_sets.py`, `data/concern_selection.yaml`, `data/synthetic/concerns/` | One local database per concern label, people stored as hashes | AI-made labels, not checked by a human |
| `src/psychbench/calibration_workflow.py` | Held-out temperature/isotonic fitting, evaluation and provenance | Persisted datasets and runs use the annotation SQLite schema; resampling-unit selection remains the researcher's responsibility |
| `scripts/run_candidate_isolated.sh` | Per-task rootless Podman isolation starter | Implemented starter; adversarial testing and orchestration pending |
| `scripts/verify_repo.py` | Repository/schema/config checks | Must be extended as implementation grows |
| `data/profile_ontology.yaml` | Synthetic authoring controls | Provisional |
| `data/ontology.yaml` | Text-grounded annotation vocabulary | Draft |
| `data/ontology_crosswalk.yaml` | Explicit mappings between profile and text ontology | Provisional; all Score B mappings disabled |
| `harness2_components/` | Project-authored component drafts | Must map to a pinned upstream revision |
| `adapters/harness2/` | Candidate contract and security/integration notes | Contract and isolation starter; no working Harness² adapter |
| `configs/` | Generation/evaluation/safety YAML | Loaded; only core safety and generation conditions are enforced |
| `tests/` | Regression and offline integration tests | Current pass/skip counts are recorded in `reports/IMPLEMENTATION_REPORT.md`; broader security/research validation remains pending |

## Important gaps not falsely represented as complete

- Research-valid human-simulation generator and multiple vetted generator families.
- True stratified quotas and full counterfactual design.
- Scientifically validated metadata perturbation distributions.
- Human annotation UI, study-grade training/calibration, and validation on a real human pilot; JSON assignment/submission/adjudication and reliability primitives are present.
- Full external-data grouped-split lineage, oversized-component analysis and independent leakage audit.
- Research-validated semantic claim matching and a complete Score A/B/C evaluator.
- Auxiliary dataset adapters and source-rights verification.
- Candidate result collection, evaluator isolation and adversarial security certification.
- Pinned Harness² integration and model baseline experiments.

The detailed implementation plan and acceptance criteria are in `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.
