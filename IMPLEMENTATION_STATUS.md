# Implementation status — v0.3.0 foundation + offline pipeline additions

This document is authoritative for what the checked-in code actually does. Design specifications may describe future goals; they do not imply those features exist.

## Implemented in v0.3.0

| Area | Implemented behaviour | Remaining limitation |
|---|---|---|
| Immutable generation | New run path required; refuses overwrite; writes to a same-filesystem temporary directory and atomically publishes on success | Crash-recovery cleanup and concurrent-run orchestration are basic |
| Run layout | `candidate/tasks/`, `private/generation.sqlite`, `oracle/oracle.sqlite`, manifest | SQLite access service and separate evaluator process not implemented |
| Candidate schema | Strict field whitelist; no condition/family/generator/seed fields | No complete adapter runtime yet |
| Opaque identifiers | Per-run HMAC key; task ID and per-task text aliases stored privately | Threat-model review and multi-tenant key management not implemented |
| Metadata conditions | Text-only, minimal, contextual, incomplete, noisy and misleading transformations | Statistical perturbation distributions and ecological validity require research review |
| Private audit | Oracle DB stores true metadata, visible metadata, conditions and transformations; leakage audit extended with non-opaque ID, generation metadata in visible fields, and template fingerprint checks | Full adversarial test candidate remains to be built |
| Config loading | All YAML configs are loaded; local-only safety and the A-primary/B-secondary/C-separate invariants fail closed; only deterministic smoke generation mode is accepted | Full config JSON Schema validation and component-specific config enforcement remain incomplete |
| Candidate container | Podman single-task starter enforces rootless mode, disables network, restricts mounts/capabilities and applies basic resource limits | Podman was unavailable in the build environment; real container/adversarial execution was not tested; no Harness² runner or model gateway |
| Prediction schema | Atomic claims, structured evidence spans, attribution, scope, modality and probability confidence | No complete prediction ingestion/evaluation pipeline |
| Scoring helpers | Strict macro-F1 length checking, signed Score B delta helper and basic lexical boundary tripwire | No production Score A/B/C evaluator; lexical tripwire is not semantic adjudication |
| Ontology | Separate profile-authoring and text-annotation vocabularies with a provisional crosswalk; generated profile dimension values and text-intent concern themes are validated against their ontologies before a run is published | Crosswalk is unreviewed and Score B ineligible by default |
| Schemas | Added scenario/state/text/intent/split/reader-impression/score-report schemas | Not every schema is yet wired into runtime validation |
| Tests | Foundation unit/integration tests covering generation, pairing, metadata, aliases, config, prediction spans and metric regressions; additional offline pipeline fixtures | Container adversarial/security tests, cross-platform CI and complete candidate execution pending |
| Offline pipeline primitives | Ontology/crosswalk validation, person-held-out manifest generation, candidate leakage audit, annotation-offset validation and prediction freeze | No human pilot, statistical split audit, independent trusted process or immutable freeze store |
| Generation stage contracts and backends | Versioned stage contracts, deterministic separated stage streams, curated seeded family and structurally distinct family; ontology validation before publish; declared dimension effects with probabilistic salience, self-appraisal, ambivalence, disclosure and response realization; curated and structural backends wired via `backend` parameter | Marginal quotas are implemented but not pre-registered; no counterfactual-family generation yet |
| Offline Score A fixture evaluator | Text-grounded-only annotation input, task binding, exact/relaxed span metrics, macro-F1, missing-prediction coverage, unsupported claims, boundary violations, PR-AUC and reliability diagram metrics | Semantic adjudication, calibration integration, confidence intervals, annotation disagreement and separate trusted evaluator process remain pending |
| Hybrid annotation primitives | Append-only provenance records, private deterministic oracle export, local-only model adapter contracts, deterministic verification, disagreement aggregation and review/audit queue generation | Persistent human pilot and complete adjudication workflow remain |
| Local model inference | Loopback-only llama.cpp/OpenAI-compatible HTTP backend, timeout/error classes, schema validation, reproducible config hashing, optional real-server test and `annotate machine-run` primary batch CLI; machine annotations link to persisted annotation-run provenance; optional loopback OpenAI-compatible embedding inference with SQLite cache | Real-server execution depends on an externally started loopback llama.cpp server; no model download/startup or research-valid model configuration is supplied |
| Decision pipeline | `annotate decision-run` proposes claims with exact quotes or review items for single-text tasks, using local Ollama or (locked by default) Gemini Decision 2. Full traces are stored | Simulated-server tests only. One best sentence per label; no multi-text tasks. Set `OLLAMA_NO_CLOUD=1` on the server as a second safeguard |
| Adaptive decisions | `decision-run --cascade` with `configs/decision_pipeline.yaml`: optional label search by local embeddings, primary model, blind second model for uncertain or inferred labels, verifier, correction from existing labels only, fixed rules. Scores are never averaged. Full append-only history in `decision_events`; human decisions are added through `decision adjudicate` | Simulated-server tests only. Routing and verification thresholds are placeholders. A label the first model clearly denies gets no second opinion. The history has no reviewer interface beyond the command line |
| Human-label comparison | `decision-evaluate` reports PR-AUC, precision, recall and F1 on GoEmotions and four other local datasets (`--dataset`); thresholds and per-label calibration are fitted on `dev` only. Also AUROC, Brier, calibration error, bootstrap F1 intervals, the effect of verification, and label-search Recall@K, MRR and nDCG | No real model evaluated. Not covered: rejection, failure, competence, safety and quotes. Fairness, uncertainty and loss of control match only roughly |
| Persistent annotation database | SQLite migrations 1–6, runs, tasks, annotations, evidence, verification, adjudication, provenance, primary/verifier batches, annotator-scoped assignment export, schema-validated submission/completion, adjudication export/submission CLI, people/provenance/cases/interactions/participants/roles/context/reports/relationship tables, identity vault CLI | Human pilot submission/adjudication remains partial; no annotation UI, study-grade assignment scheduler or person/cluster-aware reporting |
| Semantic verification/adjudication | Separate verifier output schema, local verifier batch run/status/export CLI, machine-primary-only selection, persisted verification results and corrected adjudication records | Real-server execution requires an externally configured verifier; distinct `model_id` is enforced, but model-family independence and research quality are not validated |
| Reliability primitives | Cohen/Fleiss kappa, percent/span/multilabel agreement, nominal/ordinal Krippendorff alpha, weighted Cohen kappa and item/cluster bootstrap intervals; CLI reliability-report expanded | External-reference validation, cluster-aware persisted inputs remain |
| Calibration/abstention | Brier/ECE, risk-coverage/false-acceptance, temperature/isotonic fitting, persisted split-linked datasets/parameters and held-out reports with sample-ID overlap checks | Independent resampling-unit selection and reliability diagram rendering remain |
| Full pipeline evaluation | Claim extraction, evidence/attribution/negation/temporal/source reports, strict/fixture-semantic/hybrid claim reports, and optional loopback OpenAI-compatible embedding retrieval with SQLite cache | Research-validated semantic equivalence/verifier, model/checkpoint validation and confidence intervals remain |
| Grouped split and duplicate primitives | Person-held-out, scenario/template/generator and text-connected custom manifests; no text appears in two partitions, and longitudinal cases spanning partitions are listed as excluded; paired-family checks, exact/near-duplicate fingerprints and negative split fixtures | External lineage coverage for non-smoke backends; no immutable freeze-store or oversized-component analysis |
| Versioning | Package and source version aligned at 0.3.0 via dynamic package metadata | Lockfile and CI release automation pending |

## Explicitly not implemented

- Research-valid human-simulation generator or multiple validated generator families.
- Matched counterfactual family generation; joint (non-marginal) stratification.
- Full metadata-noise distributions or preregistered experiment randomizer.
- Full ontology review and expert-approved profile-to-text crosswalk.
- Deduplication pipeline and counterfactual-family split grouping.
- Human annotation UI, study-grade assignment scheduler and training/calibration; JSON assignment/submission/adjudication and reliability primitives require validation on a real human pilot.
- Research-validated semantic annotation and separate-model verification; local llama.cpp batch execution is implemented but requires an externally configured server/model and independent quality validation.
- Research-validated semantic claim matching; production evidence-span scoring and complete Score A.
- The offline freeze primitive is not an independent evaluator or trusted separate process.
- Production Score B eligibility/aggregation and Score C diagnostics.
- Auxiliary dataset ingestion/normalization adapters and license verification.
- Baseline candidate orchestration, model adapters and cost/latency tracking.
- Pinned Harness² compatibility report and working Harness² task adapter.
- Fully adversarial security validation, write-only sink, evaluator isolation and secure result collection.

Do not present any item in the second table as completed merely because a design document or schema exists.
