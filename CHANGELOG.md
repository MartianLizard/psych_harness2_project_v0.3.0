# Changelog

## 0.3.0 — 2026-12-25
- Generation now writes a new immutable run using temporary staging and atomic publication; existing output paths are never overwritten.
- Replaced candidate-visible case records with a strict candidate task envelope and field whitelist.
- Added per-run opaque HMAC task IDs and task-scoped text IDs; condition and cross-case linkage remains oracle-only.
- Replaced JSON oracle sidecars with separate private generation and oracle SQLite stores.
- Implemented paired metadata transforms for text-only, minimal, contextual, incomplete, noisy and misleading conditions, with private transformation audit.
- Added fail-closed loading of local-only generation/evaluation/safety YAML configuration.
- Added a one-task rootless Podman isolation starter with no network, read-only task mount and restricted writable output mount.
- Expanded prediction, annotation, metadata-condition and auxiliary record schemas; added profile ontology and provisional profile/text crosswalk.
- Corrected longitudinal boundary tripwire behaviour, empty-claim support scoring, Score B helper semantics and macro-F1 length validation.
- Added run-integrity checks, reproducible content fingerprinting, package version consistency and regression tests (25 tests).
- Added `IMPLEMENTATION_STATUS.md` and `CODING_AGENT_IMPLEMENTATION_BRIEF.md` so unfinished research/evaluation tasks are explicit.
- No model calls, cloud provisioning, dataset downloads or fine-tuning performed.

## 0.2.0 — 2026-12-25
- Expanded the project into a detailed agent handoff and decision register.
- Added explicit Harness² upstream integration boundary and compatibility report.
- Added full benchmark, synthetic database, scoring, annotation, dataset provenance, governance and roadmap specifications.
- Added schemas for profile, annotation, profile realization, metadata condition and experiment records.
- Expanded deterministic smoke generator to create fictional people, multiple texts, separate single-text and longitudinal cases, paired metadata conditions and separate oracle files.
- Added Score B signed-delta helper and tests.
- Added dataset registry entries for ATOMIC, Event2Mind, Social Chemistry, SBIC, MFTC/MFRC, SocialIQA and related resources.
- No dataset downloads, model calls, cloud provisioning or fine-tuning performed.

## 0.1.0
- Initial research scaffold.
