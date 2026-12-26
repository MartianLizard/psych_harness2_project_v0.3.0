# Changelog

## Unreleased
Results and generated texts change; do not compare them with earlier runs.
- Added the missing `sampling.py` module; a clean checkout previously failed on import.
- Score A (`score-a-offline-1.1`): PR-AUC is now average precision, and span recall counts unique reference spans, so neither can exceed 1.
- Grouped splits (`1.1`): no text appears in two partitions. Cases spanning partitions are listed in `excluded_case_families`; the validator now detects shared texts and missing groups.
- Structural backend no longer writes profile labels into visible text, and curated text follows the expressed theme. Neither fixture is human-reviewed. Runs record the backend that produced them.
- Leakage audit detects authoring labels in text and forbidden fields at any depth.
- Local model requests ignore proxy settings and redirects.
- A diagnosis disclaimer no longer hides a diagnosis in the same claim.
- Hybrid matching excludes explicitly opposite polarity; negation accuracy reads `polarity`.
- The deterministic annotation verifier and `annotate validate` now check evidence quotes.
- Krippendorff alpha handles missing ratings; `reliability-report` accepts unanimous ratings and reports ordinal alpha only when `categories` gives the order.
- Added a local Ollama connector for typed decision questions (`ollama_decisions.py`). It refuses cloud models before sending text; tested against a simulated server only.
- Added `annotate decision-run`: a decision model screens 13 labels, picks the best sentence and says how it is stated; code copies the exact quote and applies fixed rules. Label wording and thresholds are unreviewed drafts.
- Added an adapter for Google's Gemini Decision 2, locked by default and limited to texts of a validated synthetic run.
- Added `decision-evaluate`, which compares a local model with GoEmotions human labels for four of the 13 labels. No model has been evaluated yet.
- Added an adaptive local pipeline (`decision-run --cascade`): optional label search with local embeddings, a blind second model, a verifier, fixed rules and an append-only history (database migration 6).
- Added the `decision` commands: check models, benchmark label search, compare reports, list disagreements and open reviews, and add human decisions.
- `decision-evaluate` also reports AUROC, calibration quality and F1 intervals, and fits calibration on `dev`. Label questions (version 2) now have definitions, examples and related labels.
- `decision-evaluate --dataset` also reads EmpatheticDialogues, MFRC, a loneliness dataset, Appraisal-enISEAR, crowd-enVENT and Story Commonsense. Seven concern databases with hashed senders and receivers (`psychbench concerns`): 750 invented messages for rejection, failure and competence, and hand-picked public texts for fairness, uncertainty, loss of control and safety. Ten of the 13 labels now have human references, some only roughly matching.
- Local requests reuse one opener, which saves about 50 ms each.
- Added `python -m psychbench` and a GitHub Actions test workflow.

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
