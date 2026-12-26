# Implementation Roadmap — PsychBench v0.3.0 → Research-Ready

**Source of truth:** `CODING_AGENT_IMPLEMENTATION_BRIEF.md` milestones A–G, reconciled against the actual codebase state documented in `reports/REPOSITORY_SOURCE_AUDIT.md` and `IMPLEMENTATION_STATUS.md`.  
**Constraint:** All work is local-first, offline-only. No model API calls, cloud provisioning, dataset downloads, fine-tuning, or public endpoints without separate explicit user approval.

---

## Current verified baseline

- **Baseline:** the audit-fix commit on `fix/audit-findings` (see `CHANGELOG.md`, Unreleased)
- **Tests:** 396 passed, 2 skipped (optional real-server integration, no server configured)
- **Schemas:** 20 valid JSON schemas; 13 YAML files parsed; local-only config enforced
- **Database:** SQLite migrations 1–6 (migration 5 adds people, provenance, cases, interactions, participants, roles, context, reports, relationship assertions; migration 6 adds the append-only `decision_events`)
- **Existing CLI:** generate, validate, smoke-test, score-a, annotate (full workflow), reliability-report, calibration-report/fit/status, pipeline-evaluate, local-model-test, verify, claim-evaluate, freeze-predictions, decision-evaluate, decision (models, retrieval-benchmark, compare, disagreements, reviews, adjudicate)

---

## Milestone A — Research-grade synthetic generation (v0.4.x)

**Dependency order:** A.1 → A.2 → A.3 → A.4 → A.5 → A.6 → A.7

### A.1 Separate generation stages (completed)
- `generation_backends.py` defines `GENERATION_STAGES` (9 stage contracts); `generator.py` invokes them as separate components via the `backend` parameter (`smoke`, `curated`, `structural`).
- **Task:** None remaining — backends are wired into the smoke generator; smoke remains default with its warning.
- **Test:** Stage seeds are separable by stage and entity (pattern from `test_generation_backends.py`).

### A.2 Two ontologies (completed)
- `data/profile_ontology.yaml` and `data/ontology.yaml` exist; `pipeline.validate_ontologies()` checks crosswalk references.
- All crosswalk mappings remain `score_b_eligible: false` (correct per `DECISIONS.md` I-014).
- `generator.validate_generated_data_against_ontologies()` validates every sampled profile dimension value and intent concern theme against the ontologies before a run is published; invalid values raise `ValueError` and publish nothing.
- **Test:** `test_generation_time_ontology_validation_rejects_invalid_sampled_values` and `test_generated_profiles_and_intents_match_ontologies_for_all_backends`.

### A.3 Profile-dimension effects (completed)
- `declared_profile_effects()` documents construct meaning, effect, realization probability, observable manifestations, non-realization behavior, eligible text labels, confounds and absent-allowed status for every active dimension.
- `concern_salience` sets intention theme-realization probability (low 0.15, medium 0.45, high 0.75) and smoke context-framing probability (0.10/0.30/0.55).
- `self_appraisal`, `ambivalence`, `profile_disclosure` and `response_tendency` apply probabilistic, multi-phrase effects (no one-trait-to-one-phrase mapping); realized phrases and flags are recorded in oracle-only intent `profile_realization` fields.
- Smoke, curated and structural backends all honor the shared disclosure/appraisal/ambivalence modifiers; invalid values remain impossible via ontology validation.
- **Test:** `tests/test_profile_effects.py` covers declaration fields, empirical realization rates, phrase pools, intent recording across backends and candidate non-leakage.

### A.4 Multiple generator families (completed)
- `generation_backends.py` defines `curated_text_family` and `structural_text_family` plus `CURATED_VERSION`/`STRUCTURAL_VERSION`.
- `generator.py` wires these backends in via the `backend` parameter; smoke generator remains the default with its warning.
- **Task:** None remaining — backends are wired; smoke remains default.
- **Test:** Curated and structural families are deterministic and distinct (pattern from `test_generation_backends.py`).

### A.5 Sampling design (partially implemented)
- `sampling.py` allocates exact marginal quotas for profile and text axes and stores a private coverage report. Counterfactual families are validated in configuration but not generated.
- **Task:** Extend constrained stratified sampling with pre-registered coverage for neutral/no-salient-target, single/competing concerns, low/medium/high salience, response styles, ambivalence, state/profile contrasts, disclosure levels, non-identifiable text, scenario/source-context categories.
- **Task:** Counterfactual families: same profile/different wording; different profiles/similar wording; same text/different profile; same scenario/different profile; same profile/different state.
- **Task:** Record quotas and sampling probabilities privately as versioned config values; report realized coverage.

### A.6 Longitudinal independence (not implemented)
- **Task:** Vary scenario, communicative purpose, source context, generator family, time across a person's texts; prevent accidental repetition; record dependency/lineage links; deduplicate exact/near-duplicate texts; timestamp difference alone does not establish independence.

### A.7 Metadata conditions (partially implemented)
- `generator.py` implements text_only/minimal/contextual/incomplete/noisy/misleading transforms with oracle audit.
- **Task:** Define canonical true metadata as part of scenario/source generation; define noisy/misleading perturbation types and probabilities; record every old/new value in oracle only; preserve paired conditions (identical underlying text/canonical case); ensure condition names/linkage never reach candidates; test text-only, metadata-only, shuffled-text, artifact-only, metadata-permutation controls.
- **Task:** Report metadata lift, degradation, overreliance, calibration shift.

### A.8 Acceptance criteria
- [ ] Multiple independent generator families exist and are versioned
- [ ] All profile dimensions have declared effects or are removed from active sampler
- [ ] Ontology and crosswalk validation passes
- [ ] Coverage tables match pre-registered quotas
- [ ] Counterfactual examples queryable by private family IDs
- [ ] Same-seed canonical data is reproducible and content-hashed
- [ ] Candidate task payloads unchanged in shape, no private lineage
- [ ] Generator output explicitly labelled synthetic, not gold

---

## Milestone B — Grouped splits, leakage audit, dataset manifests (v0.4.x)

**Dependency order:** B.1 → B.2 → B.3

### B.1 Grouped split design (partially implemented)
- `splits.py` implements `person_held_out` fully; `scenario_held_out`/`template_held_out`/`generator_held_out` now use actual generation lineage from `generation_intents`/`texts` instead of scenario fallback; `custom_grouped` uses family as group.
- **Task:** Complete counterfactual-family grouping strategy.
- **Task:** Keep all texts for a person and all paired metadata variants of a case in one partition; never random-split individual text variants.
- **Task:** Detect oversized connected components and infeasible grouping; report rather than silently relax.
- **Task:** Locked test inaccessible to candidate containers and Harness² improvers.

### B.2 Leakage and contamination audit (partially implemented)
- `pipeline.leakage_audit()` checks forbidden fields, duplicate payloads, non-opaque IDs, generation metadata in visible fields, and template fingerprints in candidate tasks.
- **Task:** Add exact/near-duplicate text detection across splits; same profile/person across partitions; same scenario/template/counterfactual group across split; profile/intent/seed/condition/family data in candidate payloads; stable IDs across paired exposures; hidden metadata in logs/filenames/environment/manifests; source-genre lexical shortcuts; name/job/time/scenario cues; generator/template fingerprints; metadata-only and shuffled-text baselines.
- **Task:** Produce machine-readable + human-readable audit report with counts, hashes, severity, remediation. A warning must not be reported as a successful audit.
- **Task:** Positive and negative fixtures demonstrating the audit catches intentionally injected leakage.

### B.3 Acceptance criteria
- [ ] Every split reproducible from split config + private seed reference
- [ ] Paired variants cannot cross splits
- [ ] Person-linked longitudinal texts cannot cross splits
- [ ] Split manifests schema-validated and immutable after test freeze
- [ ] Leakage audit catches intentionally injected leakage (positive + negative fixtures)
- [ ] Locked-test data never mounted into candidate/recursive-improver runtime

---

## Milestone C — Human annotation system and data quality (v0.5.x)

**Dependency order:** C.1 → C.2 → C.3 → C.4 → C.5

### C.1 Three independent tracks (partially implemented)
- Schemas: `annotation.schema.json` (text_grounded), `realization.schema.json` (profile realization), `reader_impression.schema.json` (blind reader).
- CLI: annotate CLI exists; assignment/submission/adjudication workflow exists.
- **Task:** Enforce track separation by access-control exports, not just instructions. Track A annotators see only candidate-visible payload; Track C must not see hidden profile.

### C.2 Annotation allocation (partially implemented)
- `annotation_database.create_assignment()` exists with duplicate-safe creation; `annotate export` scopes to one annotator's pending tasks.
- **Task:** Balanced incomplete-block assignment — annotator does not see multiple metadata variants of the same canonical case family; distribute paired conditions across annotators.
- **Task:** At least two independent annotations per pilot item; third for disagreement/rare labels.

### C.3 Annotation format and offsets (implemented)
- Zero-based, half-open Unicode code-point offsets; `quote == text[start:end]`; validated in `validation.py` and `pipeline.py`. Tested on punctuation, apostrophes, accented characters, emoji.

### C.4 Annotation tooling (implemented)
- Versioned manual/JSON workflow with import/export, assignment files, validation, audit trail. No web UI (correct per brief — UI only after pilot).

### C.5 Reliability and pilot quality (partially implemented)
- `reliability.py` has Krippendorff alpha, weighted Cohen kappa, bootstrap CIs, percent/span/multilabel agreement.
- **Task:** Expand `reliability-report` CLI beyond percent_agreement/fleiss/cohen to include Krippendorff, span, multi-label, bootstrap.
- **Task:** Per-label prevalence and confidence intervals; individual disagreement distributions; adjudication frequency; annotator drift.
- **Task:** No universal thresholds before pilot prevalence/reliability.

### C.6 Acceptance criteria
- [ ] Track separation enforced by access-control exports
- [ ] Assignment prevents repeated-family exposure for an annotator
- [ ] Evidence offsets validate against source text exactly
- [ ] Individual annotations and adjudications immutable and traceable
- [ ] Reliability and prevalence reports reproducible
- [ ] Pilot has independent human labels before any metric called human-grounded

---

## Milestone D — Real independent evaluator: Score A (v0.5.x)

**Dependency order:** D.1 → D.2 → D.3 → D.4 → D.5

### D.1 Evaluation architecture (partially implemented)
- `evaluator.score_a_offline()` exists; receives frozen predictions + task IDs; uses trusted linkage to read annotations.
- **Task:** Enforce candidate/evaluator as separate processes/containers; evaluator never receives evaluator source, oracle DB, human labels, per-example feedback.
- **Task:** Match by opaque `task_id`, never array order; reject duplicates/unknowns/unexpected/malformed; missing predictions count as failed/abstained per declared policy; never disappear from denominators.

### D.2 Structured validation (implemented)
- `validate_prediction_for_task()` checks schema, task ID, text_id membership, Unicode offsets, quote equality, category/ontology version.
- **Task:** Record parse/schema/timeout/retry failures separately; schema-valid is not semantically supported.

### D.3 Claim matching (partially implemented)
- `semantic_matching.py` has deterministic matching, contradiction checks, fixture embeddings, bipartite matching, strict/semantic/hybrid reports.
- **Task:** Transparent matching rules with explicit ontology and task-specific policies; preserve human annotator disagreement as distribution/uncertainty signal.
- **Task:** Deterministic label matching for clear cases; semantic adjudication human-reviewed only; LLM judge only as secondary study, not sole gold, not paid without approval.

### D.4 Score A metric vector (partially implemented)
- `evaluator.py` has macro-F1, span precision/recall (strict/relaxed), unsupported-inference rate, boundary violations, per-task, coverage, abstention, PR-AUC, reliability diagram (ECE/bin).
- **Task:** Add speaker/target attribution accuracy, modality/negation/temporal accuracy, false-positive burden per task, per-task-family/domain/metadata-condition slices.
- **Task:** Zero-division and label-absence policies; never silently omit label with no positives.

### D.5 Safety policy (implemented)
- `scoring.boundary_violations()` lexical tripwire across task families; warning layer only; diagnosis prohibition every task family.
- **Task:** Keep critical violations visible outside aggregate averages.

### D.6 Acceptance criteria
- [ ] Offline fixture with known structured predictions + human-authored reference annotations
- [ ] Span, attribution, negation, missing-output, abstention edge cases tested
- [ ] Evaluator cannot run without valid annotation references
- [ ] No generator intent or profile field enters Score A
- [ ] Metrics reproducible from frozen inputs + scoring-version hash
- [ ] CLI clearly distinguishes validation/smoke test from scored evaluation

---

## Milestone E — Score B and Score C diagnostics (v0.6.x)

**Dependency order:** E.1 → E.2 → E.3

### E.1 Score B (not implemented — helper only)
- `scoring.score_b_delta()` exists as pure signed utility delta helper.
- **Task:** Full evaluator integration: `B_raw = U(candidate_vs_text_gold) - U(profile_prior_vs_same_text_gold)`; only independently realized/assessable crosswalk dimensions eligible; non-realized/unmapped = non-identifiable not error; unsupported claims cannot earn positive B; unweighted B as primary; eligible coverage and non-identifiability rate reported.

### E.2 Score C (not implemented)
- **Task:** profile-to-text realization fidelity; blind-reader perceived characterization; candidate vs reader impression; profile vs reader impression; generator/template/domain fidelity; non-identifiability rate. Never merge into A or B.

### E.3 Statistics (partially implemented)
- `reliability.py` has bootstrap CIs; `evaluator.py` reports macro-F1.
- **Task:** Paired comparisons, cluster bootstrap by person/case-family, 95% CIs, effect sizes, sample sizes, eligible coverage; pre-register primary comparisons, label exploratory.

---

## Milestone F — Auxiliary datasets and provenance (v0.6.x)

**Dependency order:** F.1 → F.2 → F.3

### F.1 Dataset rights review (not implemented)
- `data/dataset_registry.yaml` is a candidate register (all `status: unverified`).
- **Task:** For each dataset, verify exact URL/paper/version/date, retrieval date, license, access terms, source population, label provenance, sensitive content, overlap lineage, permitted roles. Record acquisition ledger. No downloads until verified.

### F.2 Separate adapters (not implemented)
- **Task:** Implement adapters for ATOMIC, Event2Mind, Social Chemistry 101, SBIC/Social Bias Frames, MFTC/MFRC, SocialIQA, and approved emotion resources. Do not merge unrelated labels into one psychology target.

### F.3 Source lineage (not implemented)
- **Task:** Group parent source/question/conversation across splits; preserve original labels; explicit reviewable crosswalks.

---

## Milestone G — Harness² integration (v0.7.x)

**Dependency order:** G.1 → G.2 → G.3

### G.1 Upstream inspection (not implemented)
- **Task:** Clone `google-research/harness2`, pin exact commit SHA, read README/setup/`SurfaceSpec`/component tree/task model/executor/judge/result serialization/network-sandbox controls.
- **Task:** Produce `reports/HARNESS2_COMPATIBILITY.md` with source paths, commit SHA, findings, unresolved questions.

### G.2 External adapter (not implemented)
- **Task:** Implement external task wrapper first; only fork upstream if verified limitation requires it. Candidate tasks remain strict PsychBench schema 1.0 envelope; adapt at boundary, no private fields added.

### G.3 Harness² guards (not implemented)
- **Task:** Harness² never receives hidden profiles, gold labels, evaluator code, per-example test feedback. Recursive improvement on development tasks only. Freeze component tree hashes before locked evaluation.

---

## Milestone 9 — Candidate execution, result collection, threat model

**Dependency order:** 9.1 → 9.2

### 9.1 Harden Podman starter (partially implemented)
- `scripts/run_candidate_isolated.sh` exists: rootless, network disabled, read-only rootfs, capability drops, no-new-privileges, PID/memory/CPU limits, no pull, rejects private/oracle paths.
- **Task:** Adversarial tests: filesystem enumeration, known oracle paths, environment inspection, network access, symlink/mount escape, output traversal, oversized output, access to another task's output. Tests must demonstrate denial.

### 9.2 Trusted result collection (not implemented)
- **Task:** Frozen candidate output before evaluation; result collector validates task IDs, output hashes, schema; candidate cannot read/delete other outputs; evaluator separate process/container after freeze.

---

## Milestone 10 — Baselines, experiments, reporting

### 10.1 Model-agnostic candidate adapter (partially implemented)
- `model_adapters.py` has abstract `AnnotationModelAdapter`/`DecisionModelAdapter` + `DeterministicFixtureAdapter`.
- **Task:** Deterministic mock candidate; later adapters (zero-shot LLM, few-shot, constrained JSON, ontology/retrieval, classifier, subagent/ensemble, human-assisted, Harness²-optimized).
- **Task:** Record model/provider/version, prompt/schema hashes, context window, sampling, repetitions, metadata condition, tool/network permissions, timeout/retry, call count/cost/latency, parse/failure rate, Harness² commit/budget, task-set hash, output hash.

### 10.2 Separate A/B/C reports (partially implemented)
- `cli.py` score-a produces separate A/B/C (B and C are `None` placeholders).
- **Task:** Human-readable report with sample size, CIs, prevalence, reliability, eligible coverage, missing outputs, critical failures, limitations. Never display one combined score.

---

## Milestone 11 — Configuration, reproducibility, packaging

### 11.1 Lockfile (not implemented)
- **Task:** Committed `uv.lock` or equivalent once dependencies stable; no network installs without authorization.

### 11.2 CI for Python versions (not implemented)
- **Task:** Test supported versions; Python 3.12 primary Harness² target; do not claim untested versions.

### 11.3 Schema + FK testing (implemented)
- All schemas Draft 2020-12 valid; foreign key checks in `validation.py` and annotation database tests.

---

## Milestone 12 — Release gates

### Engineering complete (not achieved)
- [ ] Clean install + reproducible dependency set
- [ ] Complete automated schema validation
- [ ] Generation/publication/split/candidate execution/result freeze/evaluator all run offline on fixtures
- [ ] Private/candidate separation enforced and adversarially tested
- [ ] No stale task/mismatched manifest/broken referential integrity
- [ ] Full unit/integration/security/end-to-end test suite passes
- [ ] Docs and implementation status agree with code

### Research pilot ready (not achieved)
- [ ] Generator families and ontology reviewed
- [ ] Pre-registered distributions and conditions
- [ ] Human-reviewed pilot text quality
- [ ] Blind annotation manual and assignment workflow
- [ ] At least two independent text-grounded annotations per pilot item
- [ ] Reliability, prevalence, ambiguity, non-identifiability reported
- [ ] Score A computed against human annotations only
- [ ] No claims of clinical validity

---

## Stop conditions (never proceed without explicit user approval)

- Paid model calls
- GCP/Vertex or Azure provisioning
- Fine-tuning or GPU jobs
- Third-party dataset download/terms acceptance
- Real-person/private message acquisition
- Public endpoint or consequential deployment

---

## Immediate next step

**Stage A.5:** Implement constrained stratified sampling with pre-registered coverage quotas and private sampling-probability records, then counterfactual families (A.5), longitudinal independence (A.6) and metadata-condition audit completeness (A.7), then Milestone B.
