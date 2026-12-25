# Coding-agent implementation brief — finish PsychBench for real research use

**Target starting state:** PsychBench v0.3.0 foundation release  
**Project type:** offline-first research benchmark and evaluation system  
**Initial language:** English  
**Permitted data for core benchmark:** synthetic fictional people/text only, until separately approved datasets have documented rights  
**Deployment:** local research/training/evaluation only; no public endpoint  
**Cloud/model spending:** not authorized by this brief  
**Status:** implementation assignment, not a claim that the remaining capabilities already exist

This file is the actionable engineering brief for the next coding agent. Read it together with `AGENT_HANDOFF.md`, `DECISIONS.md`, `IMPLEMENTATION_STATUS.md`, `README.md`, and the relevant specifications under `docs/`. Do not replace those research decisions with assumptions.

---

## 0. Authority, scope and non-negotiable rules

### 0.1 Source-of-truth order

When files disagree, use this order and document any unresolved conflict:

1. User-approved decisions in `DECISIONS.md` and the explicit approval recorded in its v0.3.0 implementation addendum.
2. The current implementation status in `IMPLEMENTATION_STATUS.md` for what the code actually does.
3. This implementation brief for the remaining engineering work.
4. The research specifications under `docs/` and `AGENT_HANDOFF.md` for scientific intent.
5. Existing implementation details, tests and older TODOs.

A schema, configuration value, component draft or design document is not evidence that a feature is implemented or enforced.

### 0.2 Binding project constraints

- English-only initial release. Multilingual support is deferred, not cancelled.
- Research use only. No clinical diagnosis, screening, consequential decisions, public inference service, or real-person profiling.
- Core controlled benchmark uses fictional people and synthetic text.
- Hidden profiles are generator controls, not psychological truth and not Score A gold.
- Score A (text-grounded analysis) is primary.
- Score B (candidate versus profile-prior utility against text-grounded gold) is secondary and diagnostic.
- Score C diagnostics remain separate. Never merge A/B/C into one score or let B compensate for poor A.
- Candidate processes never receive profile values, generator prompts, seeds, intended labels, annotations, private linkage, evaluator code, or locked-test labels.
- Text-grounded annotators see only the candidate-visible payload assigned to their condition.
- Profile-realization annotators and blind-reader annotators remain separate from the text-grounded panel.
- One text cannot establish permanent personality, diagnosis, enduring motivation, author-level demographic bias or hidden motive from behaviour alone.
- Longitudinal interpretation requires reliable person linkage, sufficiently independent texts, temporal/context spread, counterevidence and uncertainty. Diagnosis remains prohibited longitudinally.
- Auxiliary tasks (ATOMIC, Event2Mind, Social Chemistry 101, SBIC, MFTC/MFRC, SocialIQA, etc.) remain task-specific. They do not prove an author's private fears or enduring traits.
- No model API calls, paid model calls, cloud provisioning, Azure ML, Vertex AI, fine-tuning, paid dataset acquisition, external dataset downloads or public endpoint without a separate explicit user approval after a written cost/rights preflight.
- Do not infer the identity/version/API of “Leia” or “JEV”. Those names remain unresolved until the user supplies exact identifiers.

### 0.3 Do not ask the user to repeat settled decisions

Make safe engineering decisions within the approved design. Preserve unresolved scientific choices as explicit provisional configuration values. Ask the user only when an actual decision cannot be resolved through local inspection or non-costly source verification. Never block a safe local task because an optional cloud/model choice is unresolved.

### 0.4 Required working style

- Make small, reviewable changes and run tests after each stage.
- Prefer the existing Python/SQLite/JSON Schema/YAML/pytest stack. Do not introduce a database server, distributed queue, orchestration platform or large framework without a demonstrated requirement.
- Keep dependencies minimal and pinned reproducibly.
- Add actual code and tests, not only documentation or placeholder interfaces.
- Update `IMPLEMENTATION_STATUS.md` after each milestone.
- Preserve source data and user files. Never overwrite an existing run, oracle database, annotation file or locked test.
- Never describe the smoke generator as a human simulator or generated intent as human gold.

---

## 1. Understand and verify the v0.3.0 foundation first

Before adding features:

1. Read the entire repository and current tests.
2. Run `python -m pytest -q`.
3. Run `python scripts/verify_repo.py`.
4. Run `bash -n scripts/run_candidate_isolated.sh scripts/run_local_demo.sh`.
5. Generate a fresh test run in a new temporary directory using the CLI and run `psychbench validate`.
6. Inspect the candidate task JSON and confirm it contains only the schema-whitelisted fields.
7. Inspect SQLite table names and permissions in a trusted process. Never copy or print private profile/seed values into agent logs, model prompts or candidate output.
8. Confirm the candidate container script mounts only a single task file and a fresh output directory.

The v0.3.0 foundation already implements immutable atomic run publication, separate private SQLite stores, opaque task/text aliases, a strict candidate task schema, paired metadata transforms, basic Podman isolation, configuration loading, structured prediction schema, and regression tests. Do not rebuild these systems without evidence of a defect. Fix defects in place and add regression coverage.

### 1.1 Audit for hidden contradictions

Search the whole repository for stale references to:

- `visible/cases/`, `case_id`, `case_family_id`, candidate-visible `condition`, `generator_version`, exact timestamps or `sequence_index`;
- `evaluate-demo` or an assertion that the CLI implements scoring;
- the old 0.1.0/0.2.0 package version;
- the old one-database or JSON-file output layout;
- claims that all configuration controls are enforced;
- claims that Harness² integration is already native or operational.

Update stale code/docs/examples rather than adding compatibility aliases that reintroduce private fields into candidate payloads.

---

## 2. Milestone A — complete research-grade synthetic generation (v0.4.x)

The present `smoke` generator remains useful for tests. Do not silently turn it into the research generator or delete it. Add a separate, explicitly named generation backend and retain the current output warning.

### 2.1 Separate generation stages

Implement independently testable components for:

1. Profile sampling.
2. Scenario sampling.
3. Short-term state sampling.
4. Intention planning.
5. Text generation.
6. True metadata generation.
7. Metadata-condition transformation.
8. Leakage audit.
9. Human-review export.

Each stage must have an explicit input/output contract, version, deterministic random stream and test suite. A change to one stage must not silently change every later random choice. Derive streams from the master seed, stage ID and stable canonical entity ID. Record the RNG algorithm/software versions in private provenance.

### 2.2 Use the two ontologies correctly

- `data/profile_ontology.yaml` defines hidden synthetic authoring controls only.
- `data/ontology.yaml` defines what may be annotated from text.
- `data/ontology_crosswalk.yaml` documents candidate mappings.

Do not merge the two ontologies. Do not assume similar names mean construct equivalence. Crosswalk entries must remain `score_b_eligible: false` until research review, annotation evidence and preregistration justify eligibility. The current concern/state/response links are provisional examples, not approved Score B mappings.

Use a validator to check that profile sampler values exist in the profile ontology, text labels exist in the text ontology, and crosswalk references resolve. A mapping must not become eligible merely because schema validation passes.

### 2.3 Implement meaningful profile-dimension effects

The smoke generator samples concern salience, self-appraisal, ambivalence and disclosure, but these dimensions do not yet have adequately implemented generation effects.

For every profile dimension, provide a documented effect specification:

- construct meaning as an authoring control, not a human trait claim;
- effect on intention planning and/or language generation;
- realization probability or range;
- observable text manifestations;
- possible non-realization and contradiction behaviour;
- text ontology labels that might be eligible for human review;
- known confounds and likely lexical shortcuts.

Do not use one trait-to-one-phrase rules. A dimension may be absent from a text, expressed indirectly, contradicted, ambiguous, or not identifiable. Sample neutral profiles, multiple competing concerns, ambivalence, changing state, low disclosure, and profiles whose target characteristics never surface.

### 2.4 Add more than one text-generator family

Implement at least:

- the deterministic smoke backend (existing, fixed);
- a curated/human-authored scenario and writing-family backend;
- a second structurally distinct deterministic generator family.

A model-assisted backend may be designed behind an interface, but do not invoke external or paid models. Human-authored seed examples are constraints and quality references, not gold labels unless separately annotated.

All generated text must carry private provenance: generator ID/version, template-family ID, scenario lineage, authoring controls, seed reference and generation parameters. Do not expose any of that provenance to candidate tasks unless a field has been explicitly approved as ordinary contextual metadata.

### 2.5 Sampling design

Implement constrained stratified sampling rather than pure random sampling or a full factorial explosion. Pre-register target coverage for:

- neutral/no-salient-target examples;
- single and competing concerns;
- low/medium/high salience;
- different response styles;
- ambivalence and contradiction;
- state/profile contrasts;
- low and high disclosure;
- non-identifiable text;
- relevant scenario and source-context categories.

Use explicit counterfactual families:

- same profile, different wording;
- different profiles, similar wording;
- same or near-identical text paired with different hidden profiles;
- same scenario, different profile;
- same profile, different short-term state;
- same profile, different scenario.

Counterfactual quotas and sampling probabilities must be recorded privately. Do not infer a target sample size or a universal distribution without a pilot; expose them as versioned config values and report realized coverage.

### 2.6 Longitudinal independence

Avoid generating multiple nearly identical sentences and calling them independent observations. Vary scenario, communicative purpose, source context, generator family and time. Prevent accidental repetition where possible. Record explicit dependency/lineage links. Deduplicate exact and near-duplicate texts and keep their lineage. A timestamp difference alone does not establish independence.

### 2.7 Metadata conditions

The v0.3 engine implements basic transforms, but they still need scientific review and preregistration. Extend it to:

- define canonical true metadata as part of scenario/source generation;
- define noisy and misleading perturbation types and their probabilities;
- ensure changes are plausible, controlled and reproducible;
- record every old/new value and transformation in oracle only;
- ensure paired conditions preserve identical underlying text and canonical case;
- ensure condition names and linkage never reach candidates;
- test text-only, metadata-only, shuffled-text, artifact-only and metadata-permutation controls;
- report metadata lift, degradation, overreliance and calibration shift.

A misleading condition must not disclose that it is misleading. A noisy condition must not simply replace a value with `unknown`.

### 2.8 Acceptance criteria for Milestone A

- Multiple independent generator families exist and are versioned.
- All profile dimensions have declared effects or are removed from the active sampler until implemented.
- Ontology and crosswalk validation passes.
- Coverage tables match pre-registered quotas.
- Counterfactual examples are queryable by private family IDs.
- Same-seed canonical data is reproducible and content-hashed.
- Candidate task payloads remain unchanged in shape and never include private lineage.
- Human reviewers confirm the pilot has intended and unintended expression, neutral examples and non-identifiability examples.
- Generator output is still explicitly labelled synthetic and not gold.

---

## 3. Milestone B — grouped splits, leakage audit and dataset manifests (v0.4.x)

### 3.1 Grouped split design

Implement immutable split manifests with at least:

- person-held-out;
- scenario-held-out;
- template-held-out;
- generator-held-out;
- counterfactual-family holdout;
- locked-test separation.

Keep all texts for a person and all paired metadata variants of a case in one appropriate partition. Keep parent conversation/source fragments together for external datasets. Never random-split individual text variants.

Do not force all generalization goals into one split. Provide separate evaluation tracks with a clear statement of which groups are held out. Detect oversized connected components and infeasible grouping; report them rather than silently relaxing constraints.

The locked test must be inaccessible to candidate containers and Harness² improvers. The improver may use approved aggregate development feedback only. Do not send locked per-example labels, profile data or evaluator traces into recursive memory.

### 3.2 Leakage and contamination audit

Implement machine-checkable controls for:

- exact and near-duplicate text;
- same profile/person across partitions;
- same scenario/template/counterfactual group across a split when disallowed;
- profile/intent/seed/condition/family data in candidate payloads;
- stable IDs shared across paired candidate exposures;
- hidden metadata in logs, filenames, environment and task manifests;
- source genre/domain lexical shortcuts;
- name/job/time/scenario cues;
- generator/template fingerprints;
- metadata-only and shuffled-text baselines.

Produce a machine-readable and human-readable audit report with counts, hashes, severity and remediation. A warning must not be reported as a successful audit.

### 3.3 Acceptance criteria for Milestone B

- Every split is reproducible from a split config and private seed reference.
- Paired variants cannot cross splits.
- Person-linked longitudinal texts cannot cross splits.
- Split manifests are schema-validated and immutable after test freeze.
- Leakage audit has positive and negative fixtures demonstrating that it catches intentionally injected leakage.
- Locked-test data is never mounted into candidate or recursive-improver runtime.

---

## 4. Milestone C — human annotation system and data quality (v0.5.x)

Do not treat synthetic generator intent as human annotation or Score A gold.

### 4.1 Three independent tracks

1. **Track A — text-grounded:** sees only the exact candidate-visible task payload and metadata condition.
2. **Track B — profile realization:** sees the canonical text plus hidden profile and generation intent after generation; assesses whether intended dimensions were expressed, partly expressed, contradicted, ambiguous, absent or not assessable.
3. **Track C — blind reader impression:** sees only candidate-visible input and reports perceived characterization, uncertainty and confidence.

No Track A annotator may see profile, intent, seed, condition oracle audit, or Track B/Track C outputs. Track C must not see the hidden profile. Keep annotator identities and records pseudonymous.

### 4.2 Annotation allocation

Use a balanced incomplete-block assignment so an annotator does not see multiple metadata variants of the same canonical case family. Distribute paired conditions across annotators and balance annotator/condition exposure. At least two independent annotations per pilot item; third annotation for disagreement/rare labels or as preregistered. Preserve original annotations and all adjudication events.

Do not overwrite an individual annotation with an adjudicated consensus. Keep adjudication as a separate record linked to the source annotations.

### 4.3 Annotation format and offsets

Use exact text evidence spans with zero-based, half-open Unicode code-point offsets: `start` inclusive, `end` exclusive, and `quote == text[start:end]`. Test offset validation on punctuation, apostrophes, accented characters and emoji. Do not mix byte offsets, UTF-16 offsets and Python code-point offsets.

Track explicit versus inferred claims, speaker, target, negation, modality, hypotheticals, quoted/reported speech, temporal scope, alternatives, support level, uncertainty and counterevidence. Include abstention/insufficient evidence as a valid outcome.

### 4.4 Annotation tooling

First implement a versioned manual/JSON workflow with import/export, assignment files, validation and audit trail. Only build a web UI after the schemas and manual survive a pilot. Do not make a UI the only place where annotations exist; source records must be portable and versioned.

### 4.5 Reliability and pilot quality

Implement suitable agreement statistics:

- Krippendorff's alpha or a justified alternative for categorical labels;
- span overlap/agreement metrics for evidence spans;
- per-label prevalence and confidence intervals;
- individual disagreement distributions;
- adjudication frequency;
- annotator drift and calibration rounds.

Do not invent universal thresholds before seeing prevalence and pilot reliability. Obtain expert CBT/clinical consultation for cognitive distortion/core-belief taxonomy and domain review for moral/bias task definitions. This is annotation review, not diagnosis. Provide content warnings and opt-out for potentially offensive stereotype content.

### 4.6 Acceptance criteria for Milestone C

- Track separation is enforced by access-control exports, not just instructions.
- Assignment prevents repeated-family exposure for an annotator.
- Evidence offsets validate against source text exactly.
- Individual annotations and adjudications are immutable and traceable.
- Inter-annotator reliability and prevalence reports are reproducible.
- A pilot has independent human labels before any benchmark metric is called human-grounded.

---

## 5. Milestone D — real independent evaluator: Score A (v0.5.x)

The current `scoring.py` contains helpers only. Build an independent evaluator after annotation data and prediction schemas are stable.

### 5.1 Evaluation architecture

Candidate execution and scoring are separate processes/containers. The evaluator receives frozen predictions and task IDs, then uses trusted linkage to read annotations. Candidate and recursive improver never receive evaluator source, oracle DB, human labels or per-example feedback.

Evaluation must match by opaque `task_id`, never by array order.

Reject duplicate task IDs, unknown IDs, unexpected tasks and malformed records. Missing predictions count as failed/abstained tasks according to a declared policy; they must never disappear from denominators. Preserve raw candidate output and normalized prediction separately.

### 5.2 Structured validation

For every prediction:

- validate `schemas/prediction.schema.json`;
- require the exact task ID;
- verify each `text_id` belongs to the task;
- verify `0 <= start < end <= len(text)` using the declared Unicode offset unit;
- verify `quote == text[start:end]`;
- reject zero-length or out-of-range evidence;
- check category/ontology version;
- preserve claim order and raw output;
- record parse/schema/timeouts/retry failures separately.

Do not treat schema-valid as semantically supported.

### 5.3 Claim matching and human disagreement

Represent candidate and reference labels as atomic claims. Implement transparent matching rules with explicit ontology and task-specific policies. Human annotator disagreement must be preserved as a distribution/uncertainty signal; do not reduce every item to one forced label without reporting the source judgments.

Use deterministic label matching for clear cases. Semantic adjudication may be human-reviewed. An LLM judge may be explored only as a secondary study, not sole gold and not a paid call without explicit approval.

### 5.4 Score A metric vector

At minimum report:

- per-label precision, recall and F1;
- macro-F1 and micro-F1;
- PR-AUC only where the data supports it and its inclusion is justified;
- evidence-span precision/recall/F1 under strict and relaxed overlap;
- speaker/target attribution accuracy;
- modality, negation and temporal-scope accuracy where annotated;
- unsupported-inference rate;
- false-positive burden per task;
- explicit abstention rate and coverage-risk curves;
- calibration (Brier score and reliability diagram where appropriate);
- critical boundary violations;
- per-task-family/domain/metadata-condition slices.

Document zero-division and label-absence policies. Never silently omit a label with no positives; report its prevalence and why a metric is undefined. Retain the full metric vector. A weighted summary may be provided only as a clearly secondary view with pre-registered weights.

### 5.5 Safety policy

Use structured task-aware claim policy, deterministic lexical tripwires and human/semantic review. Lexical rules are warning layers only. They cannot decide quoted/negated statements, irony or paraphrases. Apply diagnosis prohibition to every task family, including longitudinal. Distinguish a qualified recurring-pattern hypothesis from a fixed enduring personality assertion. Keep all critical violations visible outside aggregate averages.

### 5.6 Acceptance criteria for Score A

- A complete offline fixture has known structured predictions and human-authored reference annotations.
- Span, attribution, negation, missing-output and abstention edge cases are tested.
- The evaluator cannot run without valid annotation references.
- No generator intent or profile field enters Score A.
- Metrics can be reproduced from frozen inputs and a scoring-version hash.
- The CLI clearly distinguishes validation/smoke test from scored evaluation.

---

## 6. Milestone E — Score B and Score C diagnostics (v0.6.x)

### 6.1 Score B

Use the approved formulation:

`B_raw = U(candidate_vs_text_gold) - U(profile_prior_vs_same_text_gold)`

where `U` is the same bounded utility in `[0, 1]`, on the same eligible dimensions, same text-grounded reference, same missing-label treatment and same cases.

- The profile is a baseline/control, not truth.
- Only independently realized/assessable crosswalk dimensions are eligible.
- Non-realized or unmapped dimensions are non-identifiable, not candidate errors.
- Unsupported candidate claims cannot earn positive B credit; apply the evidence-support rule before calculating candidate utility and keep A's unsupported-inference penalty independently visible.
- Do not cap candidate utility at profile-prior utility; that obscures error magnitude.
- Report unweighted B as primary diagnostic. Realization-weighted alternatives are sensitivity analyses only, with preregistered weights.
- Report eligible coverage and non-identifiability rate alongside signed percentage-point delta and confidence intervals.
- Never use B as a reward signal with locked-test feedback or allow it to offset poor A.

Resolve any code/document formula disagreement in favour of `docs/SCORING_AND_VALIDATION.md`, and record the resolution in `DECISIONS.md`.

### 6.2 Score C

Implement separately:

- profile-to-text realization fidelity;
- blind-reader perceived characterization;
- candidate versus reader impression;
- profile versus reader impression;
- generator/template/domain fidelity;
- non-identifiability rate.

Never merge C into A or B. Do not state that reader impressions reveal actual private state.

### 6.3 Statistics

Use paired comparisons and cluster bootstrap by person/case-family as appropriate. Report 95% confidence intervals, effect sizes, sample sizes and eligible coverage. Pre-register primary comparisons; label additional comparisons exploratory and handle multiple comparisons transparently. Human disagreement is a result, not automatically noise.

---

## 7. Milestone F — auxiliary datasets and provenance (v0.6.x)

The current registry is a candidate register, not permission.

For every dataset release, verify from primary sources:

- exact source URL and paper/release/version/date;
- retrieval date;
- license text and original source;
- data access/terms and redistribution status;
- source population and domain;
- label definitions/provenance;
- sensitive content and privacy restrictions;
- duplicate/overlap lineage with other datasets;
- permitted roles: reference-only, train, development, external test;
- file checksums and preprocessing lineage.

Implement separate adapters for ATOMIC, Event2Mind, Social Chemistry 101, SBIC/Social Bias Frames, MFTC/MFRC, SocialIQA, and any approved emotion resources. Do not merge unrelated labels into one psychology target. Do not download data, accept terms, redistribute, or include patient/private text without explicit rights and user approval.

Source lineage must be checked before claiming independent test results. Group parent source/question/conversation across splits. Preserve original labels and provide explicit, reviewable crosswalks.

---

## 8. Milestone G — Harness² integration (v0.7.x)

Do not integrate by guesswork.

1. Inspect the official `google-research/harness2` repository.
2. Pin an exact commit SHA before implementing.
3. Read the pinned README, setup instructions, `SurfaceSpec` declarations, component tree validation, task model, executor, judge, benchmark runner, result serialization and network/sandbox controls.
4. Produce `reports/HARNESS2_COMPATIBILITY.md` with source paths, commit SHA, exact findings and unresolved questions.
5. Confirm whether a supported public benchmark extension API exists. Do not assume one.
6. Implement an external adapter first. Only fork upstream if a verified limitation requires it.
7. Candidate tasks remain the strict PsychBench schema 1.0 envelope. Adapt them at the boundary; do not add private fields to satisfy Harness².
8. Harness² may compare candidate behaviour during Propose–Probe–Compose, but it never receives hidden profiles, gold labels, evaluator code or per-example test feedback.
9. Harnessing-level memory may retain only approved, sanitized development lessons.
10. Run recursive improvement on development tasks only. Freeze candidate version/component hashes before locked evaluation.
11. Begin with deterministic/local demo or `k=1`; increase recursion only after evidence of benefit.
12. Compare baseline and Harness² candidate on identical task payloads, models, model versions, output schemas, tool permissions and budgets.

Test task families separately: single-text classification, evidence extraction, ambiguity resolution, multi-text analysis, contradiction detection and auxiliary social-cognition reasoning. Do not assume recursive harness optimization helps every task.

No Vertex/model API call, cloud authentication, GCP/Azure provisioning, or paid execution until explicit approval and cost/quota preflight. Azure for Students does not imply Google Vertex credits.

---

## 9. Candidate execution, result collection and threat model

The v0.3 Podman script is a starter, not complete orchestration. Harden it and test it.

Required future controls:

- one task per isolated candidate session;
- no shared writable memory or workspace between paired conditions;
- candidate task input read-only;
- one task-specific output directory;
- no network by default; any model access only through a separately approved restricted gateway;
- no oracle, generation DB, annotation, evaluator, split secret or locked-test mount;
- no evaluator credentials or provider secrets in candidate environment;
- resource, PID, CPU, memory, timeout and output-size limits;
- safe log redaction;
- frozen candidate output before evaluation;
- trusted result collector validates task IDs, output hashes and schema;
- candidate cannot read other candidate outputs or delete the run;
- evaluator is a separate user/process/container after freeze.

Adversarial tests must attempt filesystem enumeration, known oracle paths, environment inspection, network access, symlink/mount escape, output traversal, oversized output and access to another task's output. Tests must demonstrate denial; documentation alone is not enough. Do not claim perfect isolation against host kernel/runtime compromise.

---

## 10. Baselines, experiments and reporting

Implement a model-agnostic candidate adapter interface with at least a deterministic mock candidate. Later adapters may include zero-shot LLM, few-shot LLM (development examples only), constrained JSON LLM, ontology/retrieval pipeline, smaller classifier, subagent/ensemble, human-assisted and Harness²-optimized systems.

All candidates receive exactly the same task payload for a given comparison. Record:

- model/provider and exact version;
- prompt and output-schema hashes;
- context window and sampling parameters;
- repetition count;
- metadata condition;
- tool/network permissions;
- timeout/retry policy;
- model-call count, cost and latency;
- parse/schema/failure rate;
- Harness² commit, component tree and recursion budget if applicable;
- task-set hash and output hash.

If a provider silently updates a model, treat it as a new version. Do not assume “Leia” or “JEV” identities.

Produce separate A, B and C reports and a human-readable report. Include sample size, confidence intervals, prevalence, annotation reliability, eligible coverage, missing outputs, critical failures and dataset limitations. Never display one combined score that conceals failure.

---

## 11. Configuration, reproducibility, packaging and code quality

- Keep `configs/` as versioned YAML; validate its structure and pass typed settings explicitly to runtime components.
- Every security-critical setting must be enforced by an operating-system/container/tool control. A YAML boolean is not a security boundary.
- Unsupported security settings must fail closed.
- Use one source of package version and a separate generator/backend version.
- Use a committed `uv.lock` or equivalent lockfile once dependencies are stable; do not install dependencies from the network without authorization.
- Test supported Python versions in CI; Python 3.12 is the primary Harness²-oriented target, but do not claim untested versions.
- Verify all schemas with Draft 2020-12 and test actual generated records against relevant schemas.
- Test database foreign keys and data relations, not only JSON shape.
- Keep canonical dataset content hashes separate from run IDs, randomized opaque aliases and execution timestamps.
- Preserve random seed references privately. Never write seeds in candidate payloads or candidate-accessible manifests.
- Add migration/version rules before changing SQLite schema or candidate schema versions.

---

## 12. Release gates and definition of done

Do not mark a release research-ready solely because tests pass.

### Engineering complete

- clean install and reproducible dependency set;
- complete automated schema validation;
- generation, publication, split, candidate execution, result freeze and evaluator all run offline on fixtures;
- private/candidate separation enforced and adversarially tested;
- no stale task, mismatched manifest or broken referential integrity;
- full unit/integration/security/end-to-end test suite passes;
- docs and implementation status agree with code.

### Research pilot ready

- generator families and ontology reviewed;
- pre-registered distributions and conditions;
- human-reviewed pilot text quality;
- blind annotation manual and assignment workflow;
- at least two independent text-grounded annotations per pilot item;
- reliability, prevalence, ambiguity and non-identifiability reported;
- Score A computed against human annotations only;
- no claims of clinical validity.

### Benchmark release ready

- independent external/auxiliary task validation with source rights;
- grouped split and contamination audits;
- locked test isolation;
- fully specified Score A/B/C and statistical protocol;
- pinned Harness² integration if included in the release;
- reproducible model/harness experiments and cost records;
- security and governance review.

### Always stop before

- paid model calls;
- GCP/Vertex or Azure provisioning;
- fine-tuning or GPU jobs;
- third-party dataset download/terms acceptance;
- real-person/private message acquisition;
- public endpoint or consequential deployment.

Each needs explicit user approval and, where relevant, a separate written preflight. Do not treat this implementation brief as authorization.

---

## 13. Required deliverables from the next agent

1. Updated complete project source and schemas.
2. Passing test suite and test report.
3. Updated `IMPLEMENTATION_STATUS.md`.
4. Updated `DECISIONS.md` with any new working decisions and rationale.
5. `reports/IMPLEMENTATION_REPORT.md` listing changes, tested behaviour, known limitations and unresolved questions.
6. If Harness² integration is attempted: pinned commit and compatibility report with evidence.
7. If data adapters are attempted: source provenance/licence ledger and no unapproved copied datasets.
8. A new complete project archive preserving all user data and prior runs.

The final response must distinguish completed implementation from design-only or unverified work. Do not claim research validity, security certification or Harness² compatibility without the corresponding evidence.
