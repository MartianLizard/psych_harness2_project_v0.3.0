# Benchmark specification

## 1. Research questions

RQ1. How accurately can candidate systems describe psychological and social-cognitive content that is explicit or reasonably supported by a text?
RQ2. How well do systems distinguish explicit statement, observable action, plausible inference and unsupported speculation?
RQ3. How does access to metadata affect accuracy, calibration, abstention and overreliance?
RQ4. How well do systems identify recurring patterns across multiple independently attributed texts, including counterevidence and change?
RQ5. How well do systems perform on auxiliary event-intention, social-norm, moral-foundation and stereotype-frame tasks without converting those labels into author traits?
RQ6. Does Harness² harness optimization improve performance over a fixed-model baseline, and do improvements generalize to held-out people, scenarios, templates and generator families?
RQ7. Does a system's description align with the hidden authoring characterization better or worse than the profile prior, conditional on what the text actually expresses?

## 2. Units and hierarchy

- **Person:** fictional synthetic entity with hidden profile. A person is not a real participant.
- **Text:** one generated utterance/document. It is the unit for single-text tasks.
- **Conversation/event:** a contextual unit containing one or more texts and speakers.
- **Case:** a task payload made from one or more texts plus one metadata condition.
- **Case family:** paired versions of the same underlying text(s) under metadata conditions.
- **Person bundle:** multiple independent texts from one synthetic person for longitudinal tasks.
- **Task instance:** the exact visible payload submitted to a candidate system.
- **Annotation unit:** text span, proposition, or case-level judgment.
- **Experiment:** a fixed candidate configuration evaluated on a defined set of task instances.

## 3. Single-text ontology

Annotate the following as separate fields; do not force a single label when multiple layers are present.

### 3.1 Speaker and attribution
Identify narrator/speaker, quoted/reported speaker, addressee, target of an evaluation, and whether first-person statements are authored by the speaker or merely quoted. Record uncertainty.

### 3.2 Situation and context
Extract explicit event, time reference, participants, setting, and source genre. Do not invent missing context. Context metadata may supplement but not override text.

### 3.3 Emotion
Distinguish explicitly named emotion (“I feel anxious”) from inferred affect (“my stomach dropped”). Record target, polarity/valence if supported, intensity only if supported, and evidence. Avoid treating emotion as enduring state.

### 3.4 Thought/appraisal
Capture the speaker's interpretation, prediction, evaluation, assumption or self-talk. Separate it from objective event description. Preserve modality (“maybe”, “I think”), negation and conditionality.

### 3.5 Belief
Separate explicit belief (“I believe I am not good enough”) from candidate underlying belief theme (“possible inadequacy concern”). Inferred core-belief themes require evidence and uncertainty. Never label an unexpressed latent belief as fact.

### 3.6 Fear/insecurity
Record explicit fear/worry/concern separately from a possible underlying theme. Example: “I'm scared they will leave” supports explicit fear of abandonment/rejection in this text; it does not prove persistent rejection sensitivity or attachment style.

### 3.7 Cognitive distortion candidate
Use a documented taxonomy (CODIPAD-style categories as an initial candidate). Apply only when the text contains a sufficiently clear cognitive pattern; ordinary pessimism, factual risk assessment, justified anger or uncertainty should not be automatically pathologized. Multiple labels may apply; no-distortion and ambiguous/insufficient evidence are valid.

### 3.8 Observable behaviour
Describe actions reported in the text (e.g. “did not send a reply”). Do not infer hidden motivation solely from the action. If the person states a reason, record it as an attributed explanation, not verified cause.

### 3.9 Social/moral content
Record moral judgment, norm claim, value language, implied stereotype or bias frame as content expressed in text. Keep speaker attribution. Do not infer stable author-level ideology, demographic identity or prejudice from a single statement.

### 3.10 Evidence and uncertainty
Every nontrivial claim should link to one or more exact text spans and identify whether support is explicit, strongly implied, weak/ambiguous, or absent. Permit multiple interpretations and abstention.

## 4. Longitudinal ontology

For each candidate pattern, record: pattern label, contributing text IDs, evidence spans, recurrence count, time span, context diversity, supporting instances, counterexamples, state/context moderators, alternative explanations, whether the pattern is stable/episodic/changed/unclear, and confidence. Do not infer permanence from frequency alone. Avoid arbitrary fixed recurrence thresholds until pilot data establishes reliability; test thresholds as hypotheses.

## 5. Auxiliary task families

Each auxiliary benchmark is independently versioned and scored:
- `event_intent`: plausible event-level intention/need/want, with multiple plausible answers allowed where source supports them.
- `event_reaction`: likely emotional reaction of PersonX/other participant, not verified state.
- `social_norm`: norm/rule-of-thumb or judgment for a situation; record cultural/context caveats.
- `bias_frame`: target group and implied stereotype expressed by the text; no author trait conclusion.
- `moral_foundation`: moral foundation(s) expressed by the text, not the author's stable morality.
- `social_commonsense_qa`: source-defined multiple-choice task with original answer key and evaluation.
- `emotion_expression`: source-specific emotion labels.

Do not create a single omnibus “psychological label” by merging incompatible source taxonomies. Use explicit crosswalks and keep source-specific task scores.

## 6. Data splits

At minimum: train/development/locked-test for any supervised or prompt-example use. Group by person, scenario family, source conversation/question, and near-duplicate cluster. Hold out generator model/template family for an external robustness split. Keep metadata condition pairs in the same split. Longitudinal bundles cannot be split across partitions. A locked test should use fresh seeds and be inaccessible to candidate/improver. For external datasets, use official splits when appropriate but also audit source overlap and contamination.

## 7. Synthetic vs external data roles

Synthetic data is the controlled primary benchmark, not automatically human-realistic. Public datasets are source-specific auxiliary benchmarks and possible supplementary training/development sources after licence checks. Human-reviewed synthetic annotations define Score A. Profile-aware annotations define realization diagnostics. No synthetic profile label is a human psychological ground truth.

## 8. Minimum benchmark release artifacts

- Dataset card and generation datasheet.
- Versioned ontology and annotation manual.
- Schema-validated visible and oracle records.
- Split manifest with grouping logic (private for locked test).
- Provenance and source registry.
- Annotation agreement report.
- Leakage audit report.
- Scoring code, unit tests and metric definitions.
- Baseline system outputs and exact configs.
- Model/harness/seed/component hashes.
- Limitations and intended-use statement.
