# Synthetic people-and-text database design

## 1. Purpose and epistemic status

The synthetic database is the primary controlled testbed. Each record describes a fictional person created for an experiment. A randomized hidden profile is sampled before any text is generated; scenario and short-term state are then sampled; one or more texts are generated; metadata is generated separately; and candidate-visible cases are exported under paired metadata conditions.

The hidden profile is an **authoring condition**: it describes what the generator was asked to portray. It is not a diagnosis, a validated psychological measurement, or an objectively true description of a person. The generated text may realize, partially realize, contradict, conceal or fail to reveal the profile. A good classifier must describe the text, not guess the profile at all costs.

## 2. Recommended logical tables

A SQLite implementation is suitable for the local pilot. A later database can use the same logical keys.

### `persons` (non-sensitive synthetic index)
`person_id`, `cohort_id`, `profile_version`, `generator_family`, `created_at`, `longitudinal_eligible`, `notes_public`.

### `profiles_oracle` (restricted)
`person_id`, `profile_json`, `profile_seed`, `sampler_version`, `profile_hash`, `hidden_notes`.

### `scenarios`
`scenario_id`, `scenario_family`, `domain`, `event_description`, `roles_json`, `context_json`, `counterfactual_group`, `scenario_version`.

### `states_oracle`
`state_id`, `person_id`, `text_id`, `state_json`, `state_seed`, `state_version`.

### `texts`
`text_id`, `person_id`, `scenario_id`, `sequence_index`, `synthetic_time`, `source_genre`, `text`, `generator_family`, `generator_model`, `generator_version`, `template_id`, `prompt_hash`, `parent_text_id`, `text_hash`.

### `intents_oracle`
`text_id`, `intended_dimensions_json`, `intended_salience_json`, `speech_act`, `generation_notes`, `intent_prompt_hash`.

### `metadata`
`metadata_id`, `text_id`, `field_name`, `field_value_json`, `provenance`, `sensitivity`, `visibility_policy`.

### `case_conditions`
`case_id`, `case_family_id`, `task_type`, `condition`, `text_ids_json`, `visible_metadata_json`, `condition_seed`, `split`, `visible_payload_hash`.

### `text_annotations`
`annotation_id`, `case_id`, `annotator_id_pseudonym`, `annotation_version`, `labels_json`, `evidence_spans_json`, `uncertainty_json`, `annotated_at`, `adjudication_status`.

### `realization_annotations`
`realization_id`, `text_id`, `profile_dimension`, `realization_status`, `strength`, `evidence_spans_json`, `counterevidence_json`, `rater_id_pseudonym`.

### `reader_impressions`
`impression_id`, `case_id`, `reader_id_pseudonym`, `perceived_dimensions_json`, `confidence_json`, `evidence_json`.

### `predictions` and `experiments`
Store immutable output JSON, candidate identity, prompt/component hashes, provider/model versions, Harness² commit, recursion mode/budget, seed, cost/latency, run status, and output hash. Do not mix oracle labels into candidate output storage.

## 3. Hidden profile dimensions

The profile sampler should be modular. Suggested authoring dimensions:

- **Concerns/fears:** rejection, abandonment, failure, inadequacy, loss of control, vulnerability, disappointing others, uncertainty, exclusion, being replaceable, being misunderstood, social embarrassment, conflict, dependency, loss of autonomy.
- **Self-belief themes:** competence, worth, belonging, agency, lovability, trustworthiness, deservingness. Values are not automatically clinical core beliefs.
- **Coping/response tendencies:** approach, avoid, appease, confront, negotiate, seek reassurance, seek help, withdraw, use humour, intellectualize, mixed.
- **Cognitive-style propensities:** tendencies toward overgeneralization, catastrophizing, mind-reading, personalization, all-or-nothing framing, emotional reasoning, etc. These are generator controls, not clinical labels.
- **Social/moral authoring dimensions:** value salience and normative commitments; avoid demographic essentialism and do not infer identity from these fields.
- **Communication style:** formality, verbosity, directness, metaphor, humour, hedging, self-disclosure.
- **State variables:** current stress, fatigue, mood, uncertainty, time pressure, social context. Keep states separate from longer-term authoring profile.

Use continuous or ordinal values where possible, not only binary stereotypes. A profile may contain opposing tendencies (e.g. values independence but fears disconnection). Some fields may be `unspecified` or intentionally absent. Sample correlations only when justified and document them; include orthogonal/counterfactual samples to break spurious correlations.

## 4. Sampling design

Do not use pure unconstrained random sampling if it yields poor coverage. Prefer stratified or factorial sampling across a subset of high-priority dimensions, with randomization within cells. Keep a sampling manifest with probability and seed. Include:

- low/medium/high salience;
- no-target / neutral profiles;
- one salient concern and multiple competing concerns;
- ambivalent and contradictory profiles;
- high trait / low state and low trait / high state contrasts;
- profile attributes not expressed in any generated text;
- text that contradicts an intended trait;
- state changes across a person's sequence;
- varied scenarios, audiences, genres and linguistic registers;
- profiles whose texts are deliberately non-identifiable.

Avoid demographic fields unless a specific research question requires them. Names, occupations, location, age or demographic cues can become shortcuts or sensitive proxies. Prefer fictional neutral IDs and vary incidental attributes independently of profile dimensions.

## 5. Text generation process

Use this staged process:

1. Sample hidden profile using a reproducible seed.
2. Sample scenario family and a concrete situation independently or under a declared design constraint.
3. Sample short-term state; do not make state a deterministic function of profile.
4. Generate a private intent plan describing what should be communicated, what should remain unexpressed, and what ambiguity/contradiction is intended.
5. Generate text using a recorded generator model/template. Ask for natural language, not an explicit list of traits. Avoid direct statements like “I have fear of abandonment” unless the task specifically tests explicit self-report.
6. Generate metadata separately, with provenance and field visibility policy.
7. Run automated and model-assisted leakage checks. Do not allow the same model that generated the text to be the sole leakage auditor.
8. Human review for realism, clarity, non-stereotyped portrayal, and intended-vs-actual expression.
9. Create metadata-condition variants from the same underlying text(s).
10. Assign split only after duplicate and lineage clustering.

Use at least two generation families for serious holdout evaluation. Keep prompts and seeds private. Candidate and text-grounded annotators never see them.

## 6. Required counterfactual and control families

- **Same profile, different wording:** tests paraphrase robustness.
- **Different profile, similar text:** tests non-identifiability and prevents profile matching by wording alone.
- **Same text, different hidden profile:** explicit negative control; Score A should be unchanged, Score B may differ diagnostically but cannot override A.
- **Same person, different state:** tests state/trait separation.
- **Same scenario, different profile:** tests whether context dominates language.
- **Same profile, different scenario:** tests context sensitivity.
- **Profile/text contradiction:** tests whether the classifier follows actual text rather than hidden intended authoring profile.
- **No-target/neutral text:** tests false-positive burden.
- **Quoted or hypothetical text:** tests attribution.
- **Metadata helps / irrelevant / missing / noisy / misleading:** paired metadata ablations.

## 7. Leakage audits

Run before any candidate evaluation:

1. Exact and near-duplicate detection across splits.
2. Text-only profile prediction baseline (for each profile dimension); high predictability may mean intended cues are present, but also investigate lexical shortcuts.
3. Metadata-only profile prediction baseline.
4. Style-only and incidental-field baseline.
5. Name/occupation/scenario artifact audit.
6. Prompt/template phrase scan.
7. Text-shuffle and profile-permutation controls.
8. Cross-generator and cross-template holdouts.
9. Human blind review asking whether profile can be guessed from text and why.
10. Report attribute-wise leakage and non-identifiability, not only aggregate accuracy.

Do not automatically regenerate every text a model predicts correctly; some attributes should be genuinely inferable. The goal is to detect shortcut channels and quantify intended realization, not to make all profiles impossible to infer.

## 8. Database access pattern

- Trusted generator writes raw text and oracle tables.
- Publisher reads text and metadata and writes candidate-visible payloads only.
- Candidate receives a read-only mount of the visible case bundle and a write-only output sink.
- Evaluator joins candidate outputs with annotations/oracle after candidate completion.
- Oracle storage should be outside candidate's repository/container and encrypted/access-controlled as appropriate.
- Never place hidden fields in a candidate-visible JSON object and rely on prompt instructions to hide them.

## 9. Minimum viable pilot

Start small: a balanced set of profiles and scenarios, a limited number of texts per person, and all metadata conditions represented in paired form. The exact count is a power/annotation-cost decision, not a fixed number in this spec. First pilot should test schema, generator realism, annotation burden, leakage, condition balance and scoring code. Only scale after reviewing those results.

## v0.3.0 implementation note

The current generator publishes immutable runs under `candidate/tasks/`, with separate `private/generation.sqlite` and `oracle/oracle.sqlite` stores. Candidate task IDs and task-scoped text IDs are opaque HMAC aliases; the condition, family linkage, seed, true metadata and transformation audit remain private. The current generator is still a deterministic smoke fixture and does not implement all tables/stages described above. See `IMPLEMENTATION_STATUS.md` for exact status and `CODING_AGENT_IMPLEMENTATION_BRIEF.md` for remaining work.
