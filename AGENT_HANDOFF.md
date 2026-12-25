# MASTER AGENT HANDOFF — Psychological & Social-Cognition Benchmark for Google Harness²

**Document status:** authoritative project handoff; design specification, not a claim that the benchmark is clinically validated.
**Last assembled:** 2026-12-25.
**Project phase:** research design + local scaffold; no cloud resources, paid model calls, data acquisition, or fine-tuning authorized.
**Primary language:** English for the first benchmark release. Multilingual expansion is deferred, not cancelled.
**Intended use:** research and system evaluation only. No public inference endpoint or consequential use.

> Agent instruction: Read this file first, then `DECISIONS.md`, `docs/HARNESS2_INTEGRATION.md`, `docs/BENCHMARK_SPEC.md`, `docs/SYNTHETIC_DATA_DESIGN.md`, `docs/SCORING_AND_VALIDATION.md`, `docs/DATASETS_AND_PROVENANCE.md`, `docs/ANNOTATION_PROTOCOL.md`, `docs/SECURITY_GOVERNANCE.md`, `docs/ROADMAP_AND_GATES.md`, `NEXT_AGENT_TASK.md`, `IMPLEMENTATION_STATUS.md`, and `CODING_AGENT_IMPLEMENTATION_BRIEF.md`. Treat unresolved decisions as unresolved. Do not invent compatibility, dataset rights, benchmark gold labels, or cloud entitlements. Do not overwrite or expose oracle data.

---

## 0.1 v0.3.0 implementation status (authoritative for current code)

The repository now has a v0.3.0 foundation release. For actual implemented/not-implemented status, read `IMPLEMENTATION_STATUS.md`; for the next implementation assignment, read `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.

Implemented foundation changes include immutable atomic run publication; `candidate/tasks/` as a strict candidate-only export; separate private `generation.sqlite` and `oracle.sqlite` stores; per-run HMAC task aliases and per-task text aliases; private condition/linkage/transformation records; fail-closed loading of local-only YAML safety settings; a single-task rootless Podman isolation starter; structured prediction and expanded schemas; and regression tests for stale output, condition pairing, leakage fields, aliases, metric length mismatches and longitudinal boundary violations.

The smoke generator remains a deliberately limited fixture. It is not a validated simulator and generated intent is not human gold. Complete research-grade generation, split/leakage pipeline, human annotation, Score A/B/C evaluation, auxiliary data adapters and pinned Harness² integration remain unfinished. Do not claim those features are operational merely because a specification or schema exists.

New run layout:

```text
run/
├── candidate/tasks/*.json   # only candidate-visible payloads
├── private/generation.sqlite
├── oracle/oracle.sqlite
└── generation_manifest.json
```

Only one file under `candidate/tasks/` may be mounted read-only into a fresh isolated candidate session. Never mount the run root, `private/`, `oracle/`, evaluator or locked-test data.

---

## 1. Executive project definition

Build a reproducible, model-agnostic research benchmark and evaluation system for text-based psychological and social-cognitive analysis. The initial benchmark is a **synthetic relational database of fictional people**. Each fictional person receives a randomly sampled hidden authoring characterization before text generation. One or more texts are then generated from that characterization under controlled scenarios, states, goals, styles, and time points. Candidate classifiers/agents see only the text and the metadata condition assigned to a run. They never see hidden profiles, generation prompts, intended labels, generator seeds, human annotations, or evaluator code.

The project tests two different capabilities:

1. **Text-grounded analysis:** What does the actual text explicitly state or reasonably support? This is the primary quality target and is judged against blinded human interpretation of text plus the metadata visible in that experimental condition.
2. **Characterization-alignment diagnostic:** How does the candidate's text-based description compare with the hidden authoring profile and generator intent? This is secondary and diagnostic. The hidden profile is a generative control, not psychological truth and not automatically recoverable from the text.

An optional third diagnostic view separates (a) profile-to-text realization fidelity, (b) what blind readers infer from the text, and (c) what the system infers. Never collapse these into one truth score.

The benchmark has separate **single-text**, **multi-text/longitudinal**, and **auxiliary social-cognition** task families. The single-text task can label expressed emotion, explicit fears/insecurities, stated beliefs, cognitive appraisals/distortion candidates, observable behaviour, social judgments, moral language, and stereotypes expressed in the text. It must not infer enduring personality, stable dispositions, diagnosis, enduring motivation, author-level demographic bias, or hidden motivation from behaviour alone. Multi-text analysis may examine recurrence, consistency, change, and counterexamples only when texts are reliably linked to the same fictional person and are sufficiently independent and contextually/temporally varied. Diagnosis remains out of scope even longitudinally.

The broader dataset scope explicitly includes ATOMIC, Social Chemistry 101, SBIC, MFTC/MFRC, Event2Mind, SocialIQA and related social/moral/bias resources as **auxiliary task benchmarks**. These describe event commonsense, social norms, moral sentiment, stereotypes expressed in text, or plausible intentions/reactions. They do not establish the author's private fear, stable personality, demographic identity, or actual motivation.

## 2. What the project is not

- Not a diagnostic, screening, clinical triage, employment, insurance, education, policing, credit, or other consequential decision system.
- Not a tool for profiling real people from social posts or private messages.
- Not a claim that a synthetic profile is a person's real psychological state.
- Not an assumption that all fears, insecurities, biases, or motives can be inferred from language.
- Not a fine-tuning project by default. Fine-tuning is a later experiment only if baseline evidence justifies it.
- Not a native Harness² benchmark plugin yet. The project currently contains a Harness²-oriented integration contract and component drafts. The pinned upstream API must be inspected before implementation.
- Not a cloud deployment. Current approved state is local research/training-only planning; no endpoint.

## 3. User decisions and constraints already established

| Decision | Current value | Rationale / consequence |
|---|---|---|
| Initial language | English only | Allows deeper annotation and validation before language transfer. Earlier multilingual interest is deferred to a later phase. |
| Intended use | Research | No operational profiling or consequential decisions. |
| Initial deployment | Training/evaluation only | No public inference endpoint. |
| Cloud | Azure for Students is available as a possible later option | Student access does not prove quota, GPU availability, or zero cost. No provisioning without explicit approval and a written cost/quota preflight. |
| Harness | Google's open-source `google-research/harness2` (Harness²) | Exact repository was verified. Do not confuse it with unrelated Google agent projects. |
| Core test data | Synthetic database of fictional people with hidden profiles and generated texts | Enables controlled experiments and an oracle for diagnostics while keeping candidate input blind. |
| Data visibility | Candidate sees text and assigned visible metadata only | Hidden profile, generator prompt, seeds, intended labels, annotation and test oracle remain isolated. |
| Scores | A: text-grounded primary; B: characterization-alignment secondary; C: optional diagnostics | Prevents hidden authoring intent from overriding actual textual evidence. |
| Metadata | Systematically varied across paired conditions | Tests value and overreliance rather than randomly omitting fields. |
| Social/moral datasets | Include as auxiliary tasks | User explicitly wants ATOMIC, Social Chemistry, SBIC and related benchmarks included. |
| Fine-tuning | Not assumed; not first step | First compare baselines and Harness² harness improvements. |
| Models | Leia and JEV mentioned, identities/versions not yet specified | Do not assume what these refer to; request exact product/model/version/endpoint details. |
| Costs | No paid calls, cloud provisioning, subscriptions or dataset purchases without explicit approval | Harness² model-backed runs and Vertex calls may incur costs. |

Earlier provisional model ideas (ModernBERT-base, DeBERTa-v3-base, multilingual DeBERTa) and Azure ML SDK v2/PyTorch are **not binding final decisions**. Re-evaluate only after the benchmark and baseline task are stable. Earlier hyperparameters (3 epochs, 2e-5 learning rate, batch 16, max 512) are merely historical placeholders, not approved defaults.

## 4. Core scientific distinction: four kinds of information

Every record and evaluation must keep these distinct:

1. **Text content:** literal statements, quoted/reported speech, explicit emotions, expressed opinions, described actions, linguistic framing.
2. **Text-grounded interpretation:** human-judged inferences reasonably supported by the text and allowed visible context. These remain interpretations and may have multiple valid readings.
3. **Hidden authoring profile and generator intent:** private controls used to generate a fictional person's texts. This is not visible to candidates or text-only annotators and is not the ground truth for Score A.
4. **Unknowable / unsupported facts:** latent traits, diagnoses, identity, motives, or beliefs that cannot be concluded from the supplied text. The system should explicitly abstain or qualify claims.

A profile can be high in a fear dimension while a particular text does not express it. A text can express a fear not represented in the profile. A generated person may be ambivalent, deceptive, context-sensitive, changing, or simply not reveal the relevant attribute. A valid answer can be “insufficient evidence.”

## 5. Task families

### 5.1 Single-text analysis
Input: one text unit and one metadata visibility condition.
Allowed: explicit emotion; explicit fear/insecurity; stated belief; thought/appraisal; candidate cognitive distortion; observable action; expressed moral/social judgement; stereotype/bias frame present in text; speaker/target attribution; evidence spans; uncertainty; abstention.
Not allowed: stable personality, clinical diagnosis, enduring motivation, person-level demographic/social-bias attributes, hidden motive inferred from behaviour alone.

### 5.2 Multi-text / longitudinal analysis
Input: multiple independent text units attributed to one synthetic person, in order, with some combination of dates, time gaps, context and source metadata.
Allowed cautiously: recurring expressed concerns/beliefs; repeated behaviour; context-dependent patterns; change over time; contradictory evidence; possible stable tendencies as hypotheses only.
Requirements: reliable synthetic identity linkage; multiple independent texts; temporal/context spread; deduplication; search for counterexamples; alternative explanations; clear confidence and scope. No diagnosis.

### 5.3 Auxiliary social-cognition tasks
These are separately scored task families, not folded uncritically into psychological labels:
- Event-to-intent / need / reaction / effect (ATOMIC, Event2Mind).
- Social norms and situational judgments (Social Chemistry 101).
- Stereotype/bias frames expressed by a text (SBIC and related Social Bias Frames).
- Moral-foundation language in text (MFTC/MFRC).
- Social commonsense multiple-choice reasoning (SocialIQA).
- Emotion expression (GoEmotions, ISEAR, EmpatheticDialogues where task definitions fit).

The candidate may say a statement expresses a stereotype; it may not conclude that the author has a stable prejudiced personality. A plausible event intention is a commonsense hypothesis, not verified private motivation.

## 6. Synthetic database design

Use a relational or logically relational store with separate visible and oracle partitions. The minimum entities are:

- `persons`: opaque synthetic person ID, generator cohort, profile version, creation seed reference. No hidden profile columns in candidate export.
- `profiles_oracle`: private profile vector, trait/concern dimensions, values, sensitivities, coping tendencies, communication style, state priors, contradictions/ambivalence, intended salience, hidden generation notes.
- `scenarios`: scenario ID, domain, event, roles, context variables, controlled factors, counterfactual family.
- `texts`: text ID, person ID, scenario ID, sequence index, relative/absolute synthetic time, source genre, raw text, generator/model/template version, provenance.
- `metadata_fields`: metadata field definitions, value, provenance, sensitivity, visibility eligibility.
- `case_conditions`: paired variants of a base case (text-only, minimal, contextual, missing/noisy/misleading metadata), exact visible fields and condition seed.
- `generation_intents_oracle`: per-text intended profile attributes, target salience, intended speech act and generation instructions.
- `text_annotations`: blinded text-grounded annotation track.
- `realization_annotations`: separate profile-aware track rating whether intended profile dimensions were actually expressed, with spans and counterevidence.
- `reader_impressions`: blind readers' perceived characterization, not shown to text-grounded annotators.
- `predictions`: immutable candidate outputs with model/harness/prompt metadata.
- `experiments`: config hashes, run seeds, Harness² version, model versions, recursion mode/budget, costs and output hashes.

Do not put hidden profile or generation prompt in the same file, table export, task manifest, environment variable, filesystem mount, log stream, or memory store available to the candidate. A folder named `oracle/` inside the same checkout is not a security boundary. Use separate process/container and access controls; the candidate process must not be able to enumerate or read oracle storage.

## 7. Profile ontology and generation principles

Profiles are randomized authoring conditions, not claims about human psychological truth. Use a documented multi-dimensional ontology. Candidate dimensions may include:

- concern/fear themes (rejection, abandonment, failure, inadequacy, loss of control, vulnerability, disappointing others, uncertainty, exclusion, being replaceable, being misunderstood);
- self-appraisal and core-belief themes (competence, worth, belonging, agency, lovability) as authoring knobs;
- coping/response tendencies (approach, avoidance, appeasement, confrontation, negotiation, humour, help-seeking, withdrawal, mixed);
- cognitive style tendencies (e.g. catastrophizing or mind-reading propensity) as low/medium/high propensities, not deterministic phrase triggers;
- values and moral sensitivities (care/harm, fairness, loyalty, authority, purity, liberty where source ontology supports it);
- social expectations and norms;
- short-term states (stress, fatigue, mood, uncertainty) kept separate from stable profile controls;
- communication style (register, verbosity, directness, metaphor, humour) kept orthogonal where possible.

Avoid a simplistic one-trait-one-phrase generator. Sample profiles with mixtures, low salience, neutral dimensions, contradictions, ambivalence, changing states, and attributes that never surface. Use factorial/orthogonal or constrained random designs and record sampling probabilities. Generate some people with no salient target fear; some with multiple competing concerns; some whose texts contradict the prior; and some whose text is non-diagnostic. Include matched profiles and counterfactuals: same profile/different wording; different profiles/similar wording; same or near-identical text paired with different hidden profiles to demonstrate non-identifiability.

Pipeline stages must be separate and versioned: profile sampler -> scenario sampler -> state sampler -> intention planner -> text generator -> metadata generator -> leakage auditor -> human review -> annotation. Use more than one generator/model/template family for robust evaluation. Human-authored seed scenarios and examples should constrain quality. Record all generation model identifiers and prompts in oracle-only provenance.

The included generator in the starter ZIP is only a deterministic smoke-test generator. It is not a research-valid human simulator and its generated labels are not gold. Replace or extend it only after the schemas and annotation protocol are stable.

## 8. Metadata experiment

Metadata is an independent experimental factor. Each underlying text/case should have paired variants:

- `text_only`: no metadata beyond the text itself;
- `minimal`: sequence/order or coarse time gap only;
- `contextual`: relevant non-profile context such as source genre, conversational role, scenario type, or whether the text is a reply;
- `incomplete`: a relevant field deliberately absent;
- `noisy`: a field contains plausible but imperfect information;
- `misleading`: controlled, ethically harmless contradictory context, used only in an explicitly marked stress test.

Never reveal profile values, hidden generation intent, profile labels, or generator prompt fragments as metadata. Randomize condition assignment with reproducible seeds, retain paired IDs in the evaluator only, and compare the same underlying case across conditions. Report metadata lift, degradation, overreliance, calibration shift and error types. Include examples where metadata helps, is irrelevant, absent, noisy or misleading. Do not use ad hoc random omissions; the condition is a pre-registered factor.

## 9. Two primary score families and optional diagnostics

### Score A — Text-grounded analysis quality (primary)
Compare candidate outputs to blinded human annotations of the actual text plus exactly the metadata visible in that condition. Score explicit content, supported inferences, evidence spans, attribution, uncertainty and restraint. It must not be dominated by matching the hidden profile. Report per-task/per-label precision, recall, F1, macro-F1, PR-AUC where suitable, evidence-span precision/recall/F1, unsupported-inference rate, false-positive burden, abstention/selective-risk curves, calibration, robustness and subgroup/domain slices. A weighted summary may be offered, but never hide the metric vector or critical failures.

### Score B — Characterization-alignment diagnostic (secondary)
Compare candidate descriptions and a profile-derived prior against the same text-grounded reference, but only on a pre-defined crosswalk of dimensions where profile-to-text realization is assessable. A principled first version:

`B_raw = U(candidate_vs_text_gold) - U(profile_prior_vs_text_gold)`

where `U` is the same bounded utility (0..1) computed on the same eligible dimensions, with the same missing-label treatment. Report signed percentage points (`100 * B_raw`) and optionally normalized `B_norm = clip(B_raw / max(B_scale, epsilon), -1, 1)` only if a scale is preregistered. Do not use raw accuracy on imbalanced labels; use macro-F1 or a calibrated utility including precision and recall. Stratify by independently assessed profile realization; report unweighted B as the primary diagnostic and realization-weighted variants only as preregistered sensitivity analyses. Exclude attributes that were not intended to surface or cannot be mapped to text evidence from the primary B calculation; report them as non-identifiable rather than errors.

Important: the profile baseline is not truth. Positive B means the candidate matched human-judged text-grounded content better than the profile-derived prior; negative B means worse. Candidate A can be high while B is low/negative if the text contradicts the hidden profile. Candidate B can be positive while A is poor only if the B mapping is defective or narrow; this should trigger audit, not a success claim. Score B cannot reward unsupported claims: only claims passing evidence/annotation support contribute, and A's unsupported-inference penalty remains independently visible. Never optimize only B.

### Score C — optional diagnostic views (never merged)
- profile-to-text realization fidelity: which intended attributes actually appeared in the text;
- blind reader impression: what a reader infers from text and visible metadata without profile knowledge;
- candidate vs reader impression;
- profile vs reader impression;
- generator fidelity by template/model/domain;
- non-identifiability rate: cases where profile is not inferable from text even by informed readers.

Use confidence intervals, paired bootstrap by person/case cluster, and pre-specified comparisons. Human disagreement is a distribution/uncertainty signal, not necessarily noise to erase.

## 10. Human annotation tracks

Keep three independent panels/roles:

1. **Text-grounded annotators:** see only text and the metadata that would be visible to the candidate in that condition. Blind to profile, generator prompt, seed, intended traits, and any profile-aware ratings. Annotate explicit claims, emotion, belief/appraisal, fear/insecurity, cognitive distortion candidates, observable behaviour, social/moral judgement, stereotype expressed, evidence spans, speaker/target, negation, modality, hypotheticals, quoted/reported speech, time scope, ambiguity, alternative interpretations, unsupported claims and abstention.
2. **Profile-realization annotators:** see text, profile and generation intent after generation. Rate each intended dimension as expressed / partly expressed / contradicted / ambiguous / absent, with evidence and counterevidence. Separate panel from Track 1.
3. **Blind reader-impression panel:** sees only candidate-visible input; describes perceived characterization, uncertainty and confidence. Does not see profile or generator notes.

At least two independent annotators per item for the pilot; add a third for disagreement/rare labels. Use expert CBT/clinical consultation for cognitive distortion/core-belief taxonomy and domain experts for moral/bias task definitions. Do not imply that annotators diagnose. Develop training examples and calibration rounds; measure drift. Preserve individual annotations and adjudication history. Use Krippendorff's alpha or suitable alternatives for categorical labels, span agreement for evidence spans, prevalence-aware interpretation, and report prevalence and confidence intervals. Pay fairly and provide content warnings/opt-out for potentially offensive SBIC content.

## 11. Data sources and role boundaries

The synthetic benchmark is the primary controlled people/text testbed. Existing public datasets supply task definitions, supplementary training/dev material where licensed, external task-specific benchmarks, and label crosswalks. Do not combine datasets merely because they share words such as “fear,” “intent,” or “bias.” See `docs/DATASETS_AND_PROVENANCE.md` and `data/dataset_registry.yaml`.

Core/near-core candidates:
- CODIPAD: cognitive distortion fragments; verify exact 2026 paper/release/version, data rights, label definitions, patient-content restrictions and source lineage before use.
- CBT-Bench CBT-PC/CBT-FC: core-belief expression; small; reported CC-BY-NC-4.0 must be rechecked; likely overlap with TherapistQA-derived material.
- TherapistQA/Therapist Q&A and Shreevastava/Foltz: inspect source overlap; avoid independent split claims if same parent questions.
- A-RSQ: construct measurement instrument for rejection sensitivity, not a text-labelled dataset; use only for construct definition and potential future consenting-participant study.

Auxiliary datasets (user explicitly requested inclusion):
- ATOMIC/ATOMIC 2020: event commonsense relations such as intent, need, wants, effects and reactions; not actual private motives.
- Event2Mind: plausible PersonX intent/reaction and others' reactions to everyday events; not verified states.
- Social Chemistry 101: rules of thumb, norms and social judgments; culturally/contextually dependent.
- SBIC / Social Bias Frames: implied stereotype/target/group in text; label the text frame, not stable author prejudice.
- MFTC/MFRC: moral-foundation sentiment in tweets/comments; not an individual's stable moral personality.
- SocialIQA: multiple-choice social commonsense reasoning; benchmark task, not psychological annotation.
- GoEmotions, ISEAR, EmpatheticDialogues: emotion expression/elicitation context where definitions align; do not infer enduring state.
- PATTERNREFRAME, C2D2 and Indonesian CBT data: possible supplementary research resources, but English-first benchmark should not rely on non-English resources in initial release; verify exact licensing and source fit.
- IYAA: attachment-related multimodal recordings; restricted access and non-English; not initial data source unless permissions and scope later justify.

For every source, record exact URL, paper/version/date, retrieval date, licence text, access method, terms, source population/domain, label provenance, known overlap, sensitive content, permitted uses, hash, and whether it is allowed for training, development, external test, or reference only. Do not auto-download or redistribute until verified. The dataset registry is a candidate register, not permission.

## 12. Leakage, contamination and validity controls

- Separate candidate-visible export from oracle and annotation stores at the process/container level.
- Candidate and recursive improver never receive hidden profile, prompt, seeds, test labels, evaluator code, or per-example gold.
- Use holdouts by person, profile family, scenario family, template, generator model/version and time cohort; test on unseen combinations.
- Group all texts/fragments from the same person and parent conversation/question into one split.
- Deduplicate exact and near-duplicate texts; keep lineage links.
- Include artifact-only and metadata-only baselines; shuffled-text controls; profile prediction from style/name/occupation metadata; text-only vs metadata comparisons.
- Audit lexical shortcuts, names, jobs, time stamps, scenario cues, demographic markers and profile-specific phrase templates.
- Include counterfactual pairs: same text/different profile; same profile/different wording; same scenario/different profile; same profile/different state.
- Maintain a locked test set with hidden seeds; do not repeatedly query it during harness improvement.
- Candidate network access should be disabled or tightly allowlisted. Upstream Harness² docs warn executor web access can expose public benchmark rubrics/answers; configure restrictions before any benchmark evaluation.

## 13. Harness²-specific architecture

Verified upstream: `https://github.com/google-research/harness2`, Apache-2.0. Paper: Xu et al., *Harness²: Recursive Agent Harnessing for an Open World*, arXiv:2610.14224 (2026). It provides task-level Propose–Probe–Compose recursion and harnessing-level persistent learning while keeping model weights fixed. Its documented editable harness surfaces are system prompt, guardrails, memory, tool guidance, subagents, skills, scripts and plugins. The public README documents JobBench, LAB and WorkBuddy-Bench; it does not document a general third-party benchmark plugin API. Therefore:

- This repository is a companion benchmark project, not a fork and not a native plugin claim.
- Build a version-pinned custom benchmark adapter or a small upstream fork after inspecting the exact Harness² commit, task loading, benchmark registry, judge flow, executor flow and result serialization.
- The adapter must supply candidate-visible task payloads and capture candidate outputs. An independent evaluator then scores outputs after candidate freeze.
- Harness²'s contrastive Propose–Probe–Compose step should optimize the execution harness based on behavioral differences, not receive Score A/B gold labels or hidden oracle.
- Harnessing-level memory may retain only evidence-supported, sanitized development lessons; never test-specific labels or hidden profiles.
- Use separate dev and locked-test corpora. Recursive loops run on development only. Freeze component tree hashes and model versions before locked evaluation.
- Keep recursion budget small initially (`k=1` or local demo); compare parallel vs sequential only after baseline reproducibility. Harness² model-backed calls cost money; no calls until explicitly approved.

Upstream documented environment (verify at pinned revision): Linux, Python 3.12 (package may support 3.13), `uv`; model-backed runs additionally use Node.js 20+, Google Cloud CLI and configured model credentials; Vertex AI is the documented default route. The local demo uses deterministic editors/Python and needs no model credentials. Never assume Azure for Students funds Vertex calls. Azure ML is a separate optional later training environment and is not required for Harness² harness optimization.

## 14. System families to compare

Fair comparison must hold the visible task constant and log all versions/settings:
- Leia and JEV only after exact identity/version/API is clarified;
- general LLM zero-shot structured prompt;
- few-shot prompting using development examples only;
- constrained JSON/schema output;
- retrieval/ontology-supported pipeline;
- smaller supervised multi-label classifiers only after enough human-labelled data exists;
- subagent/ensemble variants;
- human-assisted workflow;
- Harness² baseline harness vs recursively improved harness.

Control model/provider/version, prompt, context window, temperature/sampling, repetitions, tool permissions, metadata condition, output schema, timeout, retry policy, cost, latency, failure rate and date. Distinguish model changes from harness changes. If providers silently update models, treat as a new version. Harness² does not fine-tune weights; it modifies the harness around the model.

## 15. Azure and cost rules

No Azure resource creation, workspace creation, compute cluster, storage account, endpoint, training job, or paid model call is authorized by this handoff. First produce a no-cost local smoke test and a resource/cost preflight. If later approved, confirm Azure for Students subscription status, remaining credit, allowed regions, quota, VM/GPU availability, storage/network charges, shutdown/deallocation behavior, and whether a student subscription permits the needed Azure ML features. The initial deployment remains training/evaluation only, no endpoint. Harness² model calls are a separate provider/cost decision; Azure student benefits do not automatically cover Vertex AI. Keep Azure configuration templates inert and fail closed until explicit approval.

## 16. Immediate next steps for the implementing agent

The detailed current assignment and acceptance criteria are in `CODING_AGENT_IMPLEMENTATION_BRIEF.md`. Work in that order. In brief:

1. Verify the v0.3.0 code, tests, schemas, run format and Podman isolation starter.
2. Complete the staged multi-family synthetic generator, profile/text ontology validation, constrained sampling and preregistered metadata transforms.
3. Implement grouped split manifests and a machine-checkable leakage audit.
4. Implement independent annotation tracks, balanced assignment, span validation, adjudication history and reliability statistics.
5. Implement claim-level Score A; then separately implement Score B and Score C.
6. Add permission-aware auxiliary dataset adapters only after primary-source rights and lineage checks.
7. Pin and inspect the actual Harness² upstream commit before writing an adapter. Prefer an external wrapper; do not assume a generic plugin API.
8. Harden candidate execution/result collection and adversarially test filesystem/network isolation.
9. Run offline tests only. Stop before API/model/cloud operations, third-party dataset downloads, fine-tuning, or provisioning and request separate explicit approval with cost/rights preflight.

Do not treat this summary as a replacement for the detailed coding-agent brief.

## 17. Agent operating rules

- Be explicit about facts, assumptions, hypotheses and unknowns.
- Verify exact versions and licences from primary sources; record retrieval date and SHA-256 hashes.
- Never invent missing fields, API interfaces, file names, or model identities.
- Ask the user only for decisions that cannot be resolved by safe research or local inspection.
- Preserve user-approved decisions; propose improvements with pros/cons instead of silently changing them.
- Make changes in small commits; tests and schema validation after each stage.
- Fail closed on data permissions, oracle separation, network access, and cost approvals.
- No clinical diagnosis or real-person profiling.
- Never let synthetic hidden characterization override text-grounded gold.

