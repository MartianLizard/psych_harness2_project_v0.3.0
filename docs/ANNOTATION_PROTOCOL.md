# Human annotation protocol

## 1. Purpose

Human annotation establishes what the text communicates under a defined visibility condition. It does not reveal the fictional author's true inner state. Separate annotation tracks prevent hidden-profile information from contaminating text interpretation.

## 2. Roles and qualifications

- **Text annotators:** trained annotators comfortable with careful text interpretation. They need not diagnose or act as therapists. For cognitive distortion/core-belief labels, provide expert-designed definitions and escalation/adjudication by a CBT/psychology-qualified reviewer.
- **Profile-realization reviewers:** separate reviewers trained to compare a text with the authoring profile and intent, while recording evidence and counterevidence.
- **Blind reader panel:** independent readers who describe the characterization they perceive from candidate-visible input.
- **Adjudicator:** resolves procedural errors and documents unresolved ambiguity; should not force consensus where multiple readings are defensible.

Use at least two independent text annotators for the pilot; add a third for disagreement/rare labels. Final counts depend on power and budget. Keep panels separate and access-controlled.

## 3. Text-grounded annotation view

Annotators receive only:
- text(s) in the task;
- metadata visible to the candidate under that condition;
- annotation manual and schema;
- anonymous case key with no profile linkage.

They must not receive:
- hidden profile or trait values;
- generator prompt, seed or intention plan;
- profile-realization annotations;
- reader impressions;
- model predictions;
- locked-test split secrets.

## 4. Required annotation fields

For each candidate claim:
- `category` and `subtype`;
- `content` (neutral wording, no diagnostic label unless task taxonomy explicitly requires a thought-pattern label);
- `evidence_spans` with exact offsets or exact text excerpts and text ID;
- `support_level`: `explicit`, `strongly_implied`, `weak_or_ambiguous`, `unsupported`;
- `speaker_id` / `target_id` / `attribution_status`;
- `temporal_scope`: `current`, `past`, `future`, `habitual_claim`, `hypothetical`, `unclear`;
- `modality`: certainty/possibility/conditional/negation;
- `alternative_interpretations`;
- `confidence` and rationale;
- `cannot_conclude` items where useful.

Case-level fields:
- task family;
- context sufficiency;
- overall ambiguity;
- whether any inference is justified;
- whether metadata materially changes interpretation;
- critical boundary risks;
- annotator confidence.

## 5. Boundary and edge-case rules

- **Negation:** “I am not afraid they will leave” is not a positive fear label; preserve negation.
- **Hypothetical:** “If I failed, I'd be devastated” is conditional, not necessarily current fear.
- **Quotation/reported speech:** attribute to quoted speaker, not narrator.
- **Sarcasm/irony:** annotate literal and pragmatic reading only where context supports it; otherwise mark ambiguous.
- **Fiction/role-play:** do not assume first-person narrator is author.
- **Third-person content:** classify the described person's emotion/action, not the writer's.
- **Moral judgement:** label the judgement expressed, not the writer's enduring moral identity.
- **Stereotype:** label implied target/stereotype in text, not stable author prejudice.
- **Behaviour:** describe action; do not infer motive from action alone.
- **Multiple labels:** allow several when independently supported.
- **No evidence:** abstention/no label is correct when no sufficient support exists.
- **Contradiction:** preserve both sides and note context/time rather than forcing one.
- **Context metadata:** use only what is shown; do not imagine missing conversational turns.

## 6. Profile-realization track

A separate panel receives profile and generation intent only after the text exists. For each intended profile dimension, label:
- `expressed`;
- `partly_expressed`;
- `contradicted`;
- `ambiguous`;
- `not_expressed`;
- `not_assessable`.

Record exact evidence, counterevidence, strength, whether expression is direct or subtle, and whether a blind reader could reasonably identify it. Do not retroactively alter text-grounded annotations based on the profile.

## 7. Reader-impression track

Blind readers see only candidate-visible input. Ask them to describe expressed concerns, communication style and possible themes, including confidence and evidence. Avoid forced personality inventories. This track estimates what the text communicates to a reader; it is not psychological ground truth.

## 8. Reliability and adjudication

- Run calibration rounds with examples and discussion.
- Independently annotate before discussion.
- Track agreement per label, prevalence and uncertainty; use Krippendorff's alpha or an appropriate statistic for the data type, plus span overlap for evidence.
- Examine prevalence effects; a low alpha on rare labels may be unstable, so report raw agreement and confidence intervals as supplements.
- Categorize disagreements: taxonomy ambiguity, span boundary, speaker attribution, context dependence, missing context, true multi-interpretation, annotator error.
- Adjudicate procedural mistakes; retain genuine ambiguity as distributions or multiple acceptable interpretations.
- Monitor drift and insert repeated calibration items.

## 9. Annotator wellbeing and fairness

Some SBIC/social-bias content may be offensive. Provide content warnings, opt-out, breaks, support contacts, fair compensation, and avoid unnecessary exposure. Do not ask annotators to disclose personal psychological experiences. Minimize personal data and use pseudonymous annotator IDs.
