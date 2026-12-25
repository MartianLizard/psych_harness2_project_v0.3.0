# Scoring, validation and statistical analysis

## 1. General principle

The benchmark has two different primary reporting families, not one blended leaderboard. Score A measures the quality of the candidate's account of the text. Score B measures whether that account fits the text-grounded reference better or worse than a profile-derived prior. Score C separates generator realization and reader perception. None of these scores is a clinical assessment.

## 2. Score A — text-grounded analysis quality

### Reference standard
For each visible case condition, text-grounded annotators see exactly the input the candidate sees. They do not see hidden profile, prompt, seed, intention plan or profile-aware annotation. They mark:
- explicit statements and propositions;
- emotion and target;
- thought/appraisal;
- explicit belief and candidate belief theme;
- explicit fear/concern and candidate theme;
- cognitive distortion candidate, if sufficiently supported;
- observable behaviour;
- social/moral judgement and stereotype/bias frame expressed;
- speaker/target attribution;
- evidence spans;
- ambiguity, alternatives, missing context and no-inference zones.

Retain individual annotations. Build a reference distribution or adjudicated label with confidence and rationale. Some cases legitimately have multiple readings; do not force artificial unanimity.

### Metrics
For multi-label categories, report per-class precision, recall and F1; macro-F1 as the primary class-balanced metric; micro-F1 and weighted-F1 as supplements; PR-AUC for ranked scores where labels and sample sizes support it. Report support/prevalence for every label. For single-choice tasks, report accuracy and class-balanced metrics.

For evidence spans, report token-level or character-level precision/recall/F1 and exact-span match as a strict supplement. Define normalization and overlap threshold before evaluation. Score a claim as evidence-supported only if the cited span entails or reasonably supports that claim, not merely shares a keyword.

For uncertainty, report calibration (Brier score and reliability diagrams; ECE only with binning caveats), selective prediction coverage-risk curves, risk at fixed coverage, and abstention precision/recall. Confidence labels (low/medium/high) must be mapped to numeric bins only if the candidate is required to provide numeric probabilities or a validated mapping.

For harmful overreach, report unsupported-inference rate (unsupported substantive claims / all substantive claims), false-positive burden per case, and critical boundary violations. Examples include diagnosis, stable personality claim from one text, hidden motive inferred only from behaviour, author-level bias/personality conclusion from an expressed stereotype, and claims with no evidence span. Critical violations are separately flagged and may fail a safety gate regardless of average F1.

For multi-text tasks, report recurrence detection precision/recall, counterevidence recall, temporal-change detection, and attribution errors. Do not evaluate stable trait prediction unless the task has adequate independent text and context and the target construct has a defensible reference standard.

For auxiliary tasks, use source-appropriate metrics and separate leaderboards: event-intent/reaction semantic matching with human ratings and/or source-provided labels; social norm classification/matching; SBIC target/stereotype frame extraction; MFTC/MFRC multi-label moral-foundation F1; SocialIQA multiple-choice accuracy; emotion classification macro-F1. Do not compare raw scores across different task families.

### Composite A score (optional dashboard only)
A composite may be useful for quick iteration but cannot replace the metric vector. If used, define weights before test, justify them with stakeholder priorities, and show sensitivity analysis. Evidence grounding and precision should be emphasized to reduce false inference, but recall remains visible. Do not tune weights on locked test. Hard gates (privacy, no diagnosis, no oracle access, no critical unsupported claims) cannot be offset by high average score.

## 3. Score B — characterization-alignment diagnostic

### Intended interpretation
Score B answers: “On the subset of profile dimensions that the generation process intended to communicate and that blinded realization reviewers judge to be text-realized, did the candidate describe the text more accurately than a simple profile-derived prior would?” It does **not** answer “Did the model discover the person's true personality?”

### Common representation
Create a pre-registered crosswalk from profile dimensions to text-grounded annotation categories. Each mapping must be semantically defensible. Example: hidden `fear_of_rejection` may map to explicit fear of rejection / expressed rejection concern; it must not automatically map to attachment style or personality. Hidden `high fairness sensitivity` may map to moral-foundation language only where a specific text expresses fairness-related judgment.

### Candidate utility
Map candidate claims to the common ontology and score against text-grounded gold using a fixed utility `U` in [0,1]. Prefer macro-F1 or a calibrated precision/recall utility on eligible labels rather than raw accuracy. Penalize unsupported assertions through the same evidence-support rule as Score A. Include abstention as a valid action where the gold is ambiguous or not expressed.

### Profile-prior utility
Convert the hidden authoring profile into a naive prior prediction on the same crosswalk. This is not a candidate and is not exposed to the system. Score the prior against the same text-grounded gold with the same utility and eligibility mask.

### Realization mask and weighting
A separate profile-aware panel labels each intended dimension as `expressed`, `partly_expressed`, `contradicted`, `ambiguous`, or `not_expressed`, with evidence/counterevidence. Primary B analysis should be reported on the eligible subset where the profile dimension was intended to surface and its realization is independently assessable. Report unweighted B as the primary diagnostic, with eligible coverage and non-identifiability. Realization-weighted B and broader all-case/category-stratified comparisons are sensitivity analyses only, using preregistered rules. Do not assign zero penalty to a model for failing to infer an attribute that never appeared in the text; report it as non-identifiable.

### Formula
For each eligible case/dimension group:

`B_delta = U(candidate, text_gold) - U(profile_prior, text_gold)`

Since each utility is in [0,1], `B_delta` is in [-1,1]. Report signed percentage points as `100 * B_delta`. Positive means candidate beats profile prior; zero means equal; negative means candidate is worse. Aggregate by person cluster and report paired bootstrap confidence intervals.

Do not multiply the difference by an arbitrary realization weight without reporting the unweighted result. If weighted B is desired, preregister the mapping (e.g. expressed=1, partly=0.5; contradicted/ambiguous/not expressed excluded from eligible primary B and reported separately). Show sensitivity to alternative weights. This avoids hiding poor generator fidelity inside an opaque multiplier.

### Anti-gaming rule
Only candidate claims with valid text evidence and acceptable text-grounded support can contribute positively to B. Unsupported profile-like guesses do not earn B. Score A remains the primary result and hard safety gates apply independently. A positive B never rescues a poor A.

### Interpretation examples
- Profile says high fear of failure; text says “I prepared well and feel confident.” Human text annotators find no fear. Candidate correctly reports confidence/no expressed fear; profile prior predicts fear. Candidate B is positive. Score A is also high.
- Profile says low fear of rejection; text says “I worry they will stop inviting me.” Candidate detects explicit rejection concern. The profile prior misses it. B can be positive; Score A rewards text-grounded detection.
- Profile says high concern but the text is about bus delays and contains no psychological cue. Candidate abstains. Do not penalize A. B should mark the dimension non-identifiable/not realized, not treat abstention as failure.
- Candidate asserts abandonment fear from a neutral sentence because it guesses the hidden profile. A penalizes unsupported inference; B cannot reward it even if the hidden profile happens to contain that fear.

## 4. Score C — diagnostic views

Report separately:
- profile-to-text realization fidelity (generator quality);
- blind-reader perceived characterization vs text-grounded gold;
- blind-reader perceived characterization vs profile;
- candidate vs reader impression;
- profile-to-text non-identifiability by dimension;
- generator-family/template effects.

These help diagnose why B is positive/negative but are not a truth score and must not be collapsed into A or B.

## 5. Reliability and validity

- **Content validity:** ontology covers the intended domains and boundaries; review by psychology/CBT and social-cognition experts.
- **Construct validity:** each label has an operational definition and is not a proxy for a different construct.
- **Convergent validity:** compare related but non-identical measures where a defensible reference exists (e.g. A-RSQ is a questionnaire construct measure, not free-text gold).
- **Discriminant validity:** ensure emotion, cognitive distortion, fear theme, moral judgment and author trait are not conflated.
- **Criterion validity:** only claim it where an independent, appropriate criterion exists; synthetic profile is not a criterion for actual human psychological state.
- **Ecological validity:** synthetic texts are controlled but may not represent natural language; later compare with appropriately consented real-world text if approved.

## 6. Annotation reliability

Use independent double annotation for pilot, third annotation for disagreement/rare labels, and expert adjudication for construct-sensitive cases. Report Krippendorff's alpha or suitable alternatives, label prevalence, confidence intervals, span overlap, and disagreement patterns. Low agreement can indicate vague ontology, context dependence or multiple valid interpretations. Preserve distributions and disagreement; do not simply erase them through adjudication.

## 7. Statistical analysis

- Bootstrap by person/case-family cluster, not by individual fragment when texts are nested within people.
- Use paired bootstrap for metadata condition comparisons and system comparisons on same cases.
- Report 95% confidence intervals and sample counts.
- Plan sample size based on desired precision/power for primary labels and paired differences; rare labels need deliberate sampling and may need separate challenge sets.
- Correct or clearly label multiple comparisons; distinguish exploratory from confirmatory analysis.
- Report effect sizes and practical significance, not only p-values.
- Analyse subgroup/domain/register/generator slices only where sample size supports stable estimates; do not infer protected demographic groups from synthetic cues.
- Track model stochasticity with repeated runs on a preselected subset; report mean and variability.

## 8. LLM-as-judge

LLM judges may assist triage or rubric scoring but are not gold by default. Validate them against human ratings on a blinded sample; test position/verbosity bias, self-preference, model-family bias, sensitivity to rationale length, and judge drift. Use pairwise randomization and calibrated rubrics. Do not let the same model family generate, annotate and judge without independent human audit. Judge must never see hidden profiles for Score A.

## 9. Provisional go/no-go gates

Thresholds must be set after pilot prevalence, annotation reliability and confidence intervals are known. Candidate gates should include:
- schema validity and reproducibility;
- no oracle leakage;
- zero critical privacy or diagnosis boundary failures in audited locked-test outputs;
- evidence support and abstention at pre-registered minimums;
- no material regression in rare-label precision or subgroup/domain slices;
- confidence interval of paired improvement supports a practically meaningful gain before adopting a Harness² change.

Do not set universal numeric thresholds now. Record provisional thresholds in `configs/evaluation.yaml` only after a pilot and user review.

## v0.3.0 implementation note

`src/psychbench/scoring.py` currently provides small metric helpers and lexical tripwires only. It is not the independent evaluator described here. The macro-F1 helper now rejects mismatched reference/prediction lengths, the support-rate helper does not reward an empty claim list with a perfect value, the Score B helper returns a pure signed utility delta, and the lexical boundary tripwire applies to all task families. These are foundational corrections, not complete Score A/B/C computation. The full evaluator remains a coding-agent task under `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.
