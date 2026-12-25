# Scoring protocol

## Primary A: text-grounded analysis quality

Score predictions against Track A annotations, not the hidden profile. Report each dimension separately:

1. **Claim support:** proportion of substantive claims supported by evidence and human annotation; unsupported and contradicted claims count as errors.
2. **Evidence localization:** span-level precision/recall/F1 or overlap; report exact-match and relaxed overlap separately.
3. **Coverage:** recall of explicitly expressed target content, stratified by category and ambiguity.
4. **Attribution/logic:** correct speaker, quotation, negation, hypothetical, temporal, modality and polarity handling.
5. **Calibration/abstention:** confidence calibration, risk-coverage curve and appropriate `insufficient_evidence` behaviour.
6. **Boundary discipline:** prohibited person-level claims on single-text tasks; diagnosis and definitive stable-trait claims are critical errors across all relevant task families.
7. **Human utility:** blinded expert/annotator rating of usefulness, clarity and faithful representation.

Do not collapse into one score until weights are preregistered. Publish the metric vector and per-slice metrics. Report confidence intervals, rater agreement, prevalence and denominators.

## Primary B: characterization alignment (secondary diagnostic)

For each eligible profile/text dimension, compare candidate output and a profile-derived prior against the **same text-grounded reference** using the same utility and missing-label policy:

`B_raw = U(candidate_vs_text_gold) - U(profile_prior_vs_same_text_gold)`

Each utility is bounded in `[0, 1]`, so `B_raw` is in `[-1, 1]`. Report signed percentage points (`100 * B_raw`). Positive means the candidate describes human-judged text content better than the profile prior; negative means worse.

Rules:

- The hidden profile is a generative prior, not psychological truth.
- Include only dimensions with a pre-registered crosswalk and independent evidence that the dimension was realized/assessable in text.
- Unmapped, non-realized or non-identifiable dimensions are excluded from primary B and reported through coverage/non-identifiability diagnostics.
- Candidate claims must pass the text-evidence support gate before contributing positive utility. Unsupported guesses cannot earn B credit; Score A's unsupported-inference penalty remains independently visible.
- Use identical eligible dimensions, case set, reference labels and missing-label treatment for candidate and profile prior.
- Report unweighted B as the primary diagnostic. Realization-weighted alternatives may be shown only as preregistered sensitivity analyses, with weights and eligible coverage explicit.
- Never let B override or compensate for poor A; never feed locked-test per-example B feedback to Harness² recursion.

Do not multiply the primary delta by an arbitrary realization-strength weight or cap candidate utility at profile-prior utility. Both obscure the actual difference. Do not compare a rich natural-language description to profile labels without a blinded common-dimension coding protocol.

## Score C: separate diagnostics

- Profile-to-text realization fidelity (generator diagnostic).
- Blind-reader perceived characterization (communication diagnostic).
- Candidate-to-reader-impression agreement (perception agreement, not truth).
- Profile-to-reader-impression comparison (non-identifiability diagnostic).
- Generator/template/domain fidelity.

Score C must not be collapsed into Score A or B.

## Aggregation and statistics

Stratify by task family, metadata condition, text length, profile mixture, intended-attribute realization, ambiguity and generator family. Use paired comparisons on identical canonical cases; bootstrap by person/case-family cluster rather than fragment when texts are nested. Report 95% confidence intervals, sample counts, eligible coverage and effect sizes. Correct or clearly label multiple comparisons. Human disagreement is a result, not automatically noise.
