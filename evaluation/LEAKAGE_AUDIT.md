# Leakage and contamination audit

Required controls before any benchmark claim:

- **Profile leakage:** scan visible text/metadata for profile IDs, profile wording, prompt fragments, distinctive templates, and explicit trait names.
- **Artifact-only baseline:** predict labels from generator/model/template metadata without text. Performance above chance indicates shortcut risk.
- **Metadata-only baseline:** quantify what metadata reveals. Compare with text-only and text+metadata paired conditions.
- **Text-shuffle control:** shuffle texts across profiles/persons; longitudinal signal should collapse where identity linkage matters.
- **Matched counterfactuals:** same or near-same text paired with different hidden profiles; same profile with varied wording/scenarios.
- **Split isolation:** hold out generator family, prompt/template family, scenario family, and profile combinations. Deduplicate near-identical texts across splits.
- **Human review:** blind reviewers inspect random samples and suspiciously high-scoring cases.
- **Network and filesystem isolation:** candidate cannot read `oracle/`, locked labels, evaluator code/keys, or external benchmark answer sources.

Keep an audit report with version, sample size, false-positive/negative examples, and remediation. A failed audit blocks release.
