# Metadata ablation protocol

Use paired cases. Randomize condition order and keep the underlying text identical across conditions.

1. **Text only:** no metadata beyond task ID needed for protocol.
2. **Minimal:** only message order/time or conversation linkage where relevant.
3. **Relevant context:** scenario/time/context fields that a real analyst could legitimately receive.
4. **Missing/noisy:** selected metadata removed or corrupted under a predeclared mechanism.
5. **Misleading:** controlled incorrect metadata only where ethically and scientifically justified; clearly mark in oracle and debrief evaluators after run.

No condition may reveal hidden profile, generator prompt, intended labels, or identity keys. Track exact fields shown to every candidate. Evaluate paired changes in A, calibration, unsupported inferences, and metadata reliance. Include metadata-only baseline. Do not assume metadata is beneficial; irrelevant metadata can induce overconfident narratives.
