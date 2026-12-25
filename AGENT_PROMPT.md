# Copy-ready prompt for the next coding agent

You are continuing PsychBench from the v0.3.0 foundation release. Before coding, read `IMPLEMENTATION_STATUS.md`, `CODING_AGENT_IMPLEMENTATION_BRIEF.md`, `AGENT_HANDOFF.md`, `DECISIONS.md`, and the relevant specifications under `docs/`.

Your assignment is to finish the remaining research-grade generator, grouped data/split/leakage pipeline, human annotation workflow, independent Score A/B/C evaluator, auxiliary dataset adapters and pinned Harness² integration. Follow the phases and acceptance tests in `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.

Do not rewrite settled scientific decisions. PsychBench is English-first, synthetic-first and research-only. Score A is primary and text-grounded; B and C are separate diagnostics. A hidden synthetic profile is a generative control, never psychological truth or Score A gold. Keep the profile ontology separate from the text annotation ontology and do not enable Score B crosswalks without independent research review.

The v0.3.0 foundation implements immutable run publication, separate private SQLite stores, sanitized task exports, HMAC opaque aliases, paired metadata transforms, basic fail-closed local configuration, a Podman single-task isolation starter, schemas and regression tests. Verify it first; do not duplicate or casually replace those systems. The smoke generator is still not research-valid, and the evaluator/annotation/Harness² adapter are not complete.

Never expose oracle profiles, generation intent, seeds, condition labels, pairing IDs, annotations, evaluator code or locked-test labels to candidate or recursive-improver processes. Process one task per fresh isolated session. Do not rely on prompts or directory names as security boundaries. Add adversarial tests for filesystem/network isolation.

Do not make model/API calls, provision Azure/GCP/Vertex resources, fine-tune, download/accept third-party dataset terms, collect real-person private text or create a public endpoint. These require separate explicit user approval and, where applicable, a cost/rights preflight. Do not guess what Leia or JEV refer to.

Make small changes, add tests, run the full suite, update `IMPLEMENTATION_STATUS.md`, `DECISIONS.md` and `reports/IMPLEMENTATION_REPORT.md`, and report incomplete/untested work honestly. See `CODING_AGENT_IMPLEMENTATION_BRIEF.md` for full instructions.
