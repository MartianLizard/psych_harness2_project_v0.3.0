# Preliminary Harness² compatibility report

**Checked:** 2026-12-25. **Upstream branch inspected:** `main` via public GitHub web view. **Pinned commit SHA:** not yet recorded; must be recorded before implementation.

## Verified

- Official repository: https://github.com/google-research/harness2
- Paper: https://arxiv.org/abs/2610.14224
- Harness² is recursive harness optimization around fixed model weights, with task-level Propose–Probe–Compose and harnessing-level persistent learning.
- README documents eight editable component categories: system prompt, guardrails, memory, tool guidance, subagents, skills, scripts and plugins.
- README currently documents JobBench, LAB and WorkBuddy-Bench; a generic public custom benchmark plugin API is not documented in that README.
- README documents Linux, Python 3.12 and `uv`; model-backed setup additionally documents Node.js 20+, Google Cloud CLI and model credentials. Vertex AI is the documented default route. The local demo can run without model credentials.
- Model-backed runs incur API costs. The README warns executor web access can be unrestricted and Codex can run with sandbox disabled; network restrictions must be reviewed before evaluation.
- `harness2/core/tree.py` describes a shared `c1..c8` component tree read/validate/write/diff layer parameterized by `SurfaceSpec`. It validates editable paths, skill frontmatter, subagent files, scripts and optional plugins/hooks. This means project-authored component content must be materialized into the exact upstream surface layout and pass its validator; a flat collection of Markdown files is not automatically a valid Harness² harness.

## Not yet verified

- Exact current upstream commit SHA.
- Exact per-framework `SurfaceSpec` path names, always-on files, size caps and optional hooks schema for the selected executor.
- Exact public API or internal extension point for arbitrary custom benchmarks.
- Whether a separate task wrapper can call the runner without a fork, and the exact executor input/output contract.
- Exact benchmark task/judge/result object schemas for a custom task family.

## Implementation requirement

Before claiming native integration, clone the official repository, pin SHA, inspect the `SurfaceSpec` declarations and benchmark/task execution code, then produce a compatibility test. If no custom benchmark API exists, choose between an external task wrapper and a minimal fork. Keep the evaluator outside Harness² candidate and improver access.

## Sources

- https://github.com/google-research/harness2
- https://github.com/google-research/harness2/blob/main/docs/SETUP.md
- https://github.com/google-research/harness2/blob/main/harness2/core/tree.py
- https://arxiv.org/abs/2610.14224
