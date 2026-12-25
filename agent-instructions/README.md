# Agent Instructions — PsychBench

This directory contains operating instructions for coding agents working on PsychBench.

## Read first (in order)

1. `IMPLEMENTATION_STATUS.md` — authoritative implemented/not-implemented inventory
2. `CODING_AGENT_IMPLEMENTATION_BRIEF.md` — detailed ordered engineering assignment + acceptance criteria
3. `DECISIONS.md` — user-approved and working decisions
4. `AGENT_HANDOFF.md` — research goals and approved constraints
5. `IMPLEMENTATION_ROADMAP.md` — prioritized milestone roadmap (A–G, 9–12)
6. Relevant `docs/` specifications

## Binding rules (non-negotiable)

1. **Local-first, offline-only.** No model API calls, paid model calls, cloud provisioning, Azure ML, Vertex AI, fine-tuning, paid dataset acquisition, external dataset downloads, or public endpoints without separate explicit user approval after a written cost/rights preflight.
2. **No real-person profiling.** Core benchmark uses synthetic fictional people and synthetic text. Hidden profiles are generator controls, not psychological truth and not Score A gold.
3. **Score A is primary.** Text-grounded analysis is scored against blinded human annotation. Score B is secondary and diagnostic (signed, bounded). Score C is separate. Never merge A/B/C.
4. **Candidate isolation.** Candidate processes never receive profile values, generator prompts, seeds, intended labels, annotations, private linkage, evaluator code, or locked-test labels. One task per isolated session.
5. **Fail closed.** `configs/safety.yaml` gates are enforced in code, not just YAML. Unsupported security settings fail closed.
6. **No guessed Harness² integration.** `google-research/harness2` is a companion, not a fork. Pin an exact commit SHA before implementing; do not claim native plugin support.
7. **Do not ask the user to repeat settled decisions.** Make safe engineering decisions within the approved design; ask only when a decision cannot be resolved locally.
8. **Small, reviewable changes.** Run tests after each stage. Update `IMPLEMENTATION_STATUS.md` after each milestone. Preserve source data and user files; never overwrite an existing run/oracle/annotation/locked test.
9. **Never describe the smoke generator as a human simulator.** Generated intent is not human gold.

## Required verification before committing

- `.venv/bin/python -m pytest -q` — all tests pass
- `.venv/bin/python scripts/verify_repo.py` — schema/config/run checks pass
- `bash -n scripts/run_candidate_isolated.sh scripts/run_local_demo.sh` — shell syntax
- `.venv/bin/python -m compileall -q src tests scripts` — compilation
- `git diff --check` — no whitespace/newline issues

## Do not create

- `IMPLEMENTATION_ROADMAP.md`, `agent-instructions/README.md`, `docs/ARCHITECTURE_INTERACTION_AND_CBM.md`, `reports/REPOSITORY_SOURCE_AUDIT.md` — these already exist; do not recreate unless the audit reveals a material error.
