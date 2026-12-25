# Next-agent task — continue from PsychBench v0.3.0 + offline pipeline additions

**Current commit:** `d7ba016` on `main` (person/interaction/case graph, held-out calibration, local embeddings, human assignment workflow)  
**Test result:** 125 passed, 1 skipped (optional real-server integration)  
**Schema check:** 20 JSON schemas valid; 9 YAML files parsed; local-only config enforced

## Read first

1. `IMPLEMENTATION_STATUS.md` — authoritative implemented/not-implemented inventory
2. `IMPLEMENTATION_ROADMAP.md` — prioritized milestone roadmap (A–G, 9–12)
3. `CODING_AGENT_IMPLEMENTATION_BRIEF.md` — detailed ordered engineering assignment + acceptance criteria
4. `AGENT_HANDOFF.md` and `DECISIONS.md` — research goals and approved constraints
5. `reports/REPOSITORY_SOURCE_AUDIT.md` — current repository source audit
6. `docs/ARCHITECTURE_INTERACTION_AND_CBM.md` — interaction/case-based model architecture
7. `agent-instructions/README.md` — agent operating instructions

## First actions

```bash
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_repo.py
bash -n scripts/run_candidate_isolated.sh scripts/run_local_demo.sh
.venv/bin/python -m compileall -q src tests scripts
git diff --check
```

Generate a new run path (never reuse an existing run):

```bash
.venv/bin/python -m psychbench generate --seed 41 --people 5 --texts-per-person 3 --out runs/agent-smoke-001
.venv/bin/python -m psychbench validate runs/agent-smoke-001
```

## Priority order (dependency order)

1. **Verify/harden existing foundation** — tests pass; confirm no regressions from migration 5 / new modules (DONE — 125 passed)
2. **Wire generation backends into `generator.py`** (Milestone A.1/A.4) — curated and structural backends exist in `generation_backends.py` but are not invoked by the smoke generator; keep smoke as default with its warning
3. **Complete grouped split strategies** (Milestone B.1) — person-held-out exists; scenario/template/generator/counterfactual-family need completion using actual generation lineage
4. **Extend leakage audit with positive/negative fixtures** (Milestone B.2) — basic audit exists in `pipeline.py`; needs to demonstrate detection of injected leakage
5. **Expand `reliability-report` CLI** (Milestone C.5) — metrics exist in `reliability.py`; CLI only reports percent_agreement/fleiss/cohen
6. **Expand Score A evaluator metrics** (Milestone D.4) — PR-AUC, reliability diagram, calibration curve, attribution/negation/temporal accuracy
7. **Create missing documentation files** (already done): `IMPLEMENTATION_ROADMAP.md`, `agent-instructions/README.md`, `docs/ARCHITECTURE_INTERACTION_AND_CBM.md`, `reports/REPOSITORY_SOURCE_AUDIT.md`

## Constraints (binding)

- No model API calls, cloud provisioning, dataset downloads, fine-tuning, or public endpoints without separate explicit user approval
- Core benchmark uses synthetic fictional people/text; hidden profiles are generator controls, not Score A gold
- Score A primary; Score B secondary and diagnostic; Score C separate — never merge
- Candidate isolation: one task per session, no oracle/private mounts
- Fail closed on safety settings
- Do not infer Leia/JEV identities; they remain unresolved
- Preserve working components; extend rather than replace
