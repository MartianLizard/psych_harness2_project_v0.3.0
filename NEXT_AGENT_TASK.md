# Next-agent task — continue from PsychBench v0.3.0 + offline pipeline additions

**Baseline:** the audit-fix commit on `fix/audit-findings` (see `CHANGELOG.md`, Unreleased)
**Test result:** 396 passed, 2 skipped (optional real-server integration)
**Schema check:** 20 JSON schemas valid; 13 YAML files parsed; local-only config enforced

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

## Decision pipeline: next steps

The code for retrieval, several models, verification, history and calibration exists and is tested with simulated servers only. **No real model has run.** In order:

1. On the target machine, install Ollama and the chosen models by hand, then run `psychbench decision models`.
2. Run `decision-evaluate --split dev` for each single model, then for `primary`, `two_models` and `cascade`. Compare them with `psychbench decision compare`.
3. Keep a stage only if it helps on `dev`. Fit thresholds and calibration on `dev`; report on `test` once.
4. Have an expert review `data/decision_questions.yaml` (questions, definitions, examples).
5. Find or make human labels for rejection, failure, competence, safety and quotes; the local public data covers the other nine labels, some only weakly (see `docs/DATASETS_AND_PROVENANCE.md`).

Open: a learned model over several models' scores and fine-tuning (both need more human labels), a comparison with the deterministic and concept-bottleneck baselines, languages other than English, tasks with several texts.

## Priority order (dependency order)

1. **Verify/harden existing foundation** — tests pass; confirm no regressions from migration 5 / new modules (DONE)
2. **Wire ontology validation into generator output** (Milestone A.2) — DONE: `validate_generated_data_against_ontologies()` runs before publishing; negative/positive tests added
3. **Complete profile-dimension effects** (Milestone A.3) — DONE: salience realization probability, self-appraisal, ambivalence, disclosure suppression/hedging and response-style realization implemented probabilistically with full declared effect specs; private `profile_realization` traced in intent records
4. **Complete counterfactual families** (Milestones A.5–A.6, next) — marginal quota sampling and coverage reports are DONE; counterfactual-family generation (configuration is validated but nothing is generated) and longitudinal independence remain
5. **Complete metadata condition auditing** (Milestone A.7) — canonical metadata, perturbation distributions, metadata-only/shuffled controls
6. **Complete grouped split strategies** (Milestone B.1) — person/scenario/template/generator grouping implemented without text overlap; cases spanning partitions are listed as excluded; counterfactual-family grouping remains
7. **Harden leakage audit** (Milestone B.2) — positive/negative fixtures, near-duplicate/split checks, warnings must not report success, machine-readable report
8. **Expand `reliability-report` CLI** (Milestone C.5) — CLI currently only reports percent_agreement/fleiss/cohen
9. **Expand Score A evaluator metrics** (Milestone D.4) — remaining attribution/negation/temporal accuracy, false-positive burden, slice metrics
10. **CI:** `.github/workflows/tests.yml` runs the tests and repository checks on every push and pull request.

## Constraints (binding)

- No model API calls, cloud provisioning, dataset downloads, fine-tuning, or public endpoints without separate explicit user approval
- Core benchmark uses synthetic fictional people/text; hidden profiles are generator controls, not Score A gold
- Score A primary; Score B secondary and diagnostic; Score C separate — never merge
- Candidate isolation: one task per session, no oracle/private mounts
- Fail closed on safety settings
- Do not infer Leia/JEV identities; they remain unresolved
- Preserve working components; extend rather than replace