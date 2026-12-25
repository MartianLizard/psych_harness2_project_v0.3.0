# File map and implementation status

| Path | Purpose | Status |
|---|---|---|
| `AGENT_HANDOFF.md` | Research framing, constraints and rationale | Authoritative project context; design remains broader than code |
| `CODING_AGENT_IMPLEMENTATION_BRIEF.md` | Ordered coding-agent work with acceptance criteria | Current implementation assignment |
| `IMPLEMENTATION_STATUS.md` | Implemented versus incomplete features | Current code-status authority |
| `NEXT_AGENT_TASK.md` | Quick agent entry point | Updated for v0.3.0 |
| `DECISIONS.md` | User-approved and working decisions | Includes v0.3.0 implementation choices |
| `docs/` | Benchmark, generation, scoring, provenance, annotation, governance and Harness² specifications | Design specifications, not proof of implementation |
| `schemas/case.schema.json` | Strict candidate task contract | Implemented and used by candidate export validation |
| `schemas/prediction.schema.json` | Structured candidate prediction | Schema implemented; complete evaluator pending |
| `schemas/annotation.schema.json` | Text-grounded annotation | Draft schema; annotation workflow pending |
| `schemas/realization.schema.json` | Profile-to-text realization track | Draft schema; independent panel workflow pending |
| `schemas/reader_impression.schema.json` | Blind-reader impressions | Draft schema; panel workflow pending |
| `schemas/profile.schema.json` | Oracle-only profile | Draft schema |
| `schemas/scenario.schema.json`, `state.schema.json`, `text.schema.json`, `generation_intent.schema.json` | Canonical generation records | Draft schemas; some generation records stored in SQLite |
| `schemas/metadata_condition.schema.json` | Oracle-only metadata transform audit | Draft schema; runtime audit stored in SQLite |
| `schemas/split_manifest.schema.json` | Grouped split contract | Draft schema; split generator pending |
| `schemas/score_report.schema.json` | Score report envelope | Draft schema; evaluator pending |
| `schemas/experiment.schema.json` | Experiment provenance | Draft schema; full experiment runner pending |
| `src/psychbench/config.py` | YAML loading and local-only fail-closed checks | Implemented for generator startup |
| `src/psychbench/generator.py` | Atomic deterministic smoke generation, private SQLite stores, candidate publisher | Implemented smoke fixture only; not a research-valid generator |
| `src/psychbench/validation.py` | Candidate schema and run-integrity validation | Implemented for v0.3 run format |
| `src/psychbench/scoring.py` | Metric helpers and lexical safety tripwire | Helpers only; not a semantic/production evaluator |
| `src/psychbench/cli.py` | Generate, validate and smoke-test commands | Implemented; no scored evaluator command |
| `scripts/run_candidate_isolated.sh` | Per-task rootless Podman isolation starter | Implemented starter; adversarial testing and orchestration pending |
| `scripts/verify_repo.py` | Repository/schema/config checks | Must be extended as implementation grows |
| `data/profile_ontology.yaml` | Synthetic authoring controls | Provisional |
| `data/ontology.yaml` | Text-grounded annotation vocabulary | Draft |
| `data/ontology_crosswalk.yaml` | Explicit mappings between profile and text ontology | Provisional; all Score B mappings disabled |
| `harness2_components/` | Project-authored component drafts | Must map to a pinned upstream revision |
| `adapters/harness2/` | Candidate contract and security/integration notes | Contract and isolation starter; no working Harness² adapter |
| `configs/` | Generation/evaluation/safety YAML | Loaded; only core safety and generation conditions are enforced |
| `tests/` | Regression and smoke tests | 25 tests at v0.3.0; broader security/research tests pending |

## Important gaps not falsely represented as complete

- Research-valid human-simulation generator and multiple vetted generator families.
- True stratified quotas and full counterfactual design.
- Scientifically validated metadata perturbation distributions.
- Human annotation assignment UI/workflow, calibration, adjudication and reliability.
- Grouped splits, deduplication and full leakage-audit pipeline.
- Claim-level semantic matching and complete Score A/B/C evaluator.
- Auxiliary dataset adapters and source-rights verification.
- Candidate result collection, evaluator isolation and adversarial security certification.
- Pinned Harness² integration and model baseline experiments.

The detailed implementation plan and acceptance criteria are in `CODING_AGENT_IMPLEMENTATION_BRIEF.md`.
