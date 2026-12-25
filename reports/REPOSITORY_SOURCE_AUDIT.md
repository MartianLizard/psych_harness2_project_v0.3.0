# Repository Source Audit — PsychBench v0.3.0 + Offline Pipeline Additions

**Audit date:** 2026-12-25  
**Audited branch:** `main` (commits `d673e78`, `d7ba016`)  
**Working tree:** clean  
**Test result:** 125 passed, 1 skipped (optional real-server integration)  
**Schema check:** 20 JSON schemas valid, 9 YAML files parsed, local-only config enforced  
**Compilation:** `compileall` and shell syntax checks pass

---

## 1. Source inventory (non-cache, non-egg-info)

### Configuration
| File | Status | Notes |
|---|---|---|
| `configs/generation.yaml` | Implemented | Fail-closed, `deterministic_smoke_test` mode only |
| `configs/evaluation.yaml` | Implemented | Score A/B/C families, thresholds pending pilot |
| `configs/safety.yaml` | Implemented | All safety gates fail closed |

### Data definitions
| File | Status | Notes |
|---|---|---|
| `data/profile_ontology.yaml` | Provisional | Synthetic authoring controls, not validated constructs |
| `data/ontology.yaml` | Draft | Text-grounded annotation vocabulary |
| `data/ontology_crosswalk.yaml` | Provisional/unreviewed | All mappings `score_b_eligible: false` |
| `data/task_families.yaml` | Draft | single_text, longitudinal, auxiliary_social |
| `data/annotation_guidelines.md` | Draft | Pointer to `docs/ANNOTATION_PROTOCOL.md` |
| `data/dataset_registry.yaml` | Unverified | Candidate register only, no downloads authorized |
| `data/SPLITS.md` | Draft | Split documentation |

### Source modules (`src/psychbench/`)
| Module | Status | Covered by tests? |
|---|---|---|
| `__init__.py` | Implemented | Version `0.3.0` |
| `config.py` | Implemented | `test_config.py` |
| `generator.py` | Implemented (smoke fixture) | `test_generator.py` |
| `generation_backends.py` | Implemented (fixture families) | `test_generation_backends.py` |
| `validation.py` | Implemented | `test_prediction_validation.py`, `test_pipeline.py` |
| `pipeline.py` | Implemented | `test_pipeline.py` |
| `scoring.py` | Implemented (helpers only) | `test_scoring.py` |
| `evaluator.py` | Implemented (Score A fixture) | `test_evaluator.py` |
| `pipeline_evaluation.py` | Implemented | `test_pipeline_evaluation.py` |
| `annotation_database.py` | Implemented (migrations 1-5) | `test_annotation_database.py` |
| `annotation_pipeline.py` | Implemented | `test_annotation_pipeline.py` |
| `annotation_runs.py` | Implemented | `test_annotation_runs.py` |
| `annotation_aggregation.py` | Implemented | `test_annotation_aggregation.py` |
| `annotation_database.py` (migration 5) | Implemented | `test_case_graph.py`, `test_identity_vault.py` |
| `calibration.py` | Implemented | `test_calibration.py` |
| `calibration_fitting.py` | Implemented | `test_calibration_fitting.py` |
| `calibration_workflow.py` | Implemented | `test_calibration_workflow.py` |
| `local_model.py` | Implemented | `test_local_model.py` |
| `local_embeddings.py` | Implemented | `test_local_embeddings.py` |
| `semantic_matching.py` | Implemented | `test_semantic_matching.py` |
| `reliability.py` | Implemented | `test_reliability.py` |
| `splits.py` | Implemented | `test_splits.py` |
| `model_adapters.py` | Implemented (contracts + fixture) | `test_model_adapters.py` |
| `cli.py` | Implemented | `test_annotation_cli.py` |
| `case_graph.py` | Implemented | `test_case_graph.py` |
| `identity_vault.py` | Implemented | `test_identity_vault.py` |

### CLI commands (`psychbench.cli:main`)
| Command | Status | Notes |
|---|---|---|
| `generate` | Implemented | Immutable atomic publication |
| `validate` | Implemented | Run integrity + candidate schema |
| `smoke-test` | Implemented | Reports `scored: false` |
| `validate-ontologies` | Implemented | Ontology/crosswalk validation |
| `make-person-split` | Implemented | Person-held-out manifest |
| `make-grouped-split` | Implemented | Grouped manifest (person/scene/template/etc.) |
| `leakage-audit` | Implemented | Candidate export negative audit |
| `freeze-predictions` | Implemented | Prediction freeze against tasks |
| `generation-spec` | Implemented | Stage contracts + profile effects |
| `score-a` | Implemented | Fixture evaluator, no profile access |
| `annotate assign` | Implemented | Duplicate-safe assignment creation |
| `annotate export` | Implemented | Annotator-scoped pending assignment export |
| `annotate submit` | Implemented | Schema-validated annotation persistence |
| `annotate submit-assignment` | Implemented | Validated submission + assignment completion |
| `annotate validate` | Implemented | Annotation vs task offset/quote check |
| `annotate status` | Implemented | Task annotation status |
| `annotate assignments` | Implemented | Assignment listing |
| `annotate complete-assignment` | Implemented | Mark assignment complete |
| `annotate adjudicate` | Implemented | Persisted adjudication task creation |
| `annotate adjudication-status` | Implemented | Adjudication task listing |
| `annotate adjudication-export` | Implemented | Blind candidate-visible adjudication export |
| `annotate adjudication-submit` | Implemented | Schema-validated adjudication persistence |
| `annotate machine-run` | Implemented | Primary local llama.cpp batch |
| `annotate machine-batch-status` | Implemented | Batch status inspection |
| `annotate export-results` | Implemented | Annotation export |
| `reliability-report` | Implemented | Inter-annotator reliability metrics |
| `calibration-report` | Implemented | Held-out calibration/abstention metrics |
| `calibration-fit` | Implemented | Persisted split-linked calibration fit |
| `calibration-status` | Implemented | Calibration run provenance |
| `pipeline-evaluate` | Implemented | Claim/evidence/attribution/negation-temporal reports |
| `local-model-test` | Implemented (optional) | Skipped without server config |
| `verify run/status/export` | Implemented | Separate-model verifier batches |
| `claim-evaluate` | Implemented | Strict/semantic/hybrid claim matching |

### Scripts
| File | Status | Notes |
|---|---|---|
| `scripts/verify_repo.py` | Implemented | Schema/YAML/config/run validation |
| `scripts/run_candidate_isolated.sh` | Implemented (starter) | Podman rootless isolation, not adversarially tested |
| `scripts/run_local_demo.sh` | Implemented | Local demo runner |

### Tests (`tests/`)
| File | Status |
|---|---|
| 36 test modules | All passing (125 passed, 1 skipped) |

### Schemas (`schemas/`)
| File | Status |
|---|---|
| 20 JSON schemas | All valid Draft 2020-12 |

### Documentation
| File | Status |
|---|---|
| `AGENT_HANDOFF.md` | Authoritative project context |
| `AGENT_PROMPT.md` | Agent instructions |
| `CODING_AGENT_IMPLEMENTATION_BRIEF.md` | Detailed engineering assignment |
| `DECISIONS.md` | User-approved and working decisions |
| `IMPLEMENTATION_STATUS.md` | Authoritative implemented/not-implemented inventory |
| `IMPLEMENTATION_REPORT.md` | **STALE** — reports 118 tests, actual is 125 |
| `NEXT_AGENT_TASK.md` | **STALE** — priority order partially completed |
| `docs/*.md` | Design specifications, not proof of implementation |

---

## 2. Files requested but not present

The following four files were requested for this audit but do not exist in the repository:

| File | Expected purpose | Action |
|---|---|---|
| `IMPLEMENTATION_ROADMAP.md` | Prioritized implementation roadmap | Not present; to be created from `CODING_AGENT_IMPLEMENTATION_BRIEF.md` milestones |
| `agent-instructions/README.md` | Agent operating instructions | Directory `agent-instructions/` does not exist; to be created |
| `docs/ARCHITECTURE_INTERACTION_AND_CBM.md` | Interaction/case-based architecture doc | Not present; to be created |
| `reports/REPOSITORY_SOURCE_AUDIT.md` | Source audit report | This file (being created) |

---

## 3. Current capability vs. CODING_AGENT_IMPLEMENTATION_BRIEF.md milestones

| Milestone | Claimed in brief | Actual state | Gap |
|---|---|---|---|
| A.1 Generation stages | Separate testable components | `generation_backends.py` has stage contracts; `generator.py` smoke fixture not wired to backends | Wire backends into generator |
| A.2 Two ontologies | Separate profile/text vocabularies | Both exist; crosswalk validation in `pipeline.py` | None — implemented |
| A.3 Profile-dimension effects | Documented effects per dimension | `declared_profile_effects()` exists; smoke generator effects incomplete | Complete effects implementation |
| A.4 Multiple generator families | Smoke + curated + structural | Two fixture backends exist in `generation_backends.py` but not wired into `generator.py` | Wire into generator |
| A.5 Sampling design | Stratified quotas, counterfactuals | Not implemented | Implement |
| A.6 Longitudinal independence | Variation, dedup, lineage | Not implemented | Implement |
| A.7 Metadata conditions | Basic transforms + review | Basic transforms in `generator.py`; needs preregistration | Extend + review |
| B.1 Grouped split design | 5 strategies + locked test | `splits.py` has person-held-out + stubs for others | Complete scenario/template/generator strategies |
| B.2 Leakage audit | Machine-checkable controls | `pipeline.leakage_audit()` basic; needs positive/negative fixtures | Extend audit |
| C.1 Three annotation tracks | Text-grounded / profile-realization / blind-reader | Schemas exist; CLI JSON workflow exists | No UI; no study-grade scheduler |
| C.2 Annotation allocation | Balanced incomplete-block | `annotation_database.create_assignment` exists; no scheduler | Implement scheduler |
| C.3 Annotation format/offsets | Zero-based half-open Unicode offsets | Validated in `validation.py` and `pipeline.py` | None — implemented |
| C.4 Annotation tooling | Versioned manual/JSON workflow | CLI import/export/validation exists | None — implemented |
| C.5 Reliability and pilot quality | Krippendorff, span, prevalence, drift | `reliability.py` has metrics; no CLI report | Implement reliability-report expansion |
| D.1 Evaluation architecture | Separate candidate/evaluator processes | `evaluator.py` exists; no separate process enforcement | Architectural boundary documented only |
| D.2 Structured validation | Schema + task binding + offsets | `validation.validate_prediction_for_task()` | None — implemented |
| D.3 Claim matching | Deterministic + semantic + verifier | `semantic_matching.py` exists; semantic verifier not implemented | Implement semantic verifier |
| D.4 Score A metric vector | Full metric vector | `evaluator.py` has macro-F1, span, boundary; needs PR-AUC, reliability diagram | Expand metrics |
| D.5 Safety policy | Lexical tripwires + human review | `scoring.py` has lexical tripwire | None — implemented |
| E.1 Score B | Signed utility delta | `scoring.score_b_delta()` helper only | Implement full evaluator integration |
| E.2 Score C | Separate diagnostics | Not implemented | Implement |
| E.3 Statistics | Bootstrap CI, paired comparisons | `reliability.py` has bootstrap; no persisted CLI reporting | Expand |
| F.1 Auxiliary dataset adapters | 7 adapters | `data/dataset_registry.yaml` is a candidate register only | Implement adapters after rights review |
| G.1 Harness² integration | Pinned commit + compatibility report | `harness2_components/` drafts; no pinned commit | Inspect upstream + write report |
| 9. Candidate execution | Hardened Podman starter | `scripts/run_candidate_isolated.sh` starter; not adversarially tested | Adversarial tests |
| 10. Baselines/experiments | Model-agnostic adapter interface | `model_adapters.py` abstract contracts | Implement mock candidate + experiment tracking |
| 11. Config/packaging | YAML config, lockfile | `config.py` fail-closed; no lockfile | Add lockfile |
| 12. Release gates | Engineering + pilot + benchmark | Partial — tests pass, no external validation | Define pilot criteria |

---

## 4. Inconsistencies and obsolete assumptions identified

1. **`IMPLEMENTATION_REPORT.md` is stale** — reports "118 passed" but the current suite has 125 tests. The local annotation continuation section was added before the case_graph/identity_vault/local_embeddings/calibration_workflow tests were written.

2. **`NEXT_AGENT_TASK.md` is stale** — its priority order lists "Verify and harden v0.3.0" (done), "Complete staged generator" (partially done — backends exist but not wired), etc. It does not reflect the migration 5 / case_graph / identity_vault / calibration_work / local_embeddings work that was just committed.

3. **`IMPLEMENTATION_STATUS.md` row for "Persistent annotation database"** lists migration 5 tables (people, provenance, cases, interactions) as implemented — this is accurate. The remaining limitation column is accurate.

4. **`docs/FILE_MAP.md`** is mostly accurate but lists "20 JSON Schemas" correctly and the calibration/submission schemas correctly. It could note the case_graph/identity_vault modules.

5. **No inconsistency between code and `DECISIONS.md`** — all binding decisions (D-001 through D-010) are respected by the code. No candidate-visible oracle fields, no public endpoint, no fine-tuning, no cloud provisioning.

6. **No conflict between `case_graph.py`/`identity_vault.py` and existing annotation tables** — migration 5 is additive; existing `annotation_tasks`, `annotations`, etc. are unchanged.

7. **`local_embeddings.py` does not conflict with `local_model.py`** — both are loopback-only; embeddings use a separate `/v1/embeddings` endpoint path.

---

## 5. Missing dependencies

| Dependency | Required for | Status |
|---|---|---|
| `uv.lock` or equivalent lockfile | Reproducible dependency installs (brief §11) | Not present |
| Pinned Harness² commit | Harness² compatibility report (Milestone G) | Not present; upstream not inspected |
| Rights-reviewed auxiliary datasets | Milestone F adapters | `data/dataset_registry.yaml` is unverified; no downloads |
| Real llama.cpp server/GGUF model | Optional integration test (`test_local_model_integration.py`) | Not configured; test skips |
| Podman installation | Adversarial container testing | Not installed in build environment |
| Human pilot annotations | Score A human gold, reliability validation | Not available |

---

## 6. Recommendations for next implementation stage

Following the dependency order in `CODING_AGENT_IMPLEMENTATION_BRIEF.md`:

1. **Wire generation backends into `generator.py`** (Milestone A.4) — curated and structural backends exist but are not invoked by the smoke generator.
2. **Complete grouped split strategies** (Milestone B.1) — person-held-out exists; scenario/template/generator/counterfactual-family need completion.
3. **Extend leakage audit with positive/negative fixtures** (Milestone B.2) — basic audit exists; needs to demonstrate detection of injected leakage.
4. **Expand `reliability-report` CLI** (Milestone C.5) — metrics exist; CLI only reports percent_agreement/fleiss/cohen.
5. **Expand Score A evaluator metrics** (Milestone D.4) — PR-AUC, reliability diagram, calibration curve.
6. **Create missing documentation files** — `IMPLEMENTATION_ROADMAP.md`, `agent-instructions/README.md`, `docs/ARCHITECTURE_INTERACTION_AND_CBM.md` (this audit serves as `reports/REPOSITORY_SOURCE_AUDIT.md`).
