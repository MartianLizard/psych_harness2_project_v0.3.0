# Decision register

This file distinguishes user-approved decisions, working design decisions, provisional defaults, and unresolved questions. Update it with dated rationale whenever a decision changes.

## User-approved / binding

| ID | Decision | Rationale | Consequence |
|---|---|---|---|
| D-001 | English-only initial release | User explicitly narrowed initial work to English. | Exclude multilingual data from initial benchmark; design schemas language-extensible. |
| D-002 | Research-only; training/evaluation only | User selected research and `training_only`. | No public endpoint, real-person operational profiling, or consequential use. |
| D-003 | Include social/moral/bias datasets (ATOMIC, Social Chemistry, SBIC, MFTC/MFRC, Event2Mind, SocialIQA, etc.) | User explicitly corrected earlier exclusion. | Keep auxiliary task families and benchmark adapters, not just core fear datasets. |
| D-004 | Synthetic database of fictional people with hidden randomized profiles | User wants profiles sampled before texts, candidate blind to profile. | Separate oracle and visible data; include single and multi-text cases. |
| D-005 | Primary score based on texts | User wants classifier judged primarily on actual texts. | Blinded text-grounded human gold is Score A. Profile never defines text meaning. |
| D-006 | Separate score comparing output to intended characterization | User wants reward/neutral/penalty based on whether classifier description is closer to text than intended profile. | Score B is secondary, signed and bounded; see scoring spec. |
| D-007 | Metadata sometimes withheld | User wants metadata not always required. | Paired metadata conditions with controlled ablations. |
| D-008 | Use Google's open-source Harness² | Exact repo verified as `google-research/harness2`. | Build companion benchmark + version-pinned custom integration; do not claim plugin support. |
| D-009 | No spending without verification/approval | User explicitly requested cost checks. | No cloud provisioning, model API calls, or paid dataset acquisition. |
| D-010 | Fine-tuning not the starting assumption | User previously asked to skip model fine-tuning and benchmark iterative goals. | First establish benchmark and compare zero/few-shot/harness variants. |

## Working design decisions (change only with rationale)

| ID | Working decision | Rationale | Revisit when |
|---|---|---|---|
| W-001 | Two separate annotation tracks plus optional blind-reader track | Prevents profile leakage into text interpretation. | Pilot shows panel design is infeasible or unreliable. |
| W-002 | Score A and B never merged into one leaderboard scalar | Different estimands; prevents hidden profile match from masking poor textual grounding. | Never merge for scientific reporting; a UI may show a dashboard summary only. |
| W-003 | Profile-alignment B compares candidate vs profile-prior utility against text-grounded gold | Gives a signed “better/equal/worse than intended profile prior” comparison. | Pilot validates a better calibrated formulation. |
| W-004 | Auxiliary social tasks separately scored | Social norms, moral foundations, stereotype frames and event commonsense are not psychological trait labels. | Specific cross-task hypothesis justifies a carefully defined mapping. |
| W-005 | Harness² recursion receives no gold labels or hidden oracle | Upstream method uses behavioral contrast; oracle access would enable reward hacking/leakage. | No exception for locked evaluation. |
| W-006 | Synthetic generator is controlled and multi-generator | Avoids single-template lexical shortcuts and generator-specific overfit. | Pilot indicates a more efficient generator design. |
| W-007 | Holdouts grouped by person, parent source, scenario, template and generator | Prevents near-duplicate leakage and tests generalization. | Split design is revised after power/coverage analysis. |

## Provisional, not approved

- Profile dimension distributions and number of fictional people/texts.
- Specific personality framework (Big Five vs simpler authoring dimensions).
- Number of annotators, exact inter-rater thresholds and adjudication rules.
- Score weights and numerical acceptance thresholds.
- Model choices and training hyperparameters.
- Whether to implement native Harness² benchmark support by upstream fork or external adapter.
- Whether Vertex AI or another provider is used for model-backed Harness² runs.

## Unresolved user questions

1. What exact products/models do “Leia” and “JEV” refer to (full names, versions, links/API docs)?
2. Should the first pilot use only locally generated synthetic examples and deterministic mock candidates, or may a small model API pilot be approved later after cost disclosure?
3. Preferred annotation language remains English for the initial release; are you willing to use trained non-clinical annotators for explicit text labels plus a CBT/psychology expert for construct-sensitive adjudication?
4. Is Azure intended only for later fine-tuning, or should the project stay fully local unless a specific bottleneck requires cloud compute?
5. What scale is desired for the first human-reviewed pilot? Do not assume a large dataset before annotation cost is estimated.


## v0.3.0 implementation decisions approved by the user (2026-12-25)

The user approved the technical solution comparison and authorized implementation. These choices are now the working implementation defaults:

| ID | Decision | Implementation consequence |
|---|---|---|
| I-001 | Completed generation runs are immutable and published atomically | New output path only; temp staging and atomic rename; no overwrite flag |
| I-002 | Generation, candidate and evaluation records have separate contracts | Candidate export uses a strict allowlist schema; private linkage remains in oracle |
| I-003 | Candidate IDs are opaque and task-scoped | Per-run secret HMAC key; task-specific text aliases; key and mappings in oracle only |
| I-004 | Private data uses two separate local relational stores | `private/generation.sqlite` and `oracle/oracle.sqlite`; candidate receives JSON task file only |
| I-005 | Metadata conditions transform one canonical case | Deterministic paired transformations with true/visible values and audit only in oracle |
| I-006 | Candidate execution is one task per fresh isolated session | Rootless Podman starter; one read-only task file, fresh writable output, no network/private mounts |
| I-007 | Profile authoring and text annotation vocabularies remain distinct | `profile_ontology.yaml`, `ontology.yaml` and explicit provisional crosswalk |
| I-008 | JSON Schema remains the canonical cross-language contract | Python performs additional referential, offset and security invariants |
| I-009 | Prediction claims are atomic and evidence-grounded | Structured evidence spans, Unicode code-point offsets, numeric confidence and attribution/scope fields |
| I-010 | Score B is a pure signed utility delta | No helper-level capping; evidence support is applied by the future evaluator before utility calculation |
| I-011 | Lexical safety checks are warning tripwires only | Apply across task families; semantic review remains necessary |
| I-012 | Local-only safety configuration is loaded and fails closed | Generator refuses configurations that enable cloud, model calls, network or oracle access |

These implementation choices do not authorize any API calls, paid usage, cloud provisioning, dataset downloads, fine-tuning or real-person data collection. See `IMPLEMENTATION_STATUS.md` for features not yet implemented and `CODING_AGENT_IMPLEMENTATION_BRIEF.md` for remaining work.

## Working implementation decisions added after v0.3.0 audit

| ID | Decision | Rationale | Consequence |
|---|---|---|---|
| I-013 | Keep the deterministic smoke generator as the default; add backends as separate offline contracts | Preserves functioning v0.3.0 behavior and prevents smoke labels from being promoted to research gold | Curated and structural backends are deterministic fixtures, not validated human-simulation implementations |
| I-014 | Crosswalk mappings remain `score_b_eligible: false` regardless of local schema validity | Schema resolution is necessary but insufficient for construct equivalence or research eligibility | Score B remains unavailable until independent realization evidence and preregistration exist |
| I-015 | Prediction freeze and split primitives are not independent evaluation or trusted process boundaries | Local JSON/SQLite tooling is insufficient for evaluator isolation and locked-test security | Missing predictions and unknown IDs are visible; locked-test and evaluator separation remain pending |
| I-016 | Hybrid annotations use append-only source records and never force consensus | Preserves deterministic, machine, verifier, human and adjudication disagreement as research evidence | Automated output is not a human reference or oracle gold until independently validated |
| I-017 | Oracle-derived annotations are private realization/intent records only | Oracle knowledge establishes generation intent and metadata, not text-grounded meaning | They cannot enter candidate-visible tasks or Score A reference gold |
| I-018 | Model-confidence values are not calibrated without pilot calibration | Confidence can represent uncalibrated model uncertainty, but not probability | Calibration status is recorded explicitly and must be false by default |
| I-019 | Jev, Nimble, Rizzo Flow, Laya, Kev and SemIf remain unresolved optional local integrations | No exact local identities or APIs were established in the repository | They are disabled and cannot be enabled without exact operator-supplied model IDs/implementations |
| I-020 | Ollama decision models are reached only through `ollama_decisions.py`, with an exact operator-supplied model name | A loopback Ollama server can forward cloud models, so a loopback address alone does not keep text local | Remote, missing or unverifiable models are refused before text is sent; the named placeholders in I-019 stay disabled |
| I-021 | Gemini Decision 2 is an optional second provider for synthetic texts only | User decision on 2026-12-26: support both, swappable | Exception to the local-only rule. Off in `configs/safety.yaml`; each run also needs `--allow-cloud`, `--max-tasks`, a key and a validated run. No real call has been made or approved. Real people's texts are not sent |
| I-022 | Human labels come from public datasets, starting with GoEmotions | User decision on 2026-12-26 | Files are fetched by hand into git-ignored `data/external/`, checked by SHA-256 and used only with local models. `third_party_dataset_download_enabled` stays false: project code never downloads |
| I-023 | No mandatory concept bottleneck; labels are decided by several local models with verification | User specification on 2026-12-26 | Similarity only selects candidates, scores are never averaged, contradictions go to a human. A stage stays only if it helps on held-out human labels |
| I-024 | Decision history is append-only | User specification on 2026-12-26 | Corrections and human decisions are new linked records in `decision_events`; the database refuses updates and deletions |
