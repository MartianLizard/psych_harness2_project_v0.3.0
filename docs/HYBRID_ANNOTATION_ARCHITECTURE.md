# Hybrid evidence-first annotation architecture

## Status

This document describes implemented offline primitives and explicitly separates them from interfaces that still require human or local-model deployment.

## Four annotation targets

1. **Oracle intent**: private deterministic facts about sampled authoring controls, intended dimensions and known metadata conditions. Oracle intent is never Score A gold.
2. **Text-grounded annotation**: claims derived only from candidate-visible text and exactly visible metadata.
3. **Blind reader impression**: independent human or machine interpretation of candidate-visible input only.
4. **Human reference annotation**: independently identifiable human reports, preserved alongside automated and adjudication records.

## Implemented stages

### Stage 1 — deterministic oracle annotation

`annotation_pipeline.py` exports private JSONL records to `oracle/annotations.jsonl`. Records contain intended profile dimensions, metadata condition, true metadata, transformation audit and known longitudinal structure. They are never copied into `candidate/tasks/`.

### Stage 2 — local semantic model interface

`model_adapters.py` defines local-only primary semantic and closed-choice adapters. A deterministic fixture adapter supports reproducible tests. It does not contact a network. Jev, Nimble, Rizzo Flow, Laya, Kev and SemIf remain unresolved and cannot be enabled until exact local identities and implementations are supplied.

### Stage 3 — independent verification

`annotation_pipeline.py` provides deterministic evidence-span/offset/ontology verification. The independent verifier does not accept oracle records or hidden intent. Model-semantic verification remains behind the separate local adapter interface.

### Stage 4 — confidence-aware aggregation

`annotation_aggregation.py` preserves individual records and reports source disagreements, low-confidence sources and unsupported claims. It does not generate consensus or treat model confidence as calibrated.

### Stage 5 — review and audit

The review queue has source-disagreement, low-confidence, unsupported-claim, ambiguity, unseen-case and random audit-sample reasons. Human and adjudication records remain distinguishable and append-only.

## Provenance

Every hybrid annotation record contains:

- annotation ID and task ID;
- target and source type;
- source/schema/model/rule versions;
- input text hash;
- timestamp;
- raw output;
- validation status/errors and ontology validity;
- uncertainty/calibration status;
- prompt/rule/model provenance;
- reviewed and verified flags.

## Weak supervision

Snorkel is not a dependency. The default remains individual provenance-preserving records. Probabilistic weak supervision is only warranted after at least three independent labeling-function types and at least 20 sufficiently covered tasks; the current implementation reports but does not aggregate this viability.

## Human assignment and adjudication CLI

Assignments persist in the annotation database. Export is restricted to pending assignments for the requested annotator; submissions are checked against the dedicated human annotation schema and task text before persistence, then mark the assignment complete.

```bash
psychbench annotate assign runs/demo-001 --database annotations.sqlite --annotators human-a human-b
psychbench annotate export runs/demo-001 --database annotations.sqlite --annotator-id human-a --out exports/human-a.json
psychbench annotate submit-assignment <assignment_id> submissions/human-a.json --database annotations.sqlite
```

For disagreements, create and export a candidate-visible adjudication task. Source claims are presented by index without annotator identity. Submit the edited `record_template` from the export; adjudicated claims, rationale and completion state are persisted separately from the source annotations.

```bash
psychbench annotate adjudicate <task_id> --source-annotations <annotation_id_1> <annotation_id_2> --adjudicator expert-a --database annotations.sqlite
psychbench annotate adjudication-export <adjudication_task_id> --database annotations.sqlite --out exports/adjudication.json
psychbench annotate adjudication-submit <adjudication_task_id> exports/adjudication-record.json --database annotations.sqlite
```

## Run a primary local annotation batch

Start a llama.cpp server yourself on loopback. The project never downloads a model or starts a server automatically. The batch command reads only `candidate/tasks/*.json`, writes append-only machine annotations and provenance to the supplied SQLite database, and records per-task failures/retries. A batch with failures writes its report and exits nonzero.

```bash
psychbench annotate machine-run runs/demo-001 \
  --database annotations.sqlite \
  --endpoint http://127.0.0.1:8080 \
  --model-id your-local-model-id \
  --model-version local-v1 \
  --retries 1 \
  --out reports/primary-batch.json

psychbench annotate machine-batch-status <batch_run_id> --database annotations.sqlite
```

Model-reported confidence is retained as uncalibrated. The annotation run and batch run IDs are included in the report; machine annotation records reference the annotation run ID.

A separate verifier batch uses the latest persisted machine primary annotation for each task, never a human/adjudicated record. Its `model_id` must differ from the primary model’s ID.

```bash
psychbench verify run runs/demo-001 \
  --database annotations.sqlite \
  --endpoint http://127.0.0.1:8080 \
  --model-id independent-verifier-id \
  --model-version local-v1 \
  --retries 1 \
  --out reports/verifier-batch.json

psychbench verify status <batch_run_id> --database annotations.sqlite
psychbench verify export <batch_run_id> --database annotations.sqlite --out reports/verifier-results.json
```

## Propose labels with a typed decision model

The model screens 13 labels, picks the sentence that shows a label best and says how it is stated. Code copies the quote and applies fixed rules. Results are proposals or review items, never gold. Question wording and thresholds in `data/decision_questions.yaml` are unreviewed drafts.

```bash
psychbench annotate decision-run runs/demo-001 --database annotations.sqlite \
  --model exact-ollama-name:tag --out reports/decisions.json
```

Gemini Decision 2 is locked by default. It needs `gemini_synthetic_decisions_enabled: true` in `configs/safety.yaml`, `GEMINI_API_KEY`, and `--provider gemini --allow-cloud --max-tasks N`. It sends the texts of one validated synthetic run to Google and may cost money.

To compare a local model with human labels, place the files listed in `data/goemotions_mapping.yaml` or `data/reference_mappings.yaml` in `data/external/<dataset>/` and choose one with `--dataset`. Tune on `dev`, enter the suggested thresholds under `per_model`, then report on `test` once.

```bash
psychbench decision-evaluate --split dev --mode screen_only --model exact-ollama-name:tag --out reports/dev.json
```

### Several models with verification

```
text -> label search (optional) -> primary model -> clear? done
                                        | uncertain, near a threshold, or inferred state
                                        v
                               blind second model -> same answer and quote? done
                                        | one proposes and they differ
                                        v
                                    verifier -> accept / reject / other label / human
```

- `configs/decision_pipeline.yaml` names the models. All are local, each role needs a different model, and nothing is downloaded.
- The second model sees only the text and the questions. The verifier sees the claim, quote, definition and related labels, but no scores.
- Fixed rules decide. Scores are never averaged, and contradictions go to a human.
- Two models count as independent only when their base models are known and different.
- Label search only chooses which labels to ask. Labels left out are reported as `not_screened`, never as "no". If the search fails or finds nothing similar, all labels are asked. It is off by default because 13 labels fit in one request.
- Every step is appended to `decision_events`, which refuses updates and deletions. Human decisions are linked to the machine decision and never replace it.
- Calibrated scores are stored next to raw scores and do not affect the rules.

```bash
psychbench decision models
psychbench annotate decision-run runs/demo-001 --cascade --database annotations.sqlite --out reports/cascade.json
psychbench decision disagreements --database annotations.sqlite
psychbench decision reviews --database annotations.sqlite
psychbench decision adjudicate <event_id> --database annotations.sqlite --adjudicator judge-1 --decision reject --rationale "No support in the text"
psychbench decision retrieval-benchmark --embedding-model bge-m3 --split dev --out reports/retrieval.json
psychbench decision-evaluate --split dev --architecture cascade --sample 300 --out reports/cascade-dev.json
psychbench decision compare reports/single-dev.json reports/cascade-dev.json
```

## Held-out confidence calibration

`calibration-fit` takes separate calibration and evaluation record files. Each record requires a stable `sample_id`, boolean `correct` and `abstained`, and a confidence probability (a null confidence is permitted only for abstained samples). It rejects duplicate IDs and calibration/evaluation overlap, fits only on calibration data, and persists both datasets, hashed sample IDs, fit parameters, split IDs and calibrated/uncalibrated held-out metrics in the annotation SQLite database. Choose `sample_id` at the independent resampling unit (for example, person or task) so correlated claims do not cross splits.

```bash
psychbench calibration-fit calibration.json evaluation.json \
  --database annotations.sqlite \
  --model-id local-model-id --model-version local-v1 \
  --method isotonic_regression \
  --calibration-split-id calibration-v1 \
  --evaluation-split-id evaluation-v1 \
  --out reports/calibration-v1.json

psychbench calibration-status <calibration_run_id> --database annotations.sqlite
```

## Optional local embedding retrieval

`claim-evaluate` defaults to deterministic fixture embeddings. To use actual embeddings, supply an already-running loopback OpenAI-compatible `/v1/embeddings` endpoint, the exact local model ID/revision, and optionally a local SQLite cache. The adapter blocks redirects and proxies, validates response dimensions, and never downloads a model. Cosine retrieval remains a candidate-generation signal, not semantic verification or a validated semantic score.

```bash
psychbench claim-evaluate predictions.json --reference human.json \
  --threshold 0.78 \
  --embedding-endpoint http://127.0.0.1:8080 \
  --embedding-model-id your-local-embedding-model \
  --embedding-model-revision exact-checkpoint-revision \
  --embedding-cache cache/embeddings.sqlite \
  --out reports/claim-matching.json
```

## Real local llama.cpp test

Start a llama.cpp server yourself on loopback. The project never downloads a model or starts a server automatically.

```bash
PSYCHBENCH_LLAMA_ENDPOINT=http://127.0.0.1:8080 \
PSYCHBENCH_LLAMA_MODEL_ID=your-local-model-id \
PSYCHBENCH_LLAMA_MODEL_VERSION=local \
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_local_model_integration.py -m integration

PYTHONPATH=src .venv/bin/python -m psychbench.cli local-model-test \
  --endpoint http://127.0.0.1:8080 --model-id your-local-model-id --out report.json
```

## Not yet implemented

- A real local llama.cpp server must be started externally; the repository does not download or start it.
- A human annotation UI, study-grade training/calibration, and a manually reviewed human pilot.
- Robust scheduling, QA and recovery around the JSON assignment/submission/adjudication CLI primitives.
- Complete pipeline precision/recall, calibration and abstention studies.
- A manually checked human pilot.
- A hosted or paid model integration.
