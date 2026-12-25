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
- Persistent annotation SQLite/history storage with migrations.
- Operational assignment and adjudication CLI expansion against the persisted database.
- Complete pipeline precision/recall, calibration and abstention studies.
- A manually checked human pilot.
- A hosted or paid model integration.
