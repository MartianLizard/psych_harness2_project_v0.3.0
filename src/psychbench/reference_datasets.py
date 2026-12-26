"""Evaluate label decisions against a public human-labelled dataset.

Only local files with a known checksum are read; nothing is downloaded. Texts
are real people's posts: they go to a loopback model only, and reports hold
counts and metrics, never texts or source IDs.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from .decision_pipeline import ROOT, RULES_VERSION, QuestionSet, run_decision_pipeline
from .evaluator import _pr_auc
from .local_model import LocalModelError
from .ollama_decisions import OllamaDecisionAdapter

SPLITS = ("dev", "test")
MAX_CONSECUTIVE_FAILURES = 5
LOW_THRESHOLD_RECALL = 0.95


@dataclass(frozen=True)
class ReferenceExample:
    task: dict[str, Any]
    labels: frozenset[str]


@dataclass(frozen=True)
class ReferenceSplit:
    dataset: str
    split: str
    file_sha256: str
    mapping_sha256: str
    label_ids: tuple[str, ...]
    examples: tuple[ReferenceExample, ...]
    excluded_overlap: int


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def load_goemotions(directory: str | Path, split: str, mapping_path: str | Path | None = None) -> ReferenceSplit:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    raw_mapping = Path(mapping_path or ROOT / "data" / "goemotions_mapping.yaml").read_bytes()
    config = yaml.safe_load(raw_mapping)
    names = config["source_labels"]
    mapping = {label: set(sources) for label, sources in config["mapping"].items()}
    if not mapping or any(not sources or not sources <= set(names) for sources in mapping.values()):
        raise ValueError("Mapping refers to unknown dataset labels")

    rows: dict[str, list[tuple[str, set[str], str]]] = {}
    for name in SPLITS:
        expected = config["files"][name]
        path = Path(directory) / expected["name"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Checksum mismatch; not the reviewed dataset file: {path}")
        rows[name] = []
        for number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) != 3 or not fields[0].strip():
                raise ValueError(f"{path.name} line {number} is malformed")
            indices = fields[1].split(",")
            if not all(index.isdecimal() and int(index) < len(names) for index in indices):
                raise ValueError(f"{path.name} line {number} has an unknown label")
            rows[name].append((fields[0], {names[int(index)] for index in indices}, fields[2]))

    selected = rows[split]
    if split == "dev":
        # Tuning must never see a text that is later used for the final test.
        test_texts = {_normalized(text) for text, _, _ in rows["test"]}
        selected = [row for row in selected if _normalized(row[0]) not in test_texts]
    examples = []
    for text, sources, source_id in selected:
        digest = hashlib.sha256(f"goemotions:{split}:{source_id}".encode("utf-8")).hexdigest()[:32]
        examples.append(ReferenceExample(
            task={
                "schema_version": "1.0", "task_id": f"task_{digest}", "task_type": "single_text", "language": "en",
                "texts": [{"text_id": f"text_{digest}", "text": text}], "visible_metadata": {},
                "instruction": "Analyze only the supplied text.",
            },
            labels=frozenset(label for label, wanted in mapping.items() if wanted & sources),
        ))
    return ReferenceSplit(
        dataset=config["dataset"], split=split, file_sha256=config["files"][split]["sha256"],
        mapping_sha256=hashlib.sha256(raw_mapping).hexdigest(), label_ids=tuple(mapping),
        examples=tuple(examples), excluded_overlap=len(rows[split]) - len(selected),
    )


def _rates(predicted: Sequence[bool], actual: Sequence[bool]) -> dict[str, float | None]:
    """Undefined values stay null, so they cannot be mistaken for a measured zero."""
    hits = sum(p and a for p, a in zip(predicted, actual, strict=True))
    positives, found = sum(actual), sum(predicted)
    return {
        "precision": hits / found if found else None,
        "recall": hits / positives if positives else None,
        "f1": 2 * hits / (positives + found) if positives else None,
    }


def _mean(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None


def suggest_thresholds(scores: dict[str, list[float | None]], actual: dict[str, list[bool]]) -> dict[str, float] | None:
    """One shared pair per model: best mean F1, and a low cut that keeps 95% of positives."""
    labels = [label for label in scores if any(actual[label])]
    if not labels:
        return None
    grid = [step / 100 for step in range(1, 100)]

    def mean_f1(cut: float) -> float:
        return _mean([_rates([s is not None and s >= cut for s in scores[label]], actual[label])["f1"] for label in labels]) or 0.0

    high = max(grid, key=mean_f1)
    positives = [score for label in labels for score, true in zip(scores[label], actual[label]) if true]
    kept = [cut for cut in grid if cut <= high and
            sum(s is not None and s >= cut for s in positives) >= LOW_THRESHOLD_RECALL * len(positives)]
    return {"low": max(kept, default=0.0), "high": high}


def evaluate_reference(
    reference: ReferenceSplit,
    adapter: OllamaDecisionAdapter,
    questions: QuestionSet,
    *,
    mode: str = "full",
    sample: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    if not isinstance(adapter, OllamaDecisionAdapter):
        raise PermissionError("Reference datasets hold real people's texts and may only go to a local Ollama model")
    labels = questions.select(set(reference.label_ids))
    if len(labels) != len(reference.label_ids):
        raise ValueError("The dataset mapping names a label that has no question")
    examples = list(reference.examples)
    if sample is not None:
        if not 1 <= sample <= len(examples):
            raise ValueError(f"sample must be between 1 and {len(examples)}")
        examples = random.Random(seed).sample(examples, sample)
    model = adapter.identify_model()

    names = [label.label_id for label in labels]
    actual = {name: [name in example.labels for example in examples] for name in names}
    scores: dict[str, list[float | None]] = {name: [] for name in names}
    outcomes: dict[str, list[str]] = {name: [] for name in names}
    failures = consecutive = 0
    for example in examples:
        try:
            result = run_decision_pipeline(example.task, adapter, questions, mode=mode, labels=labels)
            if result["model"] not in (None, model):
                raise ValueError("The installed model changed during the evaluation")
            rows = {row["label_id"]: row for row in result["labels"]}
            consecutive = 0
        except LocalModelError as exc:
            rows = {}
            failures += 1
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                raise ConnectionError(f"Stopped after {consecutive} failures in a row; last: {type(exc).__name__}: {exc}") from exc
        for name in names:
            row = rows.get(name, {"screen_score": None, "outcome": "failed"})
            scores[name].append(row["screen_score"])
            outcomes[name].append(row["outcome"])

    per_label = {}
    for name in names:
        predicted = [outcome in {"proposed", "label_only"} for outcome in outcomes[name]]
        has_positives = any(actual[name])
        per_label[name] = {
            "positive_examples": sum(actual[name]),
            "base_rate": sum(actual[name]) / len(examples),
            # Unscored texts rank last, so failures lower the result.
            "pr_auc": _pr_auc([(-1.0 if s is None else s, true) for s, true in zip(scores[name], actual[name])]) if has_positives else None,
            **_rates(predicted, actual[name]),
            "review_share": outcomes[name].count("review") / len(examples),
            "positives_in_review": sum(o == "review" and true for o, true in zip(outcomes[name], actual[name])),
        }
    low, high = questions.thresholds_for(model)
    fitted = f"{model['provider']}:{model['model']}" in questions.model_thresholds
    return {
        "dataset": reference.dataset,
        "split": reference.split,
        "dataset_sha256": reference.file_sha256,
        "mapping_sha256": reference.mapping_sha256,
        "available_examples": len(reference.examples),
        "excluded_test_overlap": reference.excluded_overlap,
        "evaluated_examples": len(examples),
        "seed": seed if sample is not None else None,
        "failures": failures,
        "mode": mode,
        "model": model,
        "rules": RULES_VERSION,
        "questions_sha256": questions.content_sha256,
        "thresholds": {"low": low, "high": high, "source": "per_model" if fitted else "unfitted_placeholder"},
        "per_label": per_label,
        "macro": {key: _mean([per_label[name][key] for name in names]) for key in ("pr_auc", "precision", "recall", "f1", "review_share")},
        # Never computed on the test split.
        "suggested_thresholds": suggest_thresholds(scores, actual) if reference.split == "dev" else None,
        "limitations": [
            "The label mapping is approximate and unreviewed.",
            "Review items count as not predicted in precision, recall and F1.",
            "Not tested: concern themes, calm, and whether the chosen quote is right.",
            "Short, public Reddit comments; models may have seen them in training.",
        ],
    }
