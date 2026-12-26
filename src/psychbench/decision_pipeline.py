"""Evidence-first label decisions with a swappable typed decision model.

Code splits the text into sentences. The model screens each label, picks the
sentence that shows it best and says how it is stated. Code then copies the quote
and applies fixed rules. The result is a proposal or a review item, never gold.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .annotation_pipeline import deterministic_verify_annotation
from .decision_models import (
    ContentBlockedError,
    DecisionQuestion,
    InputTooLargeError,
    TypedDecisionAdapter,
)
from .local_model import ModelUnavailableError
from .validation import validate_prediction_for_task

ROOT = Path(__file__).resolve().parents[2]
RULES_VERSION = "decision-rules-1"
MODES = ("full", "screen_only")
# Sorts after s001, s002, ... because one provider orders options alphabetically.
NO_SENTENCE = "unsupported"
MAX_SENTENCES = 254

EPISTEMIC_CATEGORIES = ("observable_behavior", "contextual_interpretation", "inferred_psychological_state")

STATUS_CRITERIA = {
    "denied": "The text says that this is absent or not the case.",
    "hypothetical": "It is only imagined, conditional or a possibility that is being considered.",
    "other_person": "It belongs to someone other than the narrator, or is quoted or reported from someone else.",
    "stated": "The narrator expresses it as their own, now, in the past or repeatedly.",
    "unclear": "It cannot be decided from the text, for example because of irony or missing context.",
}

_BOUNDARY = re.compile(r"""[.!?\u2026]+["'\u201d\u2019)\]]*(?=\s)|\n+""")
_ABBREVIATION = re.compile(r"(?:^|[\s(\"'])(?:mr|mrs|ms|dr|prof|st|vs|e\.g|i\.e|[A-Z])\.$", re.IGNORECASE)
_INITIAL_I = re.compile(r"(?:^|\s)I\.$")


class UnsupportedTaskError(ValueError):
    """The task type is outside version 1 of the pipeline."""


@dataclass(frozen=True)
class LabelQuestion:
    dimension: str
    label: str
    claim: str
    question: str
    yes: str
    no: str
    definition: str
    epistemic_category: str
    positive_examples: tuple[str, ...]
    negative_examples: tuple[str, ...]
    related: tuple[str, ...]
    exclusive_with: tuple[str, ...]

    @property
    def label_id(self) -> str:
        return f"{self.dimension}.{self.label}"

    @property
    def parent(self) -> str:
        """The ontology has two levels: the dimension is the parent."""
        return self.dimension


@dataclass(frozen=True)
class QuestionSet:
    version: str
    status: str
    ontology_version: str
    labels: tuple[LabelQuestion, ...]
    default_thresholds: tuple[float, float]
    model_thresholds: Mapping[str, tuple[float, float]]
    content_sha256: str

    def thresholds_for(self, model: Mapping[str, Any]) -> tuple[float, float]:
        return self.model_thresholds.get(f"{model['provider']}:{model['model']}", self.default_thresholds)

    def select(self, label_ids: set[str]) -> tuple[LabelQuestion, ...]:
        return tuple(label for label in self.labels if label.label_id in label_ids)


def _thresholds(value: Any) -> tuple[float, float]:
    if not isinstance(value, dict) or set(value) != {"low", "high"}:
        raise ValueError("Thresholds must contain exactly low and high")
    low, high = value["low"], value["high"]
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in (low, high)) or not 0 <= low <= high <= 1:
        raise ValueError("Thresholds must satisfy 0 <= low <= high <= 1")
    return float(low), float(high)


def load_question_set(path: str | Path | None = None, ontology_path: str | Path | None = None) -> QuestionSet:
    raw = Path(path or ROOT / "data" / "decision_questions.yaml").read_bytes()
    data = yaml.safe_load(raw)
    ontology = yaml.safe_load(Path(ontology_path or ROOT / "data" / "ontology.yaml").read_text(encoding="utf-8"))
    if str(data["ontology_version"]) != str(ontology["version"]):
        raise ValueError("Decision questions were written for a different ontology version")
    text_fields = {"dimension", "label", "claim", "question", "yes", "no", "definition", "epistemic_category"}
    list_fields = {"positive_examples", "negative_examples", "related", "exclusive_with"}
    labels = []
    for entry in data["labels"]:
        if not isinstance(entry, dict) or set(entry) != text_fields | list_fields:
            raise ValueError(f"Each label needs exactly these fields: {sorted(text_fields | list_fields)}")
        values = [entry[key] for key in text_fields] + [item for key in list_fields for item in entry[key]]
        if not all(isinstance(entry[key], list) for key in list_fields) or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError("Label fields must hold non-empty texts")
        if entry["epistemic_category"] not in EPISTEMIC_CATEGORIES:
            raise ValueError(f"epistemic_category must be one of {EPISTEMIC_CATEGORIES}")
        if entry["label"] not in ontology["dimensions"].get(entry["dimension"], []):
            raise ValueError(f"Label is not in the text ontology: {entry['dimension']}.{entry['label']}")
        labels.append(LabelQuestion(**{key: tuple(value) if key in list_fields else value for key, value in entry.items()}))
    if not labels or len({label.label_id for label in labels}) != len(labels):
        raise ValueError("Labels must be present and unique")
    known = {label.label_id for label in labels}
    for label in labels:
        if not set(label.related) | set(label.exclusive_with) <= known - {label.label_id}:
            raise ValueError(f"{label.label_id} refers to an unknown label")
    return QuestionSet(
        version=str(data["version"]),
        status=str(data["status"]),
        ontology_version=str(data["ontology_version"]),
        labels=tuple(labels),
        default_thresholds=_thresholds(data["thresholds"]["default"]),
        model_thresholds={key: _thresholds(value) for key, value in (data["thresholds"].get("per_model") or {}).items()},
        content_sha256=hashlib.sha256(raw).hexdigest(),
    )


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return exact, ordered, non-overlapping spans that cover all visible text."""
    spans: list[tuple[int, int]] = []

    def add(start: int, end: int) -> None:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))

    start = 0
    for match in _BOUNDARY.finditer(text):
        if "\n" not in match.group():
            before = text[start:match.end()]
            following = text[match.end():].lstrip()
            if following[:1].islower():
                continue
            if _ABBREVIATION.search(before) and not _INITIAL_I.search(before):
                continue
        add(start, match.end())
        start = match.end()
    add(start, len(text))
    return spans


def decide(screen: float, thresholds: tuple[float, float], located: str | None = None, status: str | None = None) -> tuple[str, str]:
    """Apply the fixed rules; returns (outcome, reason)."""
    low, high = thresholds
    if screen < low:
        return "no_label", "below_low_threshold"
    if screen < high:
        return "review", "uncertain"
    if located == NO_SENTENCE:
        return "review", "no_evidence"
    if status == "denied":
        return "no_label", "denied"
    if status in {"hypothetical", "other_person", "unclear"}:
        return "review", status
    if located is None or status != "stated":
        raise ValueError("A proposal requires a located sentence and a status")
    return "proposed", "stated"


def require_single_text(task: Mapping[str, Any]) -> None:
    if task.get("task_type") != "single_text" or len(task.get("texts", [])) != 1:
        raise UnsupportedTaskError("The decision pipeline supports only tasks with a single text")


def _question_id(label: LabelQuestion) -> str:
    return f"{label.dimension}__{label.label}"


def _common(label: LabelQuestion, questions: QuestionSet) -> dict[str, str]:
    return {"question_id": _question_id(label), "label_id": label.label_id, "ontology_version": questions.ontology_version}


def build_prediction(task: Mapping[str, Any], questions: QuestionSet, rows: Any) -> dict[str, Any]:
    """Turn proposed rows into claims with exact quotes, and check them."""
    rows = {row["label_id"]: row for row in rows}
    text_id, text = task["texts"][0]["text_id"], task["texts"][0]["text"]
    claims = []
    for label in questions.select({key for key, row in rows.items() if row["outcome"] == "proposed"}):
        row = rows[label.label_id]
        start, end = row["evidence"]["start"], row["evidence"]["end"]
        claims.append({
            "category": label.dimension,
            "subcategory": label.label,
            "claim": label.claim,
            "claim_type": "inferred",
            "evidence_spans": [{"text_id": text_id, "start": start, "end": end, "quote": text[start:end]}],
            "confidence": row["screen_score"],
        })
    reviews = [row for row in rows.values() if row["outcome"] == "review"]
    prediction = {
        "schema_version": "1.0",
        "task_id": task["task_id"],
        "claims": claims,
        "overall_uncertainty": "insufficient_evidence" if not claims else "high" if reviews else "medium",
        "cannot_conclude": [f"Human review needed for {row['label_id']}: {row['reason']}" for row in reviews],
    }
    validate_prediction_for_task(prediction, task)
    verification = deterministic_verify_annotation(task, {"task_id": task["task_id"], "source": "decision_model", "raw_output": prediction})
    if verification["validation"]["status"] != "valid":
        raise ValueError(f"Pipeline produced an invalid claim: {verification['validation']['errors']}")
    return prediction


def run_decision_pipeline(
    task: dict[str, Any],
    adapter: TypedDecisionAdapter,
    questions: QuestionSet,
    *,
    mode: str = "full",
    labels: tuple[LabelQuestion, ...] | None = None,
) -> dict[str, Any]:
    """Decide every label for one text, or raise. Server errors are never a 'no'."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    require_single_text(task)
    labels = questions.labels if labels is None else labels
    text = task["texts"][0]["text"]
    spans = split_sentences(text)
    options = {f"s{index:03d}": span for index, span in enumerate(spans, 1)}
    rows = {
        label.label_id: {"label_id": label.label_id, "outcome": None, "reason": None, "screen_score": None, "located": None, "evidence": None, "status": None}
        for label in labels
    }
    rounds: list[dict[str, Any]] = []

    def close(selected: Any, outcome: str, reason: str) -> None:
        for label in selected:
            rows[label.label_id].update(outcome=outcome, reason=reason)

    def ask(selected: list[LabelQuestion], build: Any) -> dict[str, dict[str, Any]] | None:
        """One round. Returns None when the input itself could not be judged."""
        try:
            result = adapter.evaluate(task, [build(label) for label in selected])
        except InputTooLargeError:
            close(selected, "review", "input_too_long")
            return None
        except ContentBlockedError:
            close(selected, "review", "blocked_by_provider")
            return None
        if rounds and result["model"] != rounds[0]["model"]:
            raise ModelUnavailableError("The model changed between pipeline rounds")
        rounds.append(result)
        return {answer["label_id"]: answer for answer in result["answers"]}

    screened = ask(list(labels), lambda label: DecisionQuestion(
        type="noul", instructions=label.question, criteria={"true": label.yes, "false": label.no}, **_common(label, questions),
    ))
    thresholds = questions.thresholds_for(rounds[0]["model"]) if rounds else None
    pending: list[LabelQuestion] = []
    for label in labels if screened is not None else ():
        row = rows[label.label_id]
        row["screen_score"] = screened[label.label_id]["yes_score"]
        if row["screen_score"] < thresholds[1]:
            row["outcome"], row["reason"] = decide(row["screen_score"], thresholds)
        elif mode == "screen_only":
            row["outcome"], row["reason"] = "label_only", "screen_only"
        else:
            pending.append(label)

    if pending and len(spans) > MAX_SENTENCES:
        close(pending, "review", "input_too_long")
        pending = []
    if pending:
        criteria = {key: text[start:end] for key, (start, end) in options.items()}
        criteria[NO_SENTENCE] = "None of the sentences shows this."
        located = ask(pending, lambda label: DecisionQuestion(
            type="choice", instructions=f"Which sentence shows this best? {label.claim}", criteria=criteria, **_common(label, questions),
        ))
        remaining = []
        for label in pending if located is not None else ():
            row = rows[label.label_id]
            row["located"] = located[label.label_id]["choice"]
            if row["located"] == NO_SENTENCE:
                row["outcome"], row["reason"] = decide(row["screen_score"], thresholds, NO_SENTENCE)
            else:
                row["evidence"] = dict(zip(("start", "end"), options[row["located"]]))
                remaining.append(label)
        pending = remaining
    if pending:
        def status_question(label: LabelQuestion) -> DecisionQuestion:
            start, end = options[rows[label.label_id]["located"]]
            quote = json.dumps(text[start:end], ensure_ascii=False)
            return DecisionQuestion(
                type="choice",
                instructions=f"Consider this statement: {label.claim} Judge the sentence {quote} in its context. How is it presented?",
                criteria=STATUS_CRITERIA,
                **_common(label, questions),
            )
        checked = ask(pending, status_question)
        for label in pending if checked is not None else ():
            row = rows[label.label_id]
            row["status"] = checked[label.label_id]["choice"]
            row["outcome"], row["reason"] = decide(row["screen_score"], thresholds, row["located"], row["status"])

    prediction = build_prediction(task, questions, rows.values())
    return {
        "prediction": prediction,
        "labels": list(rows.values()),
        "model": rounds[0]["model"] if rounds else None,
        "thresholds": {"low": thresholds[0], "high": thresholds[1]} if thresholds else None,
        "versions": {
            "mode": mode,
            "rules": RULES_VERSION,
            "questions": questions.version,
            "questions_status": questions.status,
            "questions_sha256": questions.content_sha256,
            "ontology": questions.ontology_version,
        },
        "rounds": rounds,
    }
