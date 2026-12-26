"""Evaluate label decisions against public human-labelled datasets.

Only local files with a known checksum are read; nothing is downloaded. Texts
are real people's posts: they go to a loopback model only, and reports hold
counts and metrics, never texts or source IDs.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import random
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median
from typing import Any, Callable, Mapping, Sequence

import yaml

from .concern_sets import CONCERN_SETS, read_concern_set
from .decision_calibration import CalibrationSet, auroc, fit_calibration, quality
from .decision_cascade import CASCADE_VERSION, Cascade, run_cascade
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
    limitations: tuple[str, ...] = ()


# One row: text, the dataset's own labels, source ID.
Row = tuple[str, set[str], str]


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

    return _reference_split(config["dataset"], split, rows, mapping, config["files"][split]["sha256"], raw_mapping, (
        "Short, public Reddit comments; models may have seen them in training.",
    ))


def _reference_split(
    dataset: str, split: str, rows: Mapping[str, list[Row]], mapping: Mapping[str, set[str]],
    file_sha256: str, raw_mapping: bytes, limitations: Sequence[str],
) -> ReferenceSplit:
    selected = rows[split]
    if split == "dev":
        # Tuning must never see a text that is later used for the final test.
        test_texts = {_normalized(text) for text, _, _ in rows["test"]}
        selected = [row for row in selected if _normalized(row[0]) not in test_texts]
    examples = []
    for text, sources, source_id in selected:
        digest = hashlib.sha256(f"{dataset}:{split}:{source_id}".encode("utf-8")).hexdigest()[:32]
        examples.append(ReferenceExample(
            task={
                "schema_version": "1.0", "task_id": f"task_{digest}", "task_type": "single_text", "language": "en",
                "texts": [{"text_id": f"text_{digest}", "text": text}], "visible_metadata": {},
                "instruction": "Analyze only the supplied text.",
            },
            labels=frozenset(label for label, wanted in mapping.items() if wanted & sources),
        ))
    return ReferenceSplit(
        dataset=dataset, split=split, file_sha256=file_sha256,
        mapping_sha256=hashlib.sha256(raw_mapping).hexdigest(), label_ids=tuple(mapping),
        examples=tuple(examples), excluded_overlap=len(rows[split]) - len(selected), limitations=tuple(limitations),
    )


def _csv_rows(raw: bytes, delimiter: str = ",") -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter=delimiter))


def _halves(rows: Sequence[Row], groups: Sequence[str] | None = None) -> dict[str, list[Row]]:
    """A fixed split by text or, if given, by group, so equal ones always land in the same half."""
    groups = groups or [_normalized(row[0]) for row in rows]
    result: dict[str, list[Row]] = {name: [] for name in SPLITS}
    for row, group in zip(rows, groups, strict=True):
        result[SPLITS[hashlib.sha256(group.encode("utf-8")).digest()[0] % 2]].append(row)
    return result


def _read_empathetic_dialogues(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    raw, = files.values()
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:  # Read in memory; nothing is extracted.
        for split, name in zip(SPLITS, ("valid", "test"), strict=True):
            conversations: dict[str, Row] = {}
            # The files have no CSV quoting: commas inside a text are written as _comma_.
            for line in archive.extractfile(f"empatheticdialogues/{name}.csv").read().decode("utf-8").split("\n")[1:]:
                if line:
                    source_id, _, label, situation = line.split(",")[:4]
                    conversations.setdefault(source_id, (situation.replace("_comma_", ",").strip(), {label}, source_id))
            result[split] = list(conversations.values())
    return result


def _read_mfrc(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    raw, = files.values()
    raters: dict[str, dict[str, set[str]]] = {}
    for row in _csv_rows(raw):
        raters.setdefault(row["text"], {}).setdefault(row["annotator"], set()).update(row["annotation"].split(","))
    rows = []
    for text, by_rater in raters.items():
        votes = Counter(label for labels in by_rater.values() for label in labels)
        rows.append((text, {label for label, count in votes.items() if count >= 2}, text))
    return _halves(rows)


def _read_loneliness(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    parts = {
        name: [(f"{row['title']}\n{row['text']}".strip(), set(ast.literal_eval(row["t1_label"])), f"{name}:{number}") for number, row in enumerate(_csv_rows(raw))]
        for name, raw in files.items()
    }
    return {"dev": parts["train_data.csv"] + parts["validation_data.csv"], "test": parts["test_data.csv"]}


def _read_appraisal_enisear(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    raw, = files.values()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        table = _csv_rows(archive.read("emotion_appraisal_corpus.tsv"), "\t")
    rows = []
    for row in table:
        labels = {name for name, holds in (("not_certain", int(row["Certainty"]) <= 1), ("not_changeable", int(row["Circumstance"]) >= 2)) if holds}
        rows.append((row["Sentence"], labels or {"neither"}, row["Sentence_id"]))
    return _halves(rows)


def _read_crowd_envent(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    """Only the texts that readers judged. Worker IDs and demographics never leave this function."""
    raw, = files.values()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        written = {row["text_id"]: row for row in _csv_rows(archive.read("corpus/crowd-enVent_generation.tsv"), "\t")}
        judged = defaultdict(list)
        for row in _csv_rows(archive.read("corpus/crowd-enVent_validation.tsv"), "\t"):
            judged[row["text_id"]].append(row)
    rows, writers = [], []
    for text_id, ratings in judged.items():
        labels = {name for name, count in Counter(row["emotion"] for row in ratings).items() if count >= 3} or {"no_majority"}
        middle = {key: median(float(row[key]) for row in ratings) for key in ("unpleasantness", "goal_relevance", "self_control")}
        if middle["unpleasantness"] >= 4 and middle["goal_relevance"] >= 4 and middle["self_control"] <= 1:
            labels.add("uncontrollable")
        rows.append((written[text_id]["hidden_emo_text"].strip(), labels, text_id))
        writers.append(written[text_id]["prolific_id"])
    return _halves(rows, writers)


def _read_story_commonsense(files: Mapping[str, bytes]) -> dict[str, list[Row]]:
    raw, = files.values()
    result = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for split in SPLITS:
            sentences: dict[str, dict[int, str]] = defaultdict(dict)
            needs: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
            fear: dict[tuple[str, str, str], list[int]] = defaultdict(list)
            for row in _csv_rows(archive.read(f"csv_version/{split}/motiv/allcharlinepairs.csv")):
                sentences[row["storyid"]][int(row["linenum"])] = row["sentence"]
                if row["reiss"].startswith("["):
                    needs[(row["storyid"], row["linenum"], row["char"])].update(set(json.loads(row["reiss"])))
            for row in _csv_rows(archive.read(f"csv_version/{split}/emotion/allcharlinepairs.csv")):
                sentences[row["storyid"]][int(row["linenum"])] = row["sentence"]
                if row["emotionworkerid"] != "none":
                    felt = dict(item.split(":") for item in json.loads(row["plutchik"])) if row["plutchik"].startswith("[") else {}
                    # The scale is 1 to 3 and the files leave out 1.
                    fear[(row["storyid"], row["linenum"], row["char"])].append(int(felt.get("fear", 1)))
            unsafe = {key[0] for key, values in fear.items() if fmean(values) >= 2 and needs[key]["tranquility"] + needs[key]["health"] >= 2}
            result[split] = [
                (" ".join(lines[number] for number in sorted(lines)), {"fear_with_safety_need" if story in unsafe else "other"}, story)
                for story, lines in sentences.items()
            ]
    return result


READERS: dict[str, Callable[[Mapping[str, bytes]], dict[str, list[Row]]]] = {
    "empathetic_dialogues": _read_empathetic_dialogues,
    "mfrc": _read_mfrc,
    "loneliness": _read_loneliness,
    "appraisal_enisear": _read_appraisal_enisear,
    "crowd_envent": _read_crowd_envent,
    "story_commonsense": _read_story_commonsense,
}
DATASETS = ("goemotions", *READERS)
ALL_DATASETS = (*DATASETS, *CONCERN_SETS)


def load_reference(dataset: str, split: str, directory: str | Path | None = None, mapping_path: str | Path | None = None) -> ReferenceSplit:
    """Load a reviewed local dataset; the default folder is ``data/external/<dataset>``."""
    if dataset not in ALL_DATASETS or split not in SPLITS:
        raise ValueError(f"dataset must be one of {ALL_DATASETS} and split one of {SPLITS}")
    if dataset in CONCERN_SETS:
        label_id, texts, digest = read_concern_set(dataset, split, directory)
        parts = {name: [] for name in SPLITS} | {split: [(text, {"present" if present else "absent"}, key) for text, present, key in texts]}
        return _reference_split(dataset, split, parts, {label_id: {"present"}}, digest, label_id.encode("utf-8"), (
            "Tests one label only. Most texts are positive, unlike in real use, so precision looks better than it would be.",
            "Labels were made by an AI, not by human raters.",
        ))
    directory = Path(directory or Path("data") / "external" / dataset)
    if dataset == "goemotions":
        return load_goemotions(directory, split, mapping_path)
    raw_mapping = Path(mapping_path or ROOT / "data" / "reference_mappings.yaml").read_bytes()
    config = yaml.safe_load(raw_mapping)["datasets"][dataset]
    files = {name: (directory / name).read_bytes() for name in config["files"]}
    for name, expected in config["files"].items():
        if hashlib.sha256(files[name]).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch; not the reviewed dataset file: {directory / name}")
    known = set(config["source_labels"])
    mapping = {label: set(sources) for label, sources in config["mapping"].items()}
    if not mapping or any(not sources or not sources <= known for sources in mapping.values()):
        raise ValueError("Mapping refers to unknown dataset labels")
    rows = {name: [row for row in part if row[0]] for name, part in READERS[dataset](files).items()}
    if any(not labels <= known for part in rows.values() for _, labels, _ in part):
        raise ValueError("The dataset contains an unknown label")
    fingerprint = hashlib.sha256("".join(config["files"].values()).encode("utf-8")).hexdigest()
    return _reference_split(dataset, split, rows, mapping, fingerprint, raw_mapping, config["limitations"])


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


def compare_reports(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Put reports side by side; refused unless texts, mapping and questions are the same."""
    if len(reports) < 2:
        raise ValueError("Comparing needs at least two reports")
    for key in ("dataset", "split", "sample_sha256", "mapping_sha256", "questions_sha256"):
        if any(report.get(key) is None or report[key] != reports[0][key] for report in reports):
            raise ValueError(f"The reports differ in {key} and cannot be compared")
    return [{
        "models": {role: model["model"] for role, model in report["models"].items()},
        "architecture": report["architecture"], "mode": report["mode"], "failures": report["failures"],
        "seconds_per_text": report["seconds_per_text"], **report["macro"],
        "f1_by_label": {name: {"f1": row["f1"], "interval": row["f1_95_percent_interval"]} for name, row in report["per_label"].items()},
    } for report in reports]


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


def _f1_interval(predicted: Sequence[bool], actual: Sequence[bool], seed: int, rounds: int = 200) -> list[float] | None:
    """Bootstrap over texts; F1 depends only on the hit and error counts."""
    if not any(actual):
        return None
    rng = random.Random(seed)
    pairs = list(zip(predicted, actual, strict=True))
    values = []
    for _ in range(rounds):
        drawn = rng.choices(pairs, k=len(pairs))
        size = sum(p + a for p, a in drawn)
        values.append(2 * sum(p and a for p, a in drawn) / size if size else 0.0)
    values.sort()
    return [values[int(0.025 * rounds)], values[int(0.975 * rounds) - 1]]


def _verification_effect(first: Mapping[str, list[str]], final: Mapping[str, list[str]], actual: Mapping[str, list[bool]]) -> dict[str, Any]:
    """What later stages did to the primary model's proposals."""
    rows = [(f, true) for label in first for p, f, true in zip(first[label], final[label], actual[label], strict=True) if p == "proposed"]
    wrong, right = [f for f, true in rows if not true], [f for f, true in rows if true]
    return {
        "primary_proposals": len(rows),
        "wrong_proposals": len(wrong),
        "error_detection_rate": sum(f != "proposed" for f in wrong) / len(wrong) if wrong else None,
        "false_rejection_rate": sum(f == "no_label" for f in right) / len(right) if right else None,
        "correct_sent_to_human_rate": sum(f == "review" for f in right) / len(right) if right else None,
    }


def evaluate_reference(
    reference: ReferenceSplit,
    adapter: OllamaDecisionAdapter | Cascade,
    questions: QuestionSet,
    *,
    mode: str = "full",
    sample: int | None = None,
    seed: int = 0,
    calibration: CalibrationSet | None = None,
) -> dict[str, Any]:
    """Evaluate one model, or a whole cascade, on the same texts for the same seed."""
    cascade = adapter if isinstance(adapter, Cascade) else None
    used = list(cascade.adapters.values()) if cascade else [adapter]
    if not all(isinstance(item, OllamaDecisionAdapter) for item in used):
        raise PermissionError("Reference datasets hold real people's texts and may only go to a local Ollama model")
    labels = questions.select(set(reference.label_ids))
    if len(labels) != len(reference.label_ids):
        raise ValueError("The dataset mapping names a label that has no question")
    examples = list(reference.examples)
    if sample is not None:
        if not 1 <= sample <= len(examples):
            raise ValueError(f"sample must be between 1 and {len(examples)}")
        examples = random.Random(seed).sample(examples, sample)
    models = cascade.identify_models() if cascade else {"primary": adapter.identify_model()}
    model = models["primary"]
    calibration = cascade.calibration if cascade else calibration

    names = [label.label_id for label in labels]
    actual = {name: [name in example.labels for example in examples] for name in names}
    scores: dict[str, list[float | None]] = {name: [] for name in names}
    outcomes: dict[str, list[str]] = {name: [] for name in names}
    first_outcomes: dict[str, list[str]] = {name: [] for name in names}
    calibrated: dict[str, list[tuple[float, bool]]] = {name: [] for name in names}
    agreements: list[str] = []
    failures = consecutive = 0
    started = time.monotonic()
    for example in examples:
        try:
            if cascade:
                # All labels stay in play, as in a real run; only mapped ones are scored.
                result = run_cascade(example.task, cascade, questions)
                changed = result["models"] != models
                first = {row["label_id"]: row["outcome"] for row in result["stages"][0]["labels"]}
            else:
                result = run_decision_pipeline(example.task, adapter, questions, mode=mode, labels=labels)
                changed, first = result["model"] not in (None, model), {}
            if changed:
                raise ValueError("The installed model changed during the evaluation")
            rows = {row["label_id"]: row for row in result["labels"]}
            consecutive = 0
        except LocalModelError as exc:
            rows, first = {}, {}
            failures += 1
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                raise ConnectionError(f"Stopped after {consecutive} failures in a row; last: {type(exc).__name__}: {exc}") from exc
        for name in names:
            row = rows.get(name, {"screen_score": None, "outcome": "failed"})
            scores[name].append(row["screen_score"])
            outcomes[name].append(row["outcome"])
            first_outcomes[name].append(first.get(name, row["outcome"]))
            if row.get("agreement"):
                agreements.append(row["agreement"])
            if calibration is not None and row["screen_score"] is not None:
                value = calibration.apply(model, questions, name, row["screen_score"]) if row.get("source_role", "primary") == "primary" else None
                if value is not None:
                    calibrated[name].append((value, name in example.labels))
    seconds = time.monotonic() - started

    per_label = {}
    for name in names:
        predicted = [outcome in {"proposed", "label_only"} for outcome in outcomes[name]]
        has_positives = any(actual[name])
        scored = [(s, true) for s, true in zip(scores[name], actual[name], strict=True) if s is not None]
        decided = [p == true for p, o, true in zip(predicted, outcomes[name], actual[name], strict=True) if o in {"proposed", "label_only", "no_label"}]
        resolved = [true if o == "review" else p for p, o, true in zip(predicted, outcomes[name], actual[name], strict=True)]
        per_label[name] = {
            "positive_examples": sum(actual[name]),
            "base_rate": sum(actual[name]) / len(examples),
            # Unscored texts rank last, so failures lower the result.
            "pr_auc": _pr_auc([(-1.0 if s is None else s, true) for s, true in zip(scores[name], actual[name])]) if has_positives else None,
            **_rates(predicted, actual[name]),
            "f1_95_percent_interval": _f1_interval(predicted, actual[name], seed),
            "f1_if_humans_resolved_reviews_perfectly": _rates(resolved, actual[name])["f1"],
            "auroc": auroc([s for s, _ in scored], [true for _, true in scored]),
            "raw_score_quality": quality([s for s, _ in scored], [true for _, true in scored]),
            "calibrated_score_quality": quality([s for s, _ in calibrated[name]], [true for _, true in calibrated[name]]),
            "decided_share": len(decided) / len(examples),
            "accuracy_when_decided": sum(decided) / len(decided) if decided else None,
            "not_screened_positives": sum(o == "not_screened" and true for o, true in zip(outcomes[name], actual[name], strict=True)),
            "review_share": outcomes[name].count("review") / len(examples),
            "positives_in_review": sum(o == "review" and true for o, true in zip(outcomes[name], actual[name])),
        }
    low, high = questions.thresholds_for(model)
    fitted = f"{model['provider']}:{model['model']}" in questions.model_thresholds
    categories = {label.label_id: label.epistemic_category for label in labels}
    fit = skipped = None
    if reference.split == "dev":
        fit, skipped = fit_calibration(model, questions, scores, actual, split_id=f"{reference.dataset}:dev")
    return {
        "dataset": reference.dataset,
        "split": reference.split,
        "dataset_sha256": reference.file_sha256,
        "mapping_sha256": reference.mapping_sha256,
        "available_examples": len(reference.examples),
        "excluded_test_overlap": reference.excluded_overlap,
        "evaluated_examples": len(examples),
        # Equal for reports about the same texts; needed to compare them.
        "sample_sha256": hashlib.sha256("\n".join(sorted(example.task["task_id"] for example in examples)).encode("utf-8")).hexdigest(),
        "seed": seed if sample is not None else None,
        "failures": failures,
        "seconds_per_text": seconds / len(examples),
        "architecture": {"roles": list(models), "retrieval": cascade.embedder is not None, "version": CASCADE_VERSION} if cascade else "single",
        "mode": "full" if cascade else mode,
        "model": model,
        "models": models,
        "models_independent": cascade.independent() if cascade and cascade.secondary is not None else None,
        "model_agreement_rate": agreements.count("agree") / len(agreements) if agreements else None,
        "second_opinions": len(agreements),
        "effect_of_later_stages": _verification_effect(first_outcomes, outcomes, actual) if cascade else None,
        "rules": RULES_VERSION,
        "questions_sha256": questions.content_sha256,
        "thresholds": {"low": low, "high": high, "source": "per_model" if fitted else "unfitted_placeholder"},
        "per_label": per_label,
        "macro": {key: _mean([per_label[name][key] for name in names]) for key in ("pr_auc", "precision", "recall", "f1", "review_share")},
        "f1_by_epistemic_category": {
            category: _mean([per_label[name]["f1"] for name in names if categories[name] == category]) for category in sorted(set(categories.values()))
        },
        # Never computed on the test split.
        "calibration_fit": dict(fit.data) if fit else None,
        "calibration_skipped": skipped,
        "suggested_thresholds": suggest_thresholds(scores, actual) if reference.split == "dev" else None,
        "limitations": [
            "The label mapping is approximate and unreviewed.",
            "Review items count as not predicted in precision, recall and F1.",
            f"Not tested: whether the chosen quote is right, and {len(questions.labels) - len(labels)} labels this dataset does not cover.",
            *reference.limitations,
        ],
    }
