"""Adaptive decisions: primary model, blind second opinion, verifier, fixed rules.

Models only answer typed questions. Code decides which model runs next and what
the outcome is. Scores of different models are never averaged. Outcomes are
``proposed``, ``no_label``, ``review`` (a human decides) or ``not_screened``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from .decision_calibration import CalibrationSet
from .decision_models import ContentBlockedError, DecisionQuestion, InputTooLargeError, TypedDecisionAdapter
from .decision_pipeline import LabelQuestion, QuestionSet, build_prediction, require_single_text, run_decision_pipeline
from .label_retrieval import retrieve_labels
from .local_model import ModelUnavailableError
from .ollama_embeddings import OllamaEmbeddingAdapter

CASCADE_VERSION = "cascade-rules-1"

CHECKS = {
    "supported": "Does the text support this statement?",
    "speaker": "Is the narrator of the text the person this statement is about?",
    "context": "Does the rest of the text fit this statement?",
    "beyond_evidence": "Does this statement claim more than the text shows?",
    "context_missing": "Is information missing that is needed to judge this statement?",
    "competing": "Would one of the listed other labels fit the text better?",
}
DISPOSITIONS = {
    "accept": "The statement is supported by the text as it stands.",
    "human": "The text is ambiguous, so a person should decide.",
    "reject": "The text does not support the statement.",
    "revise": "Another listed label fits the text better.",
}


@dataclass(frozen=True)
class CascadeSettings:
    near_threshold_margin: float = 0.05
    always_second_opinion: tuple[str, ...] = ("inferred_psychological_state",)
    minimum_support: float = 0.7
    maximum_problem: float = 0.3
    top_k: int = 8
    minimum_similarity: float = 0.2
    include_related: bool = True


@dataclass(frozen=True)
class Cascade:
    primary: TypedDecisionAdapter
    secondary: TypedDecisionAdapter | None = None
    verifier: TypedDecisionAdapter | None = None
    embedder: OllamaEmbeddingAdapter | None = None
    lineages: Mapping[str, str | None] = field(default_factory=dict)
    settings: CascadeSettings = CascadeSettings()
    calibration: CalibrationSet | None = None

    @property
    def adapters(self) -> dict[str, TypedDecisionAdapter]:
        roles = {"primary": self.primary, "secondary": self.secondary, "verifier": self.verifier}
        return {role: adapter for role, adapter in roles.items() if adapter is not None}

    def identify_models(self) -> dict[str, dict[str, Any]]:
        """Check every model before any text is sent."""
        models = {role: adapter.identify_model() for role, adapter in self.adapters.items()}
        digests = [model["digest"] or model["model"] for model in models.values()]
        if len(set(digests)) != len(digests):
            raise ValueError("Two roles use the same model; a model cannot check itself")
        return models

    def independent(self) -> bool:
        first, second = self.lineages.get("primary"), self.lineages.get("secondary")
        return first is not None and second is not None and first != second


def _wants_second_opinion(row: Mapping[str, Any], label: LabelQuestion, thresholds: Mapping[str, float] | None, settings: CascadeSettings) -> bool:
    if row["outcome"] == "review":
        return True
    if row["outcome"] == "proposed" and label.epistemic_category in settings.always_second_opinion:
        return True
    score = row["screen_score"]
    return any(abs(score - cut) <= settings.near_threshold_margin for cut in thresholds.values())


def _verify(task: Mapping[str, Any], label: LabelQuestion, evidence: Mapping[str, int], questions: QuestionSet, adapter: TypedDecisionAdapter) -> dict[str, Any]:
    """Ask the verifier about the proposal and its quote. Scores of other models are not shown."""
    text = task["texts"][0]["text"]
    quote = json.dumps(text[evidence["start"]:evidence["end"]], ensure_ascii=False)
    others = "; ".join(f"{other.label}: {other.definition}" for other in questions.select(set(label.related))) or "none"
    context = (
        f"Statement: {label.claim} Definition: {label.definition} It does not apply when: {label.no} "
        f"Quoted sentence: {quote} Other labels: {others} "
    )
    common = {"label_id": label.label_id, "ontology_version": questions.ontology_version}
    asked = [DecisionQuestion(key, "noul", context + question, **common) for key, question in CHECKS.items()]
    asked.append(DecisionQuestion("disposition", "choice", context + "What should happen with this statement?", DISPOSITIONS, **common))
    result = adapter.evaluate(task, asked)
    answers = {answer["question_id"]: answer for answer in result["answers"]}
    return {
        "checks": {key: answers[key]["yes_score"] for key in CHECKS},
        "disposition": answers["disposition"]["choice"],
        "result": result,
    }


def judge_verification(checks: Mapping[str, float], disposition: str, settings: CascadeSettings) -> tuple[str, str]:
    """Fixed rules over the verifier's separate answers; contradictions go to a human."""
    good, bad = settings.minimum_support, settings.maximum_problem
    if checks["speaker"] < good:
        return "review", "attribution_uncertain"
    if disposition == "revise" and checks["competing"] >= good:
        return "revise", "competing_label"
    if disposition == "reject" and checks["supported"] <= bad:
        return "no_label", "rejected_by_verifier"
    if checks["context_missing"] > bad:
        return "review", "insufficient_evidence"
    if checks["beyond_evidence"] > bad:
        return "review", "goes_beyond_evidence"
    if disposition == "accept" and checks["supported"] >= good and checks["context"] >= good and checks["competing"] <= bad:
        return "proposed", "verified"
    return "review", "verification_unresolved"


def run_cascade(task: dict[str, Any], cascade: Cascade, questions: QuestionSet) -> dict[str, Any]:
    """Decide one text. Any server error raises: partial results are never returned."""
    require_single_text(task)
    settings = cascade.settings
    models = cascade.identify_models()
    by_id = {label.label_id: label for label in questions.labels}
    selected, retrieval = retrieve_labels(
        task, questions, cascade.embedder, top_k=settings.top_k,
        minimum_similarity=settings.minimum_similarity, include_related=settings.include_related,
    )
    stages: list[dict[str, Any]] = []

    def run(role: str, stage: str, labels: tuple[LabelQuestion, ...]) -> dict[str, dict[str, Any]]:
        result = run_decision_pipeline(task, cascade.adapters[role], questions, labels=labels)
        if result["model"] not in (None, models[role]):
            raise ModelUnavailableError(f"The {role} model changed during the run")
        for row in result["labels"]:
            row["calibrated_score"] = None
            if cascade.calibration is not None and row["screen_score"] is not None:
                row["calibrated_score"] = cascade.calibration.apply(models[role], questions, row["label_id"], row["screen_score"])
        stages.append({"stage": stage, "role": role, "model": models[role], "labels": result["labels"],
                       "thresholds": result["thresholds"], "rounds": result["rounds"]})
        return {row["label_id"]: row for row in result["labels"]}

    primary = run("primary", "primary", selected)
    secondary: dict[str, dict[str, Any]] = {}
    if cascade.secondary is not None:
        wanted = {
            key for key, row in primary.items()
            if _wants_second_opinion(row, by_id[key], stages[0]["thresholds"], settings)
        }
        if wanted:
            # Blind: this call gets the text and the questions, nothing about the first result.
            secondary = run("secondary", "secondary", questions.select(wanted))

    final: dict[str, dict[str, Any]] = {}
    verifications: list[dict[str, Any]] = []
    revisions: list[str] = []

    def settle(label_id: str, outcome: str, reason: str, source: Mapping[str, Any] | None, **extra: Any) -> None:
        source = source or {}
        final[label_id] = {
            "label_id": label_id, "outcome": outcome, "reason": reason,
            "screen_score": source.get("screen_score"), "calibrated_score": source.get("calibrated_score"),
            "evidence": source.get("evidence"), "agreement": None, "alternatives": [], "source_role": "primary", **extra,
        }

    for label_id, first in primary.items():
        second = secondary.get(label_id)
        if second is None:
            settle(label_id, first["outcome"], first["reason"], first)
            continue
        agreement = "agree" if first["outcome"] == second["outcome"] else "disagree"
        both = {first["outcome"], second["outcome"]}
        source = second if second["outcome"] == "proposed" and first["outcome"] != "proposed" else first
        role = "secondary" if source is second else "primary"
        if both == {"no_label"}:
            settle(label_id, "no_label", "both_models_no", first, agreement=agreement)
        elif both == {"proposed"} and first["evidence"] == second["evidence"]:
            settle(label_id, "proposed", "both_models_yes", first, agreement=agreement)
        elif "proposed" not in both:
            # Nobody proposes it, so there is nothing to verify: keep the open question for a human.
            settle(label_id, "review", first["reason"] if first["outcome"] == "review" else second["reason"], first, agreement=agreement)
        elif cascade.verifier is None:
            settle(label_id, "review", "models_disagree" if agreement == "disagree" else "different_evidence", source, agreement=agreement, source_role=role)
        else:
            try:
                check = _verify(task, by_id[label_id], source["evidence"], questions, cascade.verifier)
            except InputTooLargeError:
                settle(label_id, "review", "input_too_long", source, agreement=agreement, source_role=role)
                continue
            except ContentBlockedError:
                settle(label_id, "review", "blocked_by_provider", source, agreement=agreement, source_role=role)
                continue
            if check["result"]["model"] != models["verifier"]:
                raise ModelUnavailableError("The verifier model changed during the run")
            outcome, reason = judge_verification(check["checks"], check["disposition"], settings)
            verifications.append({"label_id": label_id, "source_role": role, "model": models["verifier"], "outcome": outcome, "reason": reason, **check})
            settle(label_id, "review" if outcome == "revise" else outcome, reason, source, agreement=agreement, source_role=role)
            if outcome == "revise":
                revisions.append(label_id)

    if revisions:
        # Only labels that exist in the ontology can replace a proposal.
        ranked = sorted(retrieval["scores"], key=retrieval["scores"].get, reverse=True)[:settings.top_k]
        options = {key: [other for other in dict.fromkeys([*by_id[key].related, *ranked]) if other != key] for key in revisions}
        unseen = {other for others in options.values() for other in others} - set(final)
        if unseen:
            extra_first = run("primary", "correction_primary", questions.select(unseen))
            candidates = {key for key, row in extra_first.items() if row["outcome"] == "proposed"}
            extra_second = run("secondary", "correction_secondary", questions.select(candidates)) if candidates else {}
            for key, row in extra_first.items():
                confirmed = extra_second.get(key, {}).get("outcome") == "proposed"
                if row["outcome"] == "proposed" and confirmed:
                    settle(key, "proposed", "correction_confirmed", row, agreement="agree")
                elif row["outcome"] == "no_label":
                    settle(key, "no_label", row["reason"], row)
                else:
                    settle(key, "review", "correction_unresolved", row, agreement="disagree")
        for key in revisions:
            better = [other for other in options[key] if other not in revisions and final[other]["outcome"] == "proposed"]
            if better:
                final[key].update(outcome="no_label", reason="better_label_found", alternatives=better)
            else:
                final[key].update(reason="no_better_label_found")

    for label_id, row in final.items():
        clash = [other for other in by_id[label_id].exclusive_with if final.get(other, {}).get("outcome") in {"proposed", "clash"}]
        if row["outcome"] == "proposed" and clash:
            for key in (label_id, *clash):
                final[key].update(outcome="clash", reason="mutually_exclusive_labels")
    for row in final.values():
        if row["outcome"] == "clash":
            row["outcome"] = "review"
    for label_id in by_id:
        if label_id not in final:
            settle(label_id, "not_screened", "not_retrieved", None)

    labels = [final[label_id] for label_id in by_id]
    return {
        "prediction": build_prediction(task, questions, labels),
        "labels": labels,
        "models": models,
        "models_independent": cascade.independent() if cascade.secondary is not None else None,
        "retrieval": retrieval,
        "stages": stages,
        "verifications": verifications,
        "versions": {"cascade": CASCADE_VERSION, "questions": questions.version, "questions_sha256": questions.content_sha256, "ontology": questions.ontology_version},
    }
