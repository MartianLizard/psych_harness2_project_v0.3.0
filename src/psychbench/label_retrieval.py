"""Find candidate labels by meaning. This only decides what to ask, never the answer."""
from __future__ import annotations

import math
import re
import time
from typing import Any, Mapping

from .decision_pipeline import LabelQuestion, QuestionSet, split_sentences
from .local_model import LocalModelError
from .ollama_embeddings import OllamaEmbeddingAdapter, similarity_matrix

_CLAUSE = re.compile(r"[;:,]\s+|\s+(?=(?:but|because|although|while)\s)", re.IGNORECASE)


def text_units(text: str) -> list[str]:
    """The whole text, its sentences and longer clauses, without repeats."""
    units = [text.strip()]
    for start, end in split_sentences(text):
        sentence = text[start:end]
        units.append(sentence)
        clauses = [clause.strip() for clause in _CLAUSE.split(sentence)]
        if len(clauses) > 1:
            units.extend(clause for clause in clauses if len(clause.split()) >= 3)
    return list(dict.fromkeys(units))


def rank_labels(task: Mapping[str, Any], questions: QuestionSet, adapter: OllamaEmbeddingAdapter) -> list[tuple[str, float]]:
    """Every label with its best similarity over all text units and definitions."""
    documents = [
        (label.label_id, text)
        for label in questions.labels
        for text in (label.definition, label.claim, *label.positive_examples)
    ]
    units = list(dict.fromkeys(unit for item in task["texts"] for unit in text_units(item["text"])))
    matrix = similarity_matrix(adapter.embed(units, "query"), adapter.embed([text for _, text in documents], "document"))
    best: dict[str, float] = {}
    for row in matrix:
        for (label_id, _), value in zip(documents, row, strict=True):
            best[label_id] = max(value, best.get(label_id, -1.0))
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))


def retrieve_labels(
    task: Mapping[str, Any],
    questions: QuestionSet,
    adapter: OllamaEmbeddingAdapter | None,
    *,
    top_k: int,
    minimum_similarity: float,
    include_related: bool,
) -> tuple[tuple[LabelQuestion, ...], dict[str, Any]]:
    """Choose labels to ask. When retrieval cannot help, every label is asked."""
    everything = [label.label_id for label in questions.labels]
    started, requests_before = time.monotonic(), adapter.requests if adapter else 0

    def result(reasons: dict[str, str], fallback: str | None, ranking: list[tuple[str, float]] = (), model: Any = None):
        return questions.select(set(reasons)), {
            "reasons": reasons,
            "fallback": fallback,
            "scores": dict(ranking),
            "model": model,
            "seconds": time.monotonic() - started,
            "embedding_requests": adapter.requests - requests_before if adapter else 0,
            # Visible on purpose: a skipped label is "not screened", never "no".
            "not_screened": [label_id for label_id in everything if label_id not in reasons],
        }

    if adapter is None or top_k >= len(everything):
        return result(dict.fromkeys(everything, "all_labels"), "retrieval_off" if adapter is None else "few_labels")
    try:
        model = adapter.identify_model()
        ranking = rank_labels(task, questions, adapter)
    except LocalModelError as exc:
        return result(dict.fromkeys(everything, "fallback"), f"retrieval_failed:{type(exc).__name__}")
    if ranking[0][1] < minimum_similarity:
        return result(dict.fromkeys(everything, "fallback"), "no_similar_label", ranking, model)
    reasons = {label_id: "similarity" for label_id, _ in ranking[:top_k]}
    if include_related:
        by_id = {label.label_id: label for label in questions.labels}
        for label_id in list(reasons):
            for neighbour in by_id[label_id].related:
                reasons.setdefault(neighbour, f"related_to:{label_id}")
    return result(reasons, None, ranking, model)


def retrieval_metrics(rankings: list[list[str]], relevant: list[frozenset[str]], ks: tuple[int, ...] = (1, 3, 5, 8)) -> dict[str, Any]:
    """Recall@K, MRR and nDCG over texts that have at least one relevant label."""
    rows = [(ranking, wanted) for ranking, wanted in zip(rankings, relevant, strict=True) if wanted]
    if not rows:
        return {"texts_with_labels": 0}
    recall = {str(k): sum(len(set(r[:k]) & w) / len(w) for r, w in rows) / len(rows) for k in ks}
    reciprocal = ndcg = 0.0
    per_label: dict[str, list[int]] = {}
    for ranking, wanted in rows:
        positions = sorted(ranking.index(label) + 1 for label in wanted)
        reciprocal += 1 / positions[0]
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, len(wanted) + 1))
        ndcg += sum(1 / math.log2(rank + 1) for rank in positions) / ideal
        for label in wanted:
            per_label.setdefault(label, []).append(ranking.index(label) + 1)
    return {
        "texts_with_labels": len(rows),
        "recall_at": recall,
        "mrr": reciprocal / len(rows),
        "ndcg": ndcg / len(rows),
        "per_label": {
            label: {"count": len(ranks), "recall_at": {str(k): sum(rank <= k for rank in ranks) / len(ranks) for k in ks}}
            for label, ranks in sorted(per_label.items())
        },
    }


def benchmark_retrieval(examples: Any, questions: QuestionSet, adapter: OllamaEmbeddingAdapter) -> dict[str, Any]:
    """``examples`` have ``task`` and ``labels``; only texts with a mapped label count."""
    examples = [example for example in examples if example.labels]
    model = adapter.identify_model()
    started = time.monotonic()
    rankings = [[label_id for label_id, _ in rank_labels(example.task, questions, adapter)] for example in examples]
    seconds = time.monotonic() - started
    return {
        "model": model,
        "candidate_labels": len(questions.labels),
        "seconds_per_text": seconds / len(examples) if examples else None,
        **retrieval_metrics(rankings, [example.labels for example in examples]),
    }
