from psychbench.annotation_aggregation import (
    aggregate_sources,
    build_review_queue,
    weak_supervision_assessment,
)
from psychbench.annotation_pipeline import make_annotation_record


def _record(task_id, source, claim=None, confidence=0.8):
    claims = [] if claim is None else [claim]
    return make_annotation_record(
        task_id=task_id,
        target="text_grounded",
        source=source,
        source_version="test-1",
        input_text_hash_value="1" * 64,
        raw_output={"claims": claims},
        uncertainty_status="explicit",
        confidence=confidence,
        calibrated=False,
    )


def test_aggregation_preserves_sources_and_reports_disagreement():
    task_id = "task_" + "a" * 32
    a = _record(task_id, "llm_primary", {"category": "expressed_affect", "claim": "worried", "claim_type": "explicit"}, 0.8)
    b = _record(task_id, "llm_verifier", {"category": "expressed_affect", "claim": "calm", "claim_type": "explicit"}, 0.5)
    c = _record(task_id, "human", {"category": "expressed_affect", "claim": "worried", "claim_type": "explicit"}, 0.9)
    aggregate = aggregate_sources([a, b, c])
    assert aggregate["human_annotations_preserved"] is True
    assert aggregate["disagreements"]
    assert aggregate["consensus"] == "none"
    assert aggregate["low_confidence_annotation_ids"] == [b["annotation_id"]]


def test_review_queue_has_disagreement_and_agreed_audit_sample():
    records = []
    for index in range(10):
        task_id = "task_" + f"{index:032x}"
        records.append(_record(task_id, "llm_primary", {"category": "expressed_affect", "claim": "same", "claim_type": "explicit"}))
        records.append(_record(task_id, "llm_verifier", {"category": "expressed_affect", "claim": "same", "claim_type": "explicit"}))
    queue = build_review_queue(records, audit_fraction=0.20, seed=7)
    assert queue["audit_count"] == 2
    assert all(item["audit_sample"] for item in queue["items"] if item["reason"] == "audit_sample")


def test_weak_supervision_is_not_recommended_for_sparse_fixture_data():
    task_id = "task_" + "a" * 32
    records = [
        _record(task_id, "llm_primary"),
        _record(task_id, "llm_verifier"),
    ]
    assessment = weak_supervision_assessment(records)
    assert assessment["snorkel_recommended"] is False
