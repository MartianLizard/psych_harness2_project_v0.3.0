from psychbench.pipeline_evaluation import (
    attribution_accuracy,
    claim_precision_recall,
    evidence_metrics,
    full_pipeline_report,
    negation_and_temporal_accuracy,
)


def _claim(claim="worried", category="expressed_affect", modality="asserted", temporal="current_event", speaker="speaker", target=None):
    return {
        "category": category,
        "claim": claim,
        "claim_type": "explicit",
        "speaker": speaker,
        "target": target,
        "modality": modality,
        "temporal_scope": temporal,
        "evidence_spans": [{"text_id": "text-1", "start": 0, "end": 7, "quote": "worried"}],
    }


def test_claim_precision_recall_duplicates_and_missed_claims():
    predicted = [_claim(), _claim(), _claim("calm", "expressed_affect")]
    reference = [_claim(), _claim("sad", "expressed_affect")]
    report = claim_precision_recall(predicted, reference)
    assert report["duplicates"] == 1
    assert report["unsupported_claim_count"] == 1
    assert report["missed_claim_count"] == 1


def test_evidence_exact_overlap_and_iou():
    predicted = [_claim()]
    reference = [_claim()]
    report = evidence_metrics(predicted, reference)
    assert report["exact_precision"] == 1.0
    assert report["exact_recall"] == 1.0


def test_attribution_accuracy_reports_speaker_target_and_quote_errors():
    predicted = [_claim(speaker="wrong", target="subject", modality="reported")]
    reference = [_claim(speaker="speaker", target="subject", modality="asserted")]
    report = attribution_accuracy(predicted, reference)
    assert report["accuracy"] == 0.0
    assert report["errors"]["speaker_error"] == 1
    assert report["errors"]["quotation_error"] == 1


def test_negation_and_temporal_accuracy():
    predicted = [_claim(modality="negative", temporal="retrospective")]
    reference = [_claim(modality="asserted", temporal="current_event")]
    report = negation_and_temporal_accuracy(predicted, reference)
    assert report["negation_items"] == 1
    assert report["temporal_items"] == 1
    assert report["negation_accuracy"] == 0.0
    assert report["temporal_accuracy"] == 0.0


def test_full_pipeline_report_keeps_sources_separate():
    reference = [_claim()]
    report = full_pipeline_report([_claim()], reference, [{"adjudicated": True}])
    assert report["source_separation"]["machine_result_count"] == 1
    assert report["source_separation"]["human_reference_count"] == 1
    assert report["source_separation"]["adjudicated_reference_count"] == 1
