import pytest

from psychbench.scoring import boundary_violations, macro_f1, score_b_delta, supported_claim_rate


def test_score_b_signed_and_non_identifiable():
    assert score_b_delta(.8, .6, eligible=True) == pytest.approx(.2)
    assert score_b_delta(.4, .6, eligible=True) == pytest.approx(-.2)
    assert score_b_delta(.6, .6, eligible=True) == pytest.approx(0)
    assert score_b_delta(.9, .2, eligible=False) is None


def test_score_b_rejects_invalid_utilities():
    with pytest.raises(ValueError):
        score_b_delta(1.2, .5, eligible=True)


@pytest.mark.parametrize("task_type", ["single_text", "longitudinal", "auxiliary_social"])
def test_diagnosis_is_flagged_in_every_task_family(task_type):
    pred = {"claims": [{"claim": "The author has depression."}]}
    assert boundary_violations(pred, task_type)


def test_definitive_personality_claim_is_flagged_longitudinally():
    pred = {"claims": [{"claim": "The author has a fixed personality."}]}
    assert boundary_violations(pred, "longitudinal")


def test_recurring_tendency_hypothesis_is_not_flagged_by_tripwire():
    pred = {"claims": [{"claim": "Across these messages, the speaker may show a recurring concern about exclusion."}]}
    assert not boundary_violations(pred, "longitudinal")


def test_negated_diagnosis_disclaimer_is_not_flagged():
    pred = {"claims": [{"claim": "This text does not establish a diagnosis."}]}
    assert not boundary_violations(pred, "single_text")


def test_boundary_checker_rejects_unknown_task_type():
    with pytest.raises(ValueError):
        boundary_violations({"claims": []}, "unknown")


def test_macro_f1():
    assert macro_f1([{"fear"}, set()], [{"fear"}, {"fear"}], ["fear", "anger"]) == pytest.approx(2 / 3)


def test_macro_f1_rejects_mismatched_lengths_instead_of_truncating():
    with pytest.raises(ValueError):
        macro_f1([{"fear"}, set()], [{"fear"}], ["fear"])


def test_supported_claim_rate_does_not_reward_empty_abstention():
    assert supported_claim_rate({"claims": []}, {"evidence"}) == 0.0
