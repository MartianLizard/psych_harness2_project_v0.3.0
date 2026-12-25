import pytest

from psychbench.model_adapters import (
    DeterministicFixtureAdapter,
    ModelConfig,
    OptionalNamedDecisionAdapter,
)


def _task(text="I am worried today."):
    return {"task_id": "task_" + "a" * 32, "texts": [{"text_id": "text_" + "b" * 32, "text": text}]}


def test_local_fixture_adapter_extracts_and_verifies_evidence():
    config = ModelConfig(enabled=True, model_id="fixture", model_version="1", task_family="single_text")
    adapter = DeterministicFixtureAdapter()
    output = adapter.annotate(_task("I am worried today."), config)
    assert output["claims"]
    verification = adapter.verify(_task("I am worried today."), output, config)
    assert verification["verified"] is True


def test_disabled_adapter_abstains_and_is_not_calibrated():
    config = ModelConfig(enabled=False, model_id="fixture", model_version="1", task_family="single_text")
    adapter = DeterministicFixtureAdapter()
    output = adapter.annotate(_task(), config)
    assert output["abstained"] is True
    assert adapter.classify(_task(), ["neutral", "positive"], config)["calibrated"] is False


def test_network_or_hosted_adapter_config_is_refused():
    with pytest.raises(PermissionError):
        ModelConfig(enabled=True, model_id="remote", model_version="1", task_family="single_text", provider="hosted", network_allowed=True)


def test_named_optional_decision_models_remain_unresolved():
    for name in ("Jev", "Nimble", "Rizzo Flow", "Laya", "Kev", "SemIf"):
        with pytest.raises(ValueError, match="unresolved"):
            OptionalNamedDecisionAdapter.config(name, "exact-version-required", "closed_choice")


def test_closed_choice_adapter_abstains_without_unique_match():
    config = ModelConfig(enabled=True, model_id="fixture", model_version="1", task_family="closed_choice")
    result = DeterministicFixtureAdapter().classify(_task("neutral text"), ["positive", "negative"], config)
    assert result["choice"] is None
    assert result["abstained"] is True
