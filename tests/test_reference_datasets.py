import hashlib
import json
import sys

import pytest
import yaml

from psychbench import cli, reference_datasets
from psychbench.decision_pipeline import ROOT, load_question_set
from psychbench.reference_datasets import (
    evaluate_reference,
    load_goemotions,
    suggest_thresholds,
)
from test_decision_pipeline import ScriptedAdapter
from test_ollama_decisions import FakeOllama

# Invented sentences only; no dataset text is stored in this repository.
DEV = "I feel low.\t25\tid1\nThis bothers me.\t3,2\tid2\nSame words.\t20\tid3\nThe box is red.\t27\tid4\n"
TEST = "Down again.\t16\tid5\nsame  WORDS.\t20\tid6\n"
SAD, FRUSTRATED = "expressed_affect.sad", "expressed_affect.frustrated"


def _dataset(tmp_path, dev=DEV, test=TEST, **changes):
    config = yaml.safe_load((ROOT / "data" / "goemotions_mapping.yaml").read_text())
    for name, content in (("dev", dev), ("test", test)):
        (tmp_path / f"{name}.tsv").write_bytes(content.encode())
        config["files"][name]["sha256"] = hashlib.sha256(content.encode()).hexdigest()
    config.update(changes)
    path = tmp_path / "mapping.yaml"
    path.write_text(yaml.safe_dump(config))
    return tmp_path, path


def _load(tmp_path, split="dev", **changes):
    directory, mapping = _dataset(tmp_path, **changes)
    return load_goemotions(directory, split, mapping)


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _by_text(rules):
    """Simulated model whose yes score depends on (word in text, label)."""
    def respond(body):
        text = body["state"]["texts"][0]
        answers = {}
        for key, question in body["questions"].items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": rules.get((text.split()[0], key.split("__")[1]), 0.0)}
            else:
                pick = "stated" if "stated" in question["criteria"] else "s001"
                answers[key] = {"type": "choice", "choice": pick, "confidence": 1.0,
                                "probabilities": {option: float(option == pick) for option in question["criteria"]}}
        return {"model": body["model"], "answers": answers}
    return respond


def test_mapping_and_overlap_removal(tmp_path):
    dev = _load(tmp_path)
    assert [example.labels for example in dev.examples] == [{SAD}, {FRUSTRATED}, set()]
    assert dev.excluded_overlap == 1
    test = _load(tmp_path, "test")
    assert len(test.examples) == 2 and test.excluded_overlap == 0
    assert not {e.task["task_id"] for e in dev.examples} & {e.task["task_id"] for e in test.examples}


@pytest.mark.parametrize("changes,match", [
    ({"dev": "text\t28\tid\n"}, "unknown label"), ({"dev": "text\t-1\tid\n"}, "unknown label"),
    ({"dev": "text\t\tid\n"}, "unknown label"), ({"dev": "only text\n"}, "malformed"),
    ({"mapping": {SAD: ["invented"]}}, "unknown dataset labels"),
])
def test_unexpected_data_is_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        _load(tmp_path, **changes)


def test_changed_file_is_refused_even_for_the_other_split(tmp_path):
    directory, mapping = _dataset(tmp_path)
    (directory / "test.tsv").write_text("changed\t1\tid\n")
    with pytest.raises(ValueError, match="Checksum"):
        load_goemotions(directory, "dev", mapping)


def test_metrics_match_a_hand_worked_example(tmp_path, ollama):
    # sad: true text 0.9 (hit), "The box" 0.95 (false alarm) -> P 1/2, R 1, F1 2/3, PR-AUC 1/2.
    # frustrated: its only true text gets 0.5 -> review, so R 0 and no precision.
    ollama.respond = _by_text({("I", "sad"): 0.9, ("The", "sad"): 0.95, ("This", "frustrated"): 0.5})
    report = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set())
    sad, frustrated = report["per_label"][SAD], report["per_label"][FRUSTRATED]
    assert (sad["precision"], sad["recall"], sad["pr_auc"]) == (0.5, 1.0, 0.5) and sad["f1"] == pytest.approx(2 / 3)
    assert (frustrated["precision"], frustrated["recall"], frustrated["f1"]) == (None, 0.0, 0.0)
    assert frustrated["review_share"] == pytest.approx(1 / 3) and frustrated["positives_in_review"] == 1
    assert report["per_label"]["expressed_affect.hopeful"]["f1"] is None
    assert report["thresholds"]["source"] == "unfitted_placeholder"
    text = json.dumps(report)
    assert "feel low" not in text and "id1" not in text and "task_" not in text


def test_thresholds_are_only_suggested_on_dev(tmp_path, ollama):
    ollama.respond = _by_text({("I", "sad"): 0.4, ("This", "frustrated"): 0.6, ("The", "sad"): 0.3})
    dev = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set(), mode="screen_only")
    assert dev["suggested_thresholds"] == {"low": 0.31, "high": 0.31}
    test = evaluate_reference(_load(tmp_path, "test"), ollama.adapter(), load_question_set(), mode="screen_only")
    assert test["suggested_thresholds"] is None


def test_suggestion_handles_missing_scores_and_no_positives():
    assert suggest_thresholds({"a": [0.5]}, {"a": [False]}) is None
    assert suggest_thresholds({"a": [None, 0.2]}, {"a": [True, False]})["low"] == 0.0


def test_failures_stay_in_the_denominator(tmp_path, ollama):
    good = _by_text({("I", "sad"): 0.9})
    ollama.respond = lambda body: (500, {}) if body["state"]["texts"][0].startswith("I ") else good(body)
    report = evaluate_reference(_load(tmp_path), ollama.adapter(), load_question_set())
    assert report["failures"] == 1 and report["evaluated_examples"] == 3
    assert report["per_label"][SAD]["recall"] == 0.0


def test_dead_server_stops_the_run(tmp_path, ollama):
    ollama.respond = lambda body: (500, {})
    dev = "".join(f"Text {i}.\t27\tid{i}\n" for i in range(20))
    with pytest.raises(ConnectionError, match="in a row"):
        evaluate_reference(_load(tmp_path, dev=dev), ollama.adapter(), load_question_set())
    assert len(ollama.posts) == reference_datasets.MAX_CONSECUTIVE_FAILURES


def test_sampling_is_reproducible_and_bounded(tmp_path, ollama):
    reference = _load(tmp_path)
    for _ in range(2):
        evaluate_reference(reference, ollama.adapter(), load_question_set(), mode="screen_only", sample=2, seed=3)
    sent = [body["state"] for _, body in ollama.posts]
    assert len(sent) == 4 and sent[:2] == sent[2:]
    with pytest.raises(ValueError, match="sample"):
        evaluate_reference(reference, ollama.adapter(), load_question_set(), sample=4)


def test_real_texts_only_go_to_a_local_model(tmp_path):
    adapter = ScriptedAdapter()
    with pytest.raises(PermissionError, match="local"):
        evaluate_reference(_load(tmp_path), adapter, load_question_set())
    assert adapter.bodies == []


def test_command_writes_a_report(tmp_path, ollama, monkeypatch):
    directory, mapping = _dataset(tmp_path)
    original = load_goemotions
    monkeypatch.setattr(reference_datasets, "load_goemotions", lambda path, split: original(path, split, mapping))
    monkeypatch.setattr(sys, "argv", ["psychbench", "decision-evaluate", "--data-dir", str(directory), "--split", "test",
                                      "--model", "tiny", "--endpoint", ollama.url, "--out", str(tmp_path / "r.json")])
    cli.main()
    assert json.loads((tmp_path / "r.json").read_text())["evaluated_examples"] == 2
