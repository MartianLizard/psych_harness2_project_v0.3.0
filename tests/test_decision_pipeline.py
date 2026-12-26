import json

import pytest
import yaml

from psychbench.decision_models import (
    ContentBlockedError,
    DecisionModelLimits,
    InputTooLargeError,
    TypedDecisionAdapter,
)
from psychbench.decision_pipeline import (
    ROOT,
    UnsupportedTaskError,
    decide,
    load_question_set,
    run_decision_pipeline,
    split_sentences,
)
from psychbench.local_model import ConnectionFailureError, ModelUnavailableError

QUESTIONS = load_question_set()
SAD = "expressed_affect.sad"


def make_task(text="I miss her. The day was long."):
    return {"schema_version": "1.0", "task_id": "task_" + "a" * 32, "task_type": "single_text", "language": "en",
            "texts": [{"text_id": "text_" + "b" * 32, "text": text}], "visible_metadata": {}, "instruction": "x"}


class ScriptedAdapter(TypedDecisionAdapter):
    """Answers from a script; records every request body."""

    max_request_bytes = 10**6

    def __init__(self, screen=None, located="s001", status="stated", fail=None):
        self.screen, self.located, self.status = screen or {}, located, status
        self.fail = fail or {}
        self.limits = DecisionModelLimits()
        self.bodies = []
        self.model = {"provider": "scripted", "model": "m", "digest": "1"}

    def identify_model(self):
        return dict(self.model)

    def _encode(self, state, questions):
        return json.dumps({"state": state, "questions": {q.question_id: q.payload() for q in questions}}).encode()

    def _ask(self, body):
        body = json.loads(body)
        self.bodies.append(body)
        if len(self.bodies) in self.fail:
            raise self.fail[len(self.bodies)]
        answers = {}
        for key, question in body["questions"].items():
            if question["type"] == "noul":
                answers[key] = {"type": "noul", "noul": self.screen.get(key.replace("__", "."), 0.0)}
                continue
            choice = self.status if "denied" in question["criteria"] else self.located
            answers[key] = {"type": "choice", "choice": choice, "confidence": 1.0,
                            "probabilities": {option: float(option == choice) for option in question["criteria"]}}
        return {"answers": answers}, "raw"


def run(adapter, task=None, **options):
    result = run_decision_pipeline(task or make_task(), adapter, QUESTIONS, **options)
    return result, {row["label_id"]: row for row in result["labels"]}


@pytest.mark.parametrize("text", [
    "One. Two! Three?", "no full stop", "Dr. Smith left. I stayed.", "😀 I cried. 😢 It hurt…  Then silence.",
    "line one\n\nline two\n", '"I am sad." She left.', "  padded.  ", "3.5 km. Then e.g. rest. End", "He said ok... then went.",
])
def test_spans_are_exact_ordered_and_lose_no_text(text):
    spans = split_sentences(text)
    assert spans and all(text[a:b] == text[a:b].strip() and a < b for a, b in spans)
    assert all(first[1] <= second[0] for first, second in zip(spans, spans[1:]))
    assert "".join("".join(text[a:b].split()) for a, b in spans) == "".join(text.split())


def test_abbreviations_do_not_split_sentences():
    text = "Dr. Smith left. I stayed."
    assert [text[a:b] for a, b in split_sentences(text)] == ["Dr. Smith left.", "I stayed."]


def test_proposed_claim_quotes_the_located_sentence_exactly():
    adapter = ScriptedAdapter({SAD: 0.9}, located="s002")
    result, rows = run(adapter, make_task("😀 A day. I miss her."))
    claim, = result["prediction"]["claims"]
    span, = claim["evidence_spans"]
    assert (claim["category"], claim["subcategory"], claim["confidence"]) == ("expressed_affect", "sad", 0.9)
    assert span["quote"] == "I miss her." == "😀 A day. I miss her."[span["start"]:span["end"]]
    assert rows[SAD]["outcome"] == "proposed"
    assert len(adapter.bodies) == 3
    # Later rounds ask only about labels that are still open.
    assert [len(body["questions"]) for body in adapter.bodies] == [13, 1, 1]


@pytest.mark.parametrize("score,located,status,expected", [
    (0.19, None, None, ("no_label", "below_low_threshold")),
    (0.2, None, None, ("review", "uncertain")),
    (0.79, None, None, ("review", "uncertain")),
    (0.8, "s001", "stated", ("proposed", "stated")),
    (0.9, "unsupported", None, ("review", "no_evidence")),
    (0.9, "s001", "denied", ("no_label", "denied")),
    (0.9, "s001", "hypothetical", ("review", "hypothetical")),
    (0.9, "s001", "other_person", ("review", "other_person")),
    (0.9, "s001", "unclear", ("review", "unclear")),
])
def test_decision_rules_agree_with_the_pipeline(score, located, status, expected):
    assert decide(score, (0.2, 0.8), located, status) == expected
    result, rows = run(ScriptedAdapter({SAD: score}, located or "s001", status or "stated"))
    assert (rows[SAD]["outcome"], rows[SAD]["reason"]) == expected
    assert bool(result["prediction"]["claims"]) is (expected[0] == "proposed")


def test_incomplete_decision_is_never_a_proposal():
    with pytest.raises(ValueError):
        decide(0.9, (0.2, 0.8))
    with pytest.raises(ValueError):
        decide(0.9, (0.2, 0.8), "s001", "something new")


@pytest.mark.parametrize("error,reason", [(InputTooLargeError("x"), "input_too_long"), (ContentBlockedError("x"), "blocked_by_provider")])
@pytest.mark.parametrize("round_number", [1, 2, 3])
def test_unjudged_input_goes_to_review(error, reason, round_number):
    result, rows = run(ScriptedAdapter({SAD: 0.9}, fail={round_number: error}))
    assert (rows[SAD]["outcome"], rows[SAD]["reason"]) == ("review", reason)
    assert result["prediction"]["claims"] == []
    assert all(row["outcome"] for row in rows.values())


@pytest.mark.parametrize("round_number", [1, 2, 3])
def test_server_errors_are_raised(round_number):
    with pytest.raises(ConnectionFailureError):
        run(ScriptedAdapter({SAD: 0.9}, fail={round_number: ConnectionFailureError("down")}))


def test_too_many_sentences_go_to_review():
    _, rows = run(ScriptedAdapter({SAD: 0.9}), make_task("I cry. " * 300))
    assert rows[SAD]["reason"] == "input_too_long"


def test_model_change_between_rounds_is_refused():
    adapter = ScriptedAdapter({SAD: 0.9})
    original = adapter._ask

    def ask(body):
        adapter.model["digest"] += "x"
        return original(body)

    adapter._ask = ask
    with pytest.raises(ModelUnavailableError, match="changed"):
        run(adapter)


def test_private_fields_are_never_sent():
    adapter = ScriptedAdapter({SAD: 0.9})
    run(adapter, {**make_task(), "intended_profile": "PRIVATE"})
    sent = json.dumps(adapter.bodies)
    assert "PRIVATE" not in sent and "task_" not in sent and "text_bbb" not in sent


def test_unsupported_tasks_are_refused():
    with pytest.raises(UnsupportedTaskError):
        run(ScriptedAdapter(), {**make_task(), "task_type": "longitudinal"})


def test_screen_only_mode_asks_once_and_makes_no_claims():
    adapter = ScriptedAdapter({SAD: 0.9})
    result, rows = run(adapter, mode="screen_only")
    assert len(adapter.bodies) == 1 and rows[SAD]["outcome"] == "label_only"
    assert result["prediction"]["claims"] == []


def _write(tmp_path, change):
    data = yaml.safe_load((ROOT / "data" / "decision_questions.yaml").read_text())
    change(data)
    path = tmp_path / "questions.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_thresholds_can_be_set_per_model(tmp_path):
    path = _write(tmp_path, lambda d: d["thresholds"].update(per_model={"scripted:m": {"low": 0.1, "high": 0.3}}))
    questions = load_question_set(path)
    result = run_decision_pipeline(make_task(), ScriptedAdapter({SAD: 0.4}), questions)
    assert result["thresholds"] == {"low": 0.1, "high": 0.3} and result["prediction"]["claims"]


@pytest.mark.parametrize("change", [
    lambda d: d["labels"][0].update(label="invented"),
    lambda d: d["labels"].append(dict(d["labels"][0])),
    lambda d: d["labels"][0].update(question=" "),
    lambda d: d["labels"][0].pop("no"),
    lambda d: d.update(labels=[]),
    lambda d: d.update(ontology_version="99"),
    lambda d: d["thresholds"].update(default={"low": 0.9, "high": 0.1}),
    lambda d: d["thresholds"].update(default={"low": 0.1}),
])
def test_invalid_question_files_are_refused(tmp_path, change):
    with pytest.raises(ValueError):
        load_question_set(_write(tmp_path, change))
