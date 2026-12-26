import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from psychbench.local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    ModelUnavailableError,
    TimeoutFailureError,
)
from psychbench.ollama_decisions import (
    DecisionModelLimits,
    DecisionQuestion,
    InputTooLargeError,
    OllamaDecisionAdapter,
    OllamaDecisionConfig,
    RemoteModelError,
)

TASK = {
    "task_id": "task_" + "a" * 32,
    "texts": [{"text_id": "text_" + "b" * 32, "text": "I am worried today."}],
    "visible_metadata": {"domains": ["work"]},
}
LOCAL = {"name": "tiny:latest", "model": "tiny:latest", "digest": "abc", "capabilities": ["decision"],
         "details": {"quantization_level": "Q4"}}


def _good_answer(question):
    if question["type"] == "noul":
        return {"type": "noul", "noul": 0.9}
    if question["type"] == "choice":
        keys = list(question["criteria"])
        rest = 0.2 / (len(keys) - 1)
        return {"type": "choice", "choice": keys[0], "confidence": 0.5,
                "probabilities": {key: 0.8 if key == keys[0] else rest for key in keys}}
    return {"type": "score", "score": 0.75, "confidence": 0.2, "legend": {},
            "probabilities": {str(i): [0.25, 0.75][i] if i < 2 else 0.0 for i in range(len(question["criteria"]))}}


class FakeOllama:
    """A real loopback HTTP server, so the transport is tested as well."""

    def __init__(self):
        self.models = [dict(LOCAL)]
        self.posts = []
        self.respond = lambda body: {
            "model": body["model"],
            # Reversed on purpose: answers are matched by name, not by position.
            "answers": {key: _good_answer(q) for key, q in reversed(body["questions"].items())},
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        fake = self

        class Handler(BaseHTTPRequestHandler):
            wbufsize = -1  # Headers and body in one packet; otherwise each answer waits about 40 ms.

            def _send(self, payload):
                status, payload = payload if isinstance(payload, tuple) else (200, payload)
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "/stolen")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def do_GET(self):
                self._send({"models": fake.models} if self.path == "/api/tags" else (404, {}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.posts.append((self.path, body))
                try:
                    self._send(fake.respond(body))
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def adapter(self, **options):
        return OllamaDecisionAdapter(OllamaDecisionConfig(**{"model": "tiny", "endpoint": self.url, "timeout_seconds": 5, **options}))


@pytest.fixture
def ollama():
    fake = FakeOllama()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _noul(name="q"):
    return DecisionQuestion(name, "noul", "Is worry expressed?", {"true": "Yes", "false": "No"}, label_id="anxious", ontology_version="1")


CHOICE = DecisionQuestion("c", "choice", "Which?", {"accept": None, "reject": "No support"})
SCORE = DecisionQuestion("s", "score", "How direct?", ["none", "some", "full"])


def test_all_types_are_returned_in_question_order_with_provenance(ollama):
    result = ollama.adapter().evaluate(TASK, [_noul("a"), _noul("b"), CHOICE, SCORE])
    a, b, choice, score = result["answers"]
    assert [row["question_id"] for row in result["answers"]] == ["a", "b", "c", "s"]
    assert a["yes_score"] == b["yes_score"] == 0.9  # independent, not normalized
    assert a["label_id"] == "anxious"
    assert choice["choice"] == "accept" and choice["option_scores"]["accept"] == 0.8
    assert score["expected_level"] == 0.75 and set(score["level_scores"]) == {"0", "1", "2"}
    assert all(row["calibrated"] is False for row in result["answers"])
    assert result["model"] == {"provider": "ollama", "model": "tiny:latest", "digest": "abc", "quantization": "Q4", "parameter_size": None}
    assert json.loads(result["requests"][0]["raw_response"])["answers"]


def test_only_visible_text_and_metadata_are_sent(ollama):
    ollama.adapter().evaluate({**TASK, "intended_profile": "PRIVATE", "case_family_id": "PRIVATE"}, [_noul()])
    path, body = ollama.posts[0]
    assert path == "/v1/systemone"
    assert body["state"] == {"texts": ["I am worried today."], "visible_metadata": {"domains": ["work"]}}
    assert "PRIVATE" not in json.dumps(body) and TASK["task_id"] not in json.dumps(body)


@pytest.mark.parametrize("model", ["clef:cloud", "gpt-oss:120b-cloud", "x:CLOUD"])
def test_cloud_names_are_refused(model):
    with pytest.raises(RemoteModelError):
        OllamaDecisionConfig(model=model)


@pytest.mark.parametrize("change,error", [
    ({"remote_host": "https://ollama.com:443"}, RemoteModelError),
    ({"remote_model": "clef"}, RemoteModelError),
    ({"digest": ""}, InvalidResponseError),
    ({"capabilities": ["completion"]}, ModelUnavailableError),
    ({"capabilities": None}, ModelUnavailableError),
    ({"name": "other:latest", "model": "other:latest"}, ModelUnavailableError),
])
def test_no_text_is_sent_unless_the_model_is_verified_local(ollama, change, error):
    ollama.models = [{**LOCAL, **change}]
    with pytest.raises(error):
        ollama.adapter().evaluate(TASK, [_noul()])
    assert ollama.posts == []


def test_digest_pin_and_model_change_during_run(ollama):
    with pytest.raises(ModelUnavailableError, match="digest"):
        ollama.adapter(expected_digest="other").evaluate(TASK, [_noul()])
    assert ollama.posts == []
    normal = ollama.respond

    def swap(body):
        ollama.models = [{**LOCAL, "digest": "new"}]
        return normal(body)

    ollama.respond = swap
    with pytest.raises(ModelUnavailableError, match="changed"):
        ollama.adapter(limits=DecisionModelLimits(max_questions=1)).evaluate(TASK, [_noul("a"), _noul("b")])
    assert len(ollama.posts) == 1


@pytest.mark.parametrize("endpoint,error", [
    ("http://example.com:11434", PermissionError),
    ("https://ollama.com", PermissionError),
    ("http://127.0.0.1@example.com", PermissionError),
    ("http://user:pw@127.0.0.1:11434", ValueError),
    ("http://127.0.0.1:11434/proxy", ValueError),
    ("file:///etc/passwd", ValueError),
])
def test_unsafe_endpoints_are_refused(endpoint, error):
    with pytest.raises(error):
        OllamaDecisionConfig(model="tiny", endpoint=endpoint)


def test_proxy_settings_are_ignored_and_redirects_refused(ollama, monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    assert ollama.adapter().evaluate(TASK, [_noul()])["answers"]
    ollama.respond = lambda body: (302, {})
    with pytest.raises(ConnectionFailureError):
        ollama.adapter().evaluate(TASK, [_noul()])
    assert {path for path, _ in ollama.posts} == {"/v1/systemone"}


def test_questions_are_split_deterministically(ollama):
    questions = [_noul(f"q{i}") for i in range(130)]
    result = ollama.adapter().evaluate(TASK, questions)
    assert [len(row["question_ids"]) for row in result["requests"]] == [64, 64, 2]
    assert [row["question_id"] for row in result["answers"]] == [q.question_id for q in questions]


def test_large_requests_are_split_or_refused_by_size(ollama):
    big = [DecisionQuestion(f"q{i}", "noul", "x" * 30_000) for i in range(3)]
    assert len(ollama.adapter().evaluate(TASK, big)["requests"]) == 2
    ollama.posts.clear()
    with pytest.raises(InputTooLargeError):
        ollama.adapter().evaluate(TASK, [DecisionQuestion("q", "noul", "x" * 70_000)])
    assert ollama.posts == []


def test_laya_limits_refuse_input_that_could_be_truncated(ollama):
    ollama.models = [{**LOCAL, "name": "laya:latest", "model": "laya:latest"}]
    adapter = ollama.adapter(model="laya")
    assert adapter.evaluate(TASK, [_noul()])["answers"]
    ollama.posts.clear()
    long_task = {**TASK, "texts": [{"text_id": "t", "text": "word " * 400}]}
    with pytest.raises(InputTooLargeError, match="truncate"):
        adapter.evaluate(long_task, [_noul()])
    with pytest.raises(InputTooLargeError, match="options"):
        adapter.evaluate(TASK, [DecisionQuestion("c", "choice", "?", {str(i): None for i in range(27)})])
    assert ollama.posts == []


def _answers(**answers):
    return {"model": "tiny:latest", "answers": answers}


GOOD = {"type": "noul", "noul": 0.5}


@pytest.mark.parametrize("question,response", [
    (_noul(), _answers()),
    (_noul(), _answers(q=GOOD, extra=GOOD)),
    (_noul(), _answers(q={"type": "choice", "noul": 0.5})),
    (_noul(), _answers(q={"type": "noul", "noul": 1.2})),
    (_noul(), _answers(q={"type": "noul", "noul": True})),
    (_noul(), _answers(q=None)),
    (_noul(), {"model": "other", "answers": {"q": GOOD}}),
    (_noul(), {"answers": {"q": GOOD}}),
    (_noul(), []),
    (_noul(), b"not json"),
    (_noul(), b'{"model":"tiny","answers":{"q":{"type":"noul","noul":NaN}}}'),
    (_noul(), b'{"model":"tiny","answers":{"q":{"type":"noul","noul":0.1},"q":{"type":"noul","noul":0.9}}}'),
    (CHOICE, _answers(c={"type": "choice", "choice": "accept", "confidence": 0.5, "probabilities": {"accept": 1.0}})),
    (CHOICE, _answers(c={"type": "choice", "choice": "accept", "confidence": 0.5, "probabilities": {"accept": 0.9, "reject": 0.9}})),
    (CHOICE, _answers(c={"type": "choice", "choice": "reject", "confidence": 0.5, "probabilities": {"accept": 0.9, "reject": 0.1}})),
    (CHOICE, _answers(c={"type": "choice", "choice": ["accept"], "confidence": 0.5, "probabilities": {"accept": 0.9, "reject": 0.1}})),
    (CHOICE, _answers(c={"type": "choice", "choice": "accept", "probabilities": {"accept": 0.9, "reject": 0.1}})),
    (SCORE, _answers(s={"type": "score", "score": 2.0, "confidence": 0.5, "probabilities": {"0": 1.0, "1": 0.0, "2": 0.0}})),
])
def test_malformed_answers_are_refused(ollama, question, response):
    ollama.respond = lambda body: response
    with pytest.raises(InvalidResponseError):
        ollama.adapter().evaluate(TASK, [question])


@pytest.mark.parametrize("status,error", [(400, ConnectionFailureError), (404, ModelUnavailableError), (413, InputTooLargeError), (500, ConnectionFailureError)])
def test_http_errors_are_explicit_and_not_retried(ollama, status, error):
    ollama.respond = lambda body: (status, {"error": "x"})
    with pytest.raises(error):
        ollama.adapter().evaluate(TASK, [_noul()])
    assert len(ollama.posts) == 1


def test_timeout_and_missing_server_are_explicit(ollama):
    ollama.respond = lambda body: time.sleep(0.6) or {}
    with pytest.raises(TimeoutFailureError):
        ollama.adapter(timeout_seconds=0.2).evaluate(TASK, [_noul()])
    with pytest.raises(ConnectionFailureError):
        ollama.adapter(endpoint="http://127.0.0.1:9").evaluate(TASK, [_noul()])


@pytest.mark.parametrize("arguments", [
    ("bad id", "noul", "x"), ("q", "maybe", "x"), ("q", "noul", " "), ("q", "noul", "x", {"yes": "x"}),
    ("q", "choice", "x", {"only": "one"}), ("q", "choice", "x"), ("q", "score", "x", ["one"]), ("q", "score", "x", "ab"),
])
def test_invalid_questions_are_refused(arguments):
    with pytest.raises(ValueError):
        DecisionQuestion(*arguments)


def test_invalid_evaluations_are_refused(ollama):
    adapter = ollama.adapter()
    for task, questions in ((TASK, []), (TASK, [_noul(), _noul()]), ({"texts": []}, [_noul()]), ({"texts": [{"text": ""}]}, [_noul()])):
        with pytest.raises(ValueError):
            adapter.evaluate(task, questions)
    assert ollama.posts == []


def test_question_hash_changes_with_definition():
    assert _noul().definition_hash() == _noul().definition_hash()
    assert _noul().definition_hash() != DecisionQuestion("q", "noul", "Is worry absent?").definition_hash()
    assert CHOICE.definition_hash() != DecisionQuestion("c", "choice", "Which?", {"reject": "No support", "accept": None}).definition_hash()


@pytest.mark.integration
def test_real_local_ollama_model():
    model = os.environ.get("PSYCHBENCH_OLLAMA_DECISION_MODEL")
    if not model:
        pytest.skip("Set PSYCHBENCH_OLLAMA_DECISION_MODEL to an installed local decision model")
    result = OllamaDecisionAdapter(OllamaDecisionConfig(model=model)).evaluate(TASK, [_noul(), CHOICE, SCORE])
    assert len(result["answers"]) == 3
