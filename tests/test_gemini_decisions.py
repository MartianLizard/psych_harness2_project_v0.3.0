import json
import shutil
import sqlite3
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from psychbench import cli, gemini_decisions
from psychbench.config import load_project_config
from psychbench.decision_models import ContentBlockedError, DecisionQuestion
from psychbench.decision_pipeline import load_question_set, run_decision_pipeline
from psychbench.decision_runs import run_decision_batch
from psychbench.gemini_decisions import GeminiDecisionAdapter
from psychbench.generator import generate
from psychbench.local_model import (
    ConnectionFailureError,
    InvalidResponseError,
    ModelUnavailableError,
)
from test_decision_pipeline import SAD, ScriptedAdapter, make_task

ROOT = Path(__file__).resolve().parents[1]
KEY = "test-key-" + "x" * 30
QUESTION = DecisionQuestion("q", "noul", "Is it?", {"true": "Yes", "false": "No"})


class FakeGoogle:
    def __init__(self):
        self.requests = []
        # A scripted model shared with the other adapter tests.
        self.script = ScriptedAdapter({SAD: 0.9, "expressed_affect.anxious": 0.5})
        self.respond = self.answer
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, {name.lower(): value for name, value in self.headers.items()}, body))
                status, payload = fake.respond(body)
                raw = json.dumps(payload).encode()
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", "/stolen")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def answer(self, body):
        response, _ = self.script._ask(json.dumps(body).encode())
        return 200, {**response, "usage": {"total_input_tokens": 100}}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return generate(7, 1, tmp_path_factory.mktemp("gemini") / "run", 2)


@pytest.fixture
def google(monkeypatch):
    fake = FakeGoogle()
    monkeypatch.setattr(gemini_decisions, "ENDPOINT", f"http://127.0.0.1:{fake.server.server_port}/v1beta/decisions")
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture
def enabled(tmp_path):
    return _project(tmp_path, True)


def _project(tmp_path, value):
    root = tmp_path / "project"
    shutil.copytree(ROOT / "configs", root / "configs")
    path = root / "configs" / "safety.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "gemini_synthetic_decisions_enabled": value}))
    return root


def _adapter(run_dir, root, **options):
    return GeminiDecisionAdapter(run_dir, **{"allow_cloud": True, "max_tasks": 1000, "project_root": root, "timeout_seconds": 5, **options})


def _single(adapter):
    return next(task for task in adapter.tasks if task["task_type"] == "single_text")


def test_shipped_configuration_keeps_gemini_locked(run_dir, google):
    assert load_project_config().safety["gemini_synthetic_decisions_enabled"] is False
    with pytest.raises(PermissionError, match="safety.yaml"):
        _adapter(run_dir, None)


@pytest.mark.parametrize("options,match", [
    ({"allow_cloud": False}, "consent"), ({"allow_cloud": "yes"}, "consent"),
    ({"max_tasks": None}, "limit"), ({"max_tasks": 0}, "limit"), ({"max_tasks": 1}, "more than"),
])
def test_each_missing_consent_blocks_everything(run_dir, google, enabled, options, match):
    with pytest.raises(PermissionError, match=match):
        _adapter(run_dir, enabled, **options)
    assert google.requests == []


@pytest.mark.parametrize("key", ["", "short", KEY + "\nX-Evil: 1"])
def test_missing_or_malformed_key_is_refused_without_repeating_it(run_dir, google, enabled, monkeypatch, key):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(PermissionError) as error:
        _adapter(run_dir, enabled)
    assert not key or key not in str(error.value)
    assert google.requests == []


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_setting_must_be_a_real_boolean(tmp_path, value):
    with pytest.raises(PermissionError, match="true or false"):
        load_project_config(_project(tmp_path, value))


def test_edited_or_foreign_runs_are_refused(run_dir, google, enabled, tmp_path):
    edited = tmp_path / "edited"
    shutil.copytree(run_dir, edited)
    path = next(path for path in sorted((edited / "candidate" / "tasks").glob("*.json")))
    path.chmod(0o600)
    task = json.loads(path.read_text())
    task["texts"][0]["text"] = "A real person's words."
    path.write_text(json.dumps(task))
    foreign = tmp_path / "foreign" / "candidate" / "tasks"
    foreign.mkdir(parents=True)
    (foreign / path.name).write_text(json.dumps(task))
    for run_path in (edited, tmp_path / "foreign"):
        with pytest.raises(ValueError):
            _adapter(run_path, enabled)
    assert google.requests == []


def test_unlocked_adapter_still_refuses_other_texts(run_dir, google, enabled):
    adapter = _adapter(run_dir, enabled)
    with pytest.raises(PermissionError, match="validated synthetic run"):
        adapter.evaluate(make_task("Text from another dataset."), [QUESTION])
    task = _single(adapter)
    with pytest.raises(PermissionError):
        adapter.evaluate({**task, "visible_metadata": {"note": "added"}}, [QUESTION])
    assert google.requests == []


def test_request_has_the_documented_shape_and_no_private_fields(run_dir, google, enabled):
    adapter = _adapter(run_dir, enabled)
    task = _single(adapter)
    adapter.evaluate({**task, "intended_profile": "PRIVATE"}, [QUESTION])
    (path, headers, body), = google.requests
    assert path == "/v1beta/decisions" and headers["x-goog-api-key"] == KEY
    assert set(body) == {"model", "input", "questions"} and body["model"] == "gemini-decision-2"
    assert json.loads(body["input"])["texts"] == [task["texts"][0]["text"]]
    assert body["questions"]["q"]["criteria"] == {"true_description": "Yes", "false_description": "No"}
    assert "PRIVATE" not in json.dumps(body) and task["task_id"] not in json.dumps(body)


def test_official_example_answers_are_accepted(run_dir, google, enabled):
    adapter = _adapter(run_dir, enabled)
    score = {"type": "score", "score": 1.12, "legend": {}, "probabilities": {"0": 0.03, "1": 0.83, "2": 0.15}, "confidence": 0.73}
    choice = {"type": "choice", "choice": "billing", "confidence": 0.99,
              "probabilities": {"billing": 0.99, "shipping": 0.004, "other": 0.003, "technical": 0.002}}
    google.respond = lambda body: (200, {"answers": {"s": score, "c": choice}, "usage": {"total_input_tokens": 100}})
    result = adapter.evaluate(_single(adapter), [
        DecisionQuestion("s", "score", "How severe?", ["a", "b", "c"]),
        DecisionQuestion("c", "choice", "Which?", {"billing": None, "technical": "t", "shipping": "s", "other": "o"}),
    ])
    assert [row["calibrated"] for row in result["answers"]] == [False, False]
    assert google.requests[0][2]["questions"]["c"]["criteria"]["billing"] == ""


def test_both_providers_give_equal_results_for_equal_answers(run_dir, google, enabled):
    adapter = _adapter(run_dir, enabled)
    task, questions = _single(adapter), load_question_set()
    cloud = run_decision_pipeline(task, adapter, questions)
    local = run_decision_pipeline(task, ScriptedAdapter({SAD: 0.9, "expressed_affect.anxious": 0.5}), questions)
    assert cloud["prediction"] == local["prediction"] and cloud["labels"] == local["labels"]
    assert cloud["prediction"]["claims"]


@pytest.mark.parametrize("status,payload,error", [
    (400, {"error": {"code": "safety", "message": KEY}}, ContentBlockedError),
    (400, {"error": {"code": "invalid", "message": KEY}}, ConnectionFailureError),
    (400, ["odd"], ConnectionFailureError),
    (403, {"error": {"message": KEY}}, ModelUnavailableError),
    (404, {}, ModelUnavailableError),
    (429, {}, ConnectionFailureError),
    (500, {}, ConnectionFailureError),
    (302, {}, ConnectionFailureError),
    (200, {"model": "other", "answers": {}}, InvalidResponseError),
    (200, {"answers": {}}, InvalidResponseError),
])
def test_errors_are_mapped_without_retry_or_key(run_dir, google, enabled, status, payload, error):
    adapter = _adapter(run_dir, enabled)
    google.respond = lambda body: (status, payload)
    with pytest.raises(error) as caught:
        adapter.evaluate(_single(adapter), [QUESTION])
    assert KEY not in str(caught.value) and KEY not in repr(adapter)
    assert len(google.requests) == 1


def test_batch_stores_tokens_but_never_the_key(run_dir, google, enabled, tmp_path):
    adapter = _adapter(run_dir, enabled)
    database = tmp_path / "a.sqlite"
    report = run_decision_batch(database, adapter.tasks, adapter, load_question_set())
    assert report["failed"] == 0 and report["input_tokens"] == 100 * len(google.requests)
    assert KEY not in json.dumps(report) and KEY.encode() not in database.read_bytes()
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT DISTINCT model_version FROM annotations").fetchall() == [("unversioned",)]


@pytest.mark.parametrize("arguments,error", [
    (["--provider", "gemini", "--allow-cloud", "--max-tasks", "9"], PermissionError),
    (["--provider", "gemini", "--model", "other"], ValueError),
    (["--provider", "ollama", "--model", "tiny", "--allow-cloud"], ValueError),
    (["--provider", "ollama"], ValueError),
])
def test_command_refuses_unsafe_or_mixed_options(run_dir, google, tmp_path, monkeypatch, arguments, error):
    monkeypatch.setattr(sys, "argv", ["psychbench", "annotate", "decision-run", str(run_dir), "--database", str(tmp_path / "a.sqlite"),
                                      "--out", str(tmp_path / "o.json"), *arguments])
    with pytest.raises(error):
        cli.main()
    assert google.requests == [] and not (tmp_path / "a.sqlite").exists()
