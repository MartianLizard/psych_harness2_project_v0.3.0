import json
import sqlite3
import sys

import pytest

from psychbench import cli
from psychbench.decision_pipeline import load_question_set
from psychbench.decision_runs import load_candidate_tasks, run_decision_batch
from psychbench.generator import generate
from test_decision_pipeline import SAD, ScriptedAdapter, make_task
from test_ollama_decisions import FakeOllama


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return generate(7, 1, tmp_path_factory.mktemp("decision") / "run", 2)


def _cli(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["psychbench", *map(str, arguments)])
    cli.main()


def test_command_saves_proposals_that_can_be_exported(run_dir, tmp_path, monkeypatch):
    fake = FakeOllama()
    try:
        database, out, export = tmp_path / "a.sqlite", tmp_path / "report.json", tmp_path / "export.json"
        _cli(monkeypatch, "annotate", "decision-run", run_dir, "--database", database, "--model", "tiny", "--endpoint", fake.url, "--out", out)
        _cli(monkeypatch, "annotate", "export-results", "--database", database, "--out", export)
    finally:
        fake.server.shutdown()
        fake.server.server_close()
    report = json.loads(out.read_text())
    tasks = {task["task_id"]: task for task in load_candidate_tasks(run_dir)}
    assert report["failed"] == 0 and report["passed"] >= 1 and report["skipped"] >= 1
    assert report["passed"] + report["skipped"] == len(tasks)
    # The simulated server always picks the first status option, "denied".
    assert report["label_outcomes"] == {"no_label": 13 * report["passed"]}
    records = json.loads(export.read_text())["annotations"]
    assert len(records) == report["passed"]
    assert {record["annotation_source"] for record in records} == {"decision_model"}
    assert {record["model_version"] for record in records} == {"abc"}
    oracle_text = json.dumps(fake.posts)
    assert not any(task_id in oracle_text for task_id in tasks)


def test_trace_and_quotes_are_stored(tmp_path):
    database = tmp_path / "a.sqlite"
    report = run_decision_batch(database, [make_task()], ScriptedAdapter({SAD: 0.9, "expressed_affect.anxious": 0.5}), load_question_set())
    assert [item["label_id"] for item in report["proposals"]] == [SAD]
    assert [item["reason"] for item in report["review_items"]] == ["uncertain"]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT quote FROM evidence_spans").fetchall() == [("I miss her.",)]
        trace = json.loads(db.execute("SELECT raw_output FROM model_batch_results").fetchone()[0])
        assert "not_calibrated" in db.execute("SELECT uncertainty_json FROM annotations").fetchone()[0]
    assert len(trace["rounds"]) == 3 and len(trace["labels"]) == 13 and trace["model"]["digest"] == "1"


def test_failures_are_reported_and_exit_nonzero(run_dir, tmp_path, monkeypatch):
    fake = FakeOllama()
    fake.respond = lambda body: (500, {})
    try:
        out = tmp_path / "report.json"
        with pytest.raises(SystemExit) as error:
            _cli(monkeypatch, "annotate", "decision-run", run_dir, "--database", tmp_path / "a.sqlite", "--model", "tiny", "--endpoint", fake.url, "--out", out)
    finally:
        fake.server.shutdown()
        fake.server.server_close()
    report = json.loads(out.read_text())
    assert error.value.code == 1 and report["passed"] == 0 and report["failed"] >= 1
    assert report["proposals"] == report["review_items"] == [] and report["status"] == "completed_with_errors"


def test_unavailable_model_writes_nothing(tmp_path):
    adapter = ScriptedAdapter()
    adapter.identify_model = lambda: (_ for _ in ()).throw(PermissionError("remote"))
    with pytest.raises(PermissionError):
        run_decision_batch(tmp_path / "a.sqlite", [make_task()], adapter, load_question_set())
    assert not (tmp_path / "a.sqlite").exists()
