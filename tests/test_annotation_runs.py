import json

import pytest

from psychbench.annotation_database import AnnotationDatabase
from psychbench.annotation_runs import run_local_batch
from psychbench.cli import build_parser
from psychbench.local_model import ConnectionFailureError, LocalModelConfig


def _task():
    return {"task_id": "task_" + "a" * 32, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}}


def test_verify_and_primary_annotation_cli_parsers():
    parser = build_parser()
    verify = parser.parse_args(["verify", "run", "/tmp/run", "--database", "/tmp/a.sqlite", "--model-id", "verifier-local", "--out", "/tmp/result.json"])
    assert verify.verify_cmd == "run"
    status = parser.parse_args(["verify", "status", "batch-1", "--database", "/tmp/a.sqlite"])
    assert status.verify_cmd == "status"
    primary = parser.parse_args(["annotate", "machine-run", "/tmp/run", "--database", "/tmp/a.sqlite", "--model-id", "primary-local", "--out", "/tmp/primary.json"])
    assert primary.annotate_cmd == "machine-run"
    assert primary.timeout == 60.0


def test_primary_annotation_cli_persists_machine_output_and_run_provenance(tmp_path, monkeypatch, capsys):
    from psychbench.cli import main

    run_path = tmp_path / "generated-run"
    tasks_dir = run_path / "candidate" / "tasks"
    tasks_dir.mkdir(parents=True)
    task = _task()
    (tasks_dir / "task.json").write_text(json.dumps(task), encoding="utf-8")
    database_path = tmp_path / "annotations.sqlite"
    report_path = tmp_path / "primary-report.json"

    class FakeAdapter:
        def __init__(self, config):
            self.config = config

        def annotate(self, candidate_task, prompt, schema):
            output = {
                "schema_version": "1.0",
                "task_id": candidate_task["task_id"],
                "claims": [],
                "overall_uncertainty": "insufficient_evidence",
            }
            return {"output": output, "raw_output": json.dumps(output)}

    monkeypatch.setattr("psychbench.annotation_runs.LlamaCppAdapter", FakeAdapter)
    monkeypatch.setattr("sys.argv", [
        "psychbench", "annotate", "machine-run", str(run_path),
        "--database", str(database_path), "--model-id", "fixture-primary",
        "--model-version", "test-v1", "--retries", "0", "--out", str(report_path),
    ])
    main()
    capsys.readouterr()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert report["passed"] == 1
    assert report["failed"] == 0
    assert report["annotation_run_id"]
    with AnnotationDatabase(database_path) as db:
        annotation = db.export_annotations()[0]
        batch = db.batch_status(report["batch_run_id"])
        run = db.connection.execute(
            "SELECT status, model_version_json, prompt_version_json FROM annotation_runs WHERE run_id=?",
            (report["annotation_run_id"],),
        ).fetchone()
    assert annotation["run_id"] == report["annotation_run_id"]
    assert annotation["annotator_type"] == "machine"
    assert annotation["model_id"] == "fixture-primary"
    assert json.loads(annotation["uncertainty_json"])["calibrated"] is False
    assert batch["results"][0]["status"] == "passed"
    assert json.loads(batch["results"][0]["raw_output"])["task_id"] == task["task_id"]
    assert run["status"] == "completed"
    assert json.loads(run["model_version_json"])["primary"]["model_version"] == "test-v1"


def test_primary_batch_counts_only_actual_model_retries(tmp_path, monkeypatch):
    attempts = {"count": 0}

    class FlakyAdapter:
        def __init__(self, config):
            self.config = config

        def annotate(self, candidate_task, prompt, schema):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ConnectionFailureError("temporary server connection failure")
            output = {
                "schema_version": "1.0",
                "task_id": candidate_task["task_id"],
                "claims": [],
                "overall_uncertainty": "insufficient_evidence",
            }
            return {"output": output, "raw_output": json.dumps(output)}

    monkeypatch.setattr("psychbench.annotation_runs.LlamaCppAdapter", FlakyAdapter)
    config = LocalModelConfig(provider="llamacpp", model_id="primary-local", model_version="v1", endpoint="http://127.0.0.1:8080")
    database_path = tmp_path / "annotations.sqlite"
    report = run_local_batch(database_path, [_task()], stage="primary", primary_config=config, retries=2)

    assert report["retry_attempts"] == 1
    assert attempts["count"] == 2
    with AnnotationDatabase(database_path) as db:
        assert db.connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 1
        result = db.batch_status(report["batch_run_id"])["results"][0]
        assert result["attempts"] == 2
        assert result["status"] == "passed"


def test_verifier_uses_machine_primary_not_newer_human_annotation(tmp_path, monkeypatch):
    from psychbench.annotation_runs import run_local_batch

    task = _task()
    database_path = tmp_path / "annotations.sqlite"
    machine_output = {"claims": [{"claim": "machine primary"}]}
    human_output = {"claims": [{"claim": "newer human annotation"}]}
    with AnnotationDatabase(database_path) as db:
        db.add_task(task)
        machine_id = db.submit_annotation(
            task["task_id"], "local-primary", "machine", "llm_primary", "text_grounded",
            machine_output, model_id="primary-local",
        )
        db.submit_annotation(task["task_id"], "human-a", "human", "human", "text_grounded", human_output)

    seen = {}
    class FakeAdapter:
        def __init__(self, config):
            self.config = config

        def verify(self, candidate_task, proposed, prompt, schema):
            seen["proposed"] = proposed
            return {"output": {
                "verification_status": "supported",
                "claim_result": "supported",
                "issues": [],
                "explanation": "Supported by the supplied candidate text.",
                "relevant_evidence": [],
                "confidence": 0.8,
                "verifier_model": {
                    "model_id": self.config.model_id,
                    "model_version": self.config.model_version,
                    "provider": "llamacpp",
                },
                "prompt_version": "verifier-prompt-v1",
                "abstained": False,
            }, "raw_output": "{}"}

    monkeypatch.setattr("psychbench.annotation_runs.LlamaCppAdapter", FakeAdapter)
    primary = LocalModelConfig(provider="llamacpp", model_id="primary-local", model_version="v1", endpoint="http://127.0.0.1:8080")
    verifier = LocalModelConfig(provider="llamacpp", model_id="verifier-local", model_version="v1", endpoint="http://127.0.0.1:8080")
    report = run_local_batch(database_path, [task], stage="verify", primary_config=primary, verifier_config=verifier, retries=0)

    assert seen["proposed"] == machine_output
    with AnnotationDatabase(database_path) as db:
        batch = db.batch_status(report["batch_run_id"])
        assert batch["results"][0]["annotation_id"] == machine_id
        assert batch["results"][0]["verification_id"]
    primary_models = json.loads(batch["run"]["primary_model_json"])
    assert primary_models["selection"] == "latest_machine_primary_per_task"
    assert primary_models["annotations"][task["task_id"]]["model_id"] == "primary-local"


def test_model_batch_records_failures_without_silently_marking_verified(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    verifier = LocalModelConfig(provider="llamacpp", model_id="missing-verifier", model_version="1", endpoint="http://127.0.0.1:1", timeout_seconds=0.01)
    report = run_local_batch(db_path, [_task()], stage="verify", primary_config=None, verifier_config=verifier, retries=0)
    assert report["status"] == "completed_with_errors"
    assert report["failed"] == 1

    with AnnotationDatabase(db_path) as db:
        status = db.batch_status(report["batch_run_id"])
        assert status["run"]["run_type"] == "verify-batch"
        assert status["results"][0]["status"] == "failed"
        assert status["results"][0]["error_type"]
