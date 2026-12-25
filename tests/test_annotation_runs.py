import pytest

from psychbench.annotation_database import AnnotationDatabase
from psychbench.annotation_runs import run_local_batch
from psychbench.cli import build_parser
from psychbench.local_model import LocalModelConfig


def _task():
    return {"task_id": "task_" + "a" * 32, "task_type": "single_text", "texts": [{"text_id": "text_" + "b" * 32, "text": "I feel worried today."}], "visible_metadata": {}}


def test_verify_cli_parser_accepts_run_status_export():
    parser = build_parser()
    run = parser.parse_args(["verify", "run", "/tmp/run", "--database", "/tmp/a.sqlite", "--model-id", "verifier-local", "--out", "/tmp/result.json"])
    assert run.verify_cmd == "run"
    status = parser.parse_args(["verify", "status", "batch-1", "--database", "/tmp/a.sqlite"])
    assert status.verify_cmd == "status"


def test_model_batch_records_failures_without_silently_marking_verified(tmp_path):
    db_path = tmp_path / "annotations.sqlite"
    primary = LocalModelConfig(provider="llamacpp", model_id="missing-primary", model_version="1", endpoint="http://127.0.0.1:1", timeout_seconds=0.01)
    verifier = LocalModelConfig(provider="llamacpp", model_id="missing-verifier", model_version="1", endpoint="http://127.0.0.1:1", timeout_seconds=0.01)
    report = run_local_batch(db_path, [_task()], stage="verify", primary_config=primary, verifier_config=verifier, retries=0)
    assert report["status"] == "completed_with_errors"
    assert report["failed"] == 1

    with AnnotationDatabase(db_path) as db:
        status = db.batch_status(report["batch_run_id"])
        assert status["run"]["run_type"] == "verify-batch"
        assert status["results"][0]["status"] == "failed"
        assert status["results"][0]["error_type"]
