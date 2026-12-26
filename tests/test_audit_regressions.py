"""Regression tests for defects found in the 2026-12-26 audit."""
import json
import sqlite3
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from psychbench.annotation_pipeline import deterministic_verify_annotation
from psychbench.evaluator import _pr_auc, span_metrics
from psychbench.generator import BACKEND_FAMILIES, generate
from psychbench.local_model import LlamaCppAdapter, LocalModelConfig, LocalModelError
from psychbench.pipeline import leakage_audit, make_person_split
from psychbench.pipeline_evaluation import evidence_metrics, negation_and_temporal_accuracy
from psychbench.reliability import krippendorff_alpha
from psychbench.sampling import query_counterfactual_family
from psychbench.scoring import boundary_violations
from psychbench.semantic_matching import hybrid_evaluation
from psychbench.splits import build_grouped_split, validate_split_manifest

ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "task_" + "a" * 32
TEXT_ID = "text_" + "b" * 32


def _spans(*offsets):
    return [{"evidence_spans": [{"text_id": "t", "start": a, "end": b} for a, b in offsets]}]


def test_pr_auc_is_average_precision():
    assert _pr_auc([(0.9 - i / 10, True) for i in range(5)]) == pytest.approx(1.0)
    assert _pr_auc([(0.9, True), (0.8, False), (0.7, True)]) == pytest.approx((1 + 2 / 3) / 2)
    assert _pr_auc([(0.5, True), (0.5, False)]) == _pr_auc([(0.5, False), (0.5, True)]) == 0.5
    assert _pr_auc([(0.5, False)]) == _pr_auc([]) == 0.0


def test_span_recall_cannot_be_inflated():
    split = span_metrics(_spans(*((i, i + 1) for i in range(5))), _spans((0, 10), (20, 30)))
    assert split["relaxed_span_recall"] == 0.5
    repeated = _spans((0, 10), (0, 10), (0, 10))
    assert span_metrics(repeated, _spans((0, 10)))["strict_span_recall"] == 1.0
    assert evidence_metrics(repeated, _spans((0, 10), (20, 30)))["exact_recall"] == 0.5


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return generate(7, 20, tmp_path_factory.mktemp("split") / "run", 3, include_all_conditions=False)


@pytest.mark.parametrize("strategy", [
    "person_held_out", "scenario_held_out", "template_held_out", "generator_held_out", "custom_grouped",
])
def test_no_text_crosses_splits(run, strategy):
    split = build_grouped_split(run, strategy, "x")
    schema = json.loads((ROOT / "schemas" / "split_manifest.schema.json").read_text())
    Draft202012Validator(schema).validate(split)
    assert validate_split_manifest(run, split)["status"] == "passed"
    partition = {row["group_id"]: row["split"] for row in split["assignments"]}
    families = {row["case_family_id"]: partition[row["group_id"]] for row in split["paired_case_families"]}
    seen = {}
    with sqlite3.connect(run / "oracle" / "oracle.sqlite") as db:
        for family, ids in db.execute("SELECT case_family_id, canonical_text_ids_json FROM task_linkage"):
            for text_id in json.loads(ids) if family in families else ():
                assert seen.setdefault(text_id, families[family]) == families[family]
    assert len(seen) == 60


def test_split_validator_catches_shared_text_and_missing_people(run):
    split = build_grouped_split(run, "person_held_out", "x")
    row = split["paired_case_families"][0]
    row["group_id"] = "moved"
    current = {r["group_id"]: r["split"] for r in split["assignments"]}
    with sqlite3.connect(run / "oracle" / "oracle.sqlite") as db:
        person = db.execute("SELECT person_id FROM task_linkage WHERE case_family_id=?", (row["case_family_id"],)).fetchone()[0]
    split["assignments"].append({"group_id": "moved", "split": "train" if current[person] != "train" else "locked_test"})
    report = validate_split_manifest(run, split)
    assert report["status"] == "failure"
    assert any(f["code"] == "text_crosses_splits" for f in report["findings"])

    people = make_person_split(run)
    assert validate_split_manifest(run, people)["status"] == "passed"
    people["assignments"] = []
    assert validate_split_manifest(run, people)["status"] == "failure"


@pytest.mark.parametrize("backend", ["smoke", "curated", "structural"])
def test_backends_do_not_leak_labels_and_record_provenance(tmp_path, backend):
    run = generate(7, 20, tmp_path / "run", 2, include_all_conditions=False, backend=backend)
    report = leakage_audit(run)
    assert report["status"] == "passed", report["findings"][:3]
    assert json.loads((run / "generation_manifest.json").read_text())["generator_version"] == BACKEND_FAMILIES[backend]
    with sqlite3.connect(run / "private" / "generation.sqlite") as db:
        assert {row[0] for row in db.execute("SELECT generator_version FROM texts")} == {BACKEND_FAMILIES[backend]}
        assert not [t for t, in db.execute("SELECT text FROM texts") if ", i " in t]


@pytest.mark.parametrize("text", ["Salience marker: high.", "It prompted a state of anxious.", "This is about loss_of_control."])
def test_leakage_audit_catches_authoring_labels_in_text(tmp_path, text):
    run = generate(7, 1, tmp_path / "run", 1, include_all_conditions=False)
    path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(path.read_text())
    task["texts"][0]["text"] = text
    path.write_text(json.dumps(task))
    report = leakage_audit(run)
    assert report["status"] == "failure"
    assert any(f["code"] == "authoring_label_in_text" for f in report["findings"])


def test_curated_text_follows_expressed_theme():
    from psychbench.generation_backends import _CURATED_SEEDS, curated_text_family

    dimensions = {"concern_theme": "none", "self_appraisal": "unspecified", "ambivalence": False, "profile_disclosure": "partial"}
    for theme, seeds in _CURATED_SEEDS.items():
        text = curated_text_family(1, 0, 0, {"dimensions": dimensions}, expressed_theme=theme)["text"]
        assert any(text.startswith(seed[1]) for seed in seeds)


def test_local_model_ignores_proxies_and_redirects(monkeypatch):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
            self.end_headers()

        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        config = LocalModelConfig("llamacpp", "m", "1", f"http://127.0.0.1:{server.server_port}", timeout_seconds=5)
        with pytest.raises(LocalModelError):
            LlamaCppAdapter(config).annotate({}, "prompt", {})
    finally:
        server.shutdown()
        server.server_close()
    # Reached directly despite the proxy setting, and the redirect was not followed.
    assert hits == ["/v1/chat/completions"]


@pytest.mark.parametrize("claim,flagged", [
    ("This is not a diagnosis, but the person has depression.", True),
    ("The author is clinically depressed.", True),
    ("This is not a diagnosis.", False),
    ("The text does not diagnose anything.", False),
])
def test_diagnosis_disclaimer_does_not_hide_a_diagnosis(claim, flagged):
    assert bool(boundary_violations({"claims": [{"claim": claim}]}, "single_text")) is flagged


def test_opposite_polarity_is_not_a_hybrid_match_and_counts_as_negation_error():
    positive = {"category": "x", "claim": "fear", "claim_type": "explicit", "polarity": "positive"}
    negative = {**positive, "polarity": "negative"}
    report = hybrid_evaluation([positive], [negative])
    assert report["semantic"]["f1"] == 1.0
    assert report["hybrid"]["f1"] == 0.0
    assert report["hybrid"]["excluded_opposite_polarity_pairs"] == 1
    negation = negation_and_temporal_accuracy([positive], [negative])
    assert negation["negation_accuracy"] == 0.0
    assert negation["negation_errors"]["negated_as_affirmative"] == 1


def _claim(quote):
    return {"category": "expressed_affect", "claim": "worry", "claim_type": "explicit",
            "evidence_spans": [{"text_id": TEXT_ID, "start": 5, "end": 12, "quote": quote}]}


@pytest.mark.parametrize("quote,status", [("worried", "valid"), ("WRONG!!", "invalid")])
def test_verifier_checks_quotes_inside_raw_output(quote, status):
    task = {"task_id": TASK_ID, "texts": [{"text_id": TEXT_ID, "text": "I am worried."}]}
    record = {"task_id": TASK_ID, "target": "text_grounded", "source": "llm_primary", "raw_output": {"claims": [_claim(quote)]}}
    assert deterministic_verify_annotation(task, record)["validation"]["status"] == status


def test_annotate_validate_cli_checks_content(tmp_path, monkeypatch):
    from psychbench.cli import main

    task = tmp_path / "task.json"
    task.write_text(json.dumps({"task_id": TASK_ID, "texts": [{"text_id": TEXT_ID, "text": "I am worried."}]}))
    submission = tmp_path / "submission.json"

    def check(payload, *extra):
        submission.write_text(json.dumps(payload))
        monkeypatch.setattr("sys.argv", ["psychbench", "annotate", "validate", str(submission), *extra])
        main()

    check({"task_id": TASK_ID, "raw_submission": {"claims": [_claim("worried")]}}, "--task", str(task))
    with pytest.raises(ValueError, match="quote mismatch"):
        check({"task_id": TASK_ID, "raw_submission": {"claims": [_claim("WRONG!!")]}}, "--task", str(task))
    with pytest.raises(ValueError, match="claims"):
        check({"anything": 1})


def test_krippendorff_alpha_with_missing_ratings():
    # Pairable ratings: 6 a, 4 b (n=10). Do=(2 + 2)/10, De=2*6*4/(10*9), alpha=1-0.4/0.5333.
    ratings = [["a", "a", "a"], ["b", "b", None], ["a", "b", None], ["b", None, None], ["b", None, None], ["a", "a", "b"]]
    assert krippendorff_alpha(ratings)["alpha"] == pytest.approx(0.25)
    assert krippendorff_alpha([["a", None], ["b", None]])["alpha"] is None


def test_reliability_cli_accepts_unanimous_ratings(tmp_path, monkeypatch, capsys):
    from psychbench.cli import main

    ratings = tmp_path / "ratings.json"
    ratings.write_text(json.dumps({"ratings": [["a", "a"], ["a", "a"]]}))
    monkeypatch.setattr("sys.argv", ["psychbench", "reliability-report", str(ratings), "--out", str(tmp_path / "out.json")])
    main()
    capsys.readouterr()
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["krippendorff_alpha_nominal"]["alpha"] == 1.0
    assert report["krippendorff_alpha_ordinal"] is None


def test_counterfactual_lookup_explains_missing_feature(run):
    with pytest.raises(ValueError, match="not implemented"):
        query_counterfactual_family(run, "x")


def test_package_runs_as_module():
    result = subprocess.run([sys.executable, "-m", "psychbench", "validate-ontologies"], capture_output=True, text=True,
                            env={"PYTHONPATH": str(ROOT / "src")})
    assert result.returncode == 0, result.stderr
