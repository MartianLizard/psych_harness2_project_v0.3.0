import json
import sqlite3
import sys
from dataclasses import replace

import pytest
import yaml

from psychbench import cli
from psychbench.annotation_database import AnnotationDatabase
from psychbench.decision_calibration import CalibrationSet, auroc, fit_calibration, load_calibration, quality
from psychbench.decision_cascade import CHECKS, Cascade, CascadeSettings, judge_verification, run_cascade
from psychbench.decision_config import build_cascade, check_models, load_decision_config
from psychbench.decision_history import adjudicate, current_decisions, disagreements, pending_reviews
from psychbench.decision_pipeline import ROOT, QuestionSet, UnsupportedTaskError, load_question_set
from psychbench.decision_runs import run_cascade_batch
from psychbench.local_model import ConnectionFailureError
from test_decision_pipeline import SAD, ScriptedAdapter, make_task
from test_ollama_decisions import FakeOllama

QUESTIONS = load_question_set()
CALM, REJECTION, BELONGING = "expressed_affect.calm", "concern_themes.rejection", "concern_themes.belonging"
GOOD = {"supported": 0.9, "speaker": 0.9, "context": 0.9, "beyond_evidence": 0.1, "context_missing": 0.1, "competing": 0.1}


class Model(ScriptedAdapter):
    """Scripted model; also answers the verifier's questions."""

    def __init__(self, name, screen=None, checks=None, disposition="accept", **options):
        super().__init__(screen, **options)
        self.model = {"provider": "scripted", "model": name, "digest": name}
        self.checks, self.disposition = {**GOOD, **(checks or {})}, disposition

    def _ask(self, body):
        decoded = json.loads(body)
        if "disposition" not in decoded["questions"]:
            return super()._ask(body)
        self.bodies.append(decoded)
        answers = {key: {"type": "noul", "noul": self.checks[key]} for key in CHECKS}
        options = decoded["questions"]["disposition"]["criteria"]
        answers["disposition"] = {"type": "choice", "choice": self.disposition, "confidence": 1.0,
                                  "probabilities": {key: float(key == self.disposition) for key in options}}
        return {"answers": answers}, "raw"


def run(first, second=None, verifier=None, questions=QUESTIONS, task=None, **options):
    result = run_cascade(task or make_task(), Cascade(first, second, verifier, **options), questions)
    return result, {row["label_id"]: row for row in result["labels"]}


def test_several_labels_can_be_high_and_clear_cases_stay_cheap():
    second, verifier = Model("b"), Model("c")
    result, rows = run(Model("a", {SAD: 0.95, "expressed_affect.anxious": 0.9}), second, verifier)
    assert [rows[key]["screen_score"] for key in (SAD, "expressed_affect.anxious")] == [0.95, 0.9]
    assert len(result["prediction"]["claims"]) == 2
    assert second.bodies == verifier.bodies == []  # clear, not configured as important


def test_second_model_is_blind_and_sees_only_uncertain_or_important_labels():
    first, second = Model("a", {SAD: 0.5, REJECTION: 0.9, CALM: 0.22}), Model("b", {REJECTION: 0.9})
    _, rows = run(first, second)
    asked = second.bodies[0]["questions"]
    assert {key.replace("__", ".") for key in asked} == {SAD, REJECTION, CALM}
    # Same words as the first model saw, and nothing else.
    assert second.bodies[0]["state"] == first.bodies[0]["state"]
    assert all(asked[key] == first.bodies[0]["questions"][key] for key in asked)
    assert rows[REJECTION]["reason"] == "both_models_yes" and rows[REJECTION]["agreement"] == "agree"
    assert rows[SAD]["outcome"] == "review" and rows[SAD]["agreement"] == "disagree"
    assert rows[REJECTION]["screen_score"] == 0.9  # no averaging


def test_disagreement_without_a_verifier_goes_to_a_human():
    _, rows = run(Model("a", {REJECTION: 0.9}), Model("b"))
    assert (rows[REJECTION]["outcome"], rows[REJECTION]["reason"]) == ("review", "models_disagree")
    _, rows = run(Model("a", {REJECTION: 0.9}), Model("b", {REJECTION: 0.9}, located="s002"))
    assert rows[REJECTION]["reason"] == "different_evidence"


@pytest.mark.parametrize("checks,disposition,expected", [
    ({}, "accept", ("proposed", "verified")),
    ({"supported": 0.1}, "reject", ("no_label", "rejected_by_verifier")),
    ({}, "reject", ("review", "verification_unresolved")),  # contradicts itself
    ({"supported": 0.1}, "accept", ("review", "verification_unresolved")),
    ({"speaker": 0.2}, "accept", ("review", "attribution_uncertain")),
    ({"beyond_evidence": 0.8}, "accept", ("review", "goes_beyond_evidence")),
    ({"context_missing": 0.8}, "accept", ("review", "insufficient_evidence")),
    ({"competing": 0.9}, "revise", ("revise", "competing_label")),
    ({}, "revise", ("review", "verification_unresolved")),
    ({}, "human", ("review", "verification_unresolved")),
])
def test_verifier_answers_follow_fixed_rules(checks, disposition, expected):
    assert judge_verification({**GOOD, **checks}, disposition, CascadeSettings()) == expected


def test_verifier_sees_quote_and_alternatives_but_no_scores_and_can_overrule():
    verifier = Model("c", checks={"supported": 0.1}, disposition="reject")
    _, rows = run(Model("a", {REJECTION: 0.93}), Model("b"), verifier)
    assert rows[REJECTION]["outcome"] == "no_label"
    sent = json.dumps(verifier.bodies)
    assert "I miss her." in sent and "belonging" in sent
    assert "0.93" not in sent and "task_" not in sent


def test_second_models_proposal_is_verified_with_its_own_evidence():
    result, rows = run(Model("a", {SAD: 0.5}), Model("b", {SAD: 0.9}, located="s002"), Model("c"))
    assert rows[SAD]["reason"] == "verified" and rows[SAD]["source_role"] == "secondary"
    assert result["prediction"]["claims"][0]["evidence_spans"][0]["quote"] == "The day was long."


def _small(*names, **changes):
    labels = tuple(replace(label, **changes.get(label.label, {})) for label in QUESTIONS.labels if label.label_id in names)
    kept = {label.label_id for label in labels}
    labels = tuple(replace(label, related=tuple(r for r in label.related if r in kept)) for label in labels)
    return replace(QUESTIONS, labels=labels)


def test_correction_uses_only_ontology_labels_and_needs_evidence():
    revise = {"checks": {"competing": 0.9}, "disposition": "revise"}
    questions = _small(REJECTION, BELONGING)
    _, rows = run(Model("a", {REJECTION: 0.9, BELONGING: 0.9}), Model("b", {BELONGING: 0.9}), Model("c", **revise), questions)
    assert rows[REJECTION]["reason"] == "better_label_found" and rows[REJECTION]["alternatives"] == [BELONGING]
    assert rows[BELONGING]["outcome"] == "proposed"
    _, rows = run(Model("a", {REJECTION: 0.9}), Model("b"), Model("c", **revise), questions)
    assert (rows[REJECTION]["outcome"], rows[REJECTION]["reason"]) == ("review", "no_better_label_found")


@pytest.mark.parametrize("second_score,reason", [(0.9, "correction_confirmed"), (0.0, "correction_unresolved")])
def test_correction_asks_a_label_that_retrieval_skipped(monkeypatch, second_score, reason):
    questions = _small(REJECTION, BELONGING)
    monkeypatch.setattr("psychbench.decision_cascade.retrieve_labels", lambda *a, **k: (
        questions.select({REJECTION}), {"reasons": {REJECTION: "similarity"}, "fallback": None, "scores": {}, "model": None, "not_screened": [BELONGING]}))
    _, rows = run(Model("a", {REJECTION: 0.9, BELONGING: 0.9}), Model("b", {BELONGING: second_score}),
                  Model("c", checks={"competing": 0.9}, disposition="revise"), questions)
    assert rows[BELONGING]["reason"] == reason
    assert rows[REJECTION]["outcome"] == ("no_label" if second_score else "review")


def test_labels_skipped_by_retrieval_are_never_reported_as_no(monkeypatch):
    monkeypatch.setattr("psychbench.decision_cascade.retrieve_labels", lambda *a, **k: (
        QUESTIONS.select({SAD}), {"reasons": {SAD: "similarity"}, "fallback": None, "scores": {}, "model": None, "not_screened": []}))
    _, rows = run(Model("a", {SAD: 0.9}))
    assert rows[SAD]["outcome"] == "proposed" and rows[CALM]["outcome"] == "not_screened"


def test_exclusive_labels_cannot_both_be_proposed():
    questions = _small(SAD, CALM, calm={"exclusive_with": (SAD,)})
    _, rows = run(Model("a", {SAD: 0.9, CALM: 0.9}), questions=questions)
    assert {row["reason"] for row in rows.values()} == {"mutually_exclusive_labels"}
    assert {row["outcome"] for row in rows.values()} == {"review"}


def test_a_model_cannot_check_itself_and_lineage_is_reported():
    with pytest.raises(ValueError, match="same model"):
        run(Model("a"), Model("a"))
    for lineages, expected in (({"primary": "x", "secondary": "y"}, True), ({"primary": "x", "secondary": "x"}, False), ({"primary": "x", "secondary": None}, False)):
        assert run(Model("a"), Model("b"), lineages=lineages)[0]["models_independent"] is expected


def test_unsupported_tasks_and_server_errors_give_no_result():
    adapter = Model("a", {SAD: 0.5})
    with pytest.raises(UnsupportedTaskError):
        run(adapter, task={**make_task(), "task_type": "longitudinal"})
    assert adapter.bodies == []
    with pytest.raises(ConnectionFailureError):
        run(adapter, Model("b", fail={1: ConnectionFailureError("down")}))


# --- history and human review

def _batch(path, second=None, verifier=None, first=None):
    cascade = Cascade(first or Model("a", {SAD: 0.9, REJECTION: 0.9}), second or Model("b"), verifier)
    return run_cascade_batch(path, [make_task()], cascade, QUESTIONS, config_sha256="c")


def test_history_links_every_step_and_cannot_be_changed(tmp_path):
    path = tmp_path / "a.sqlite"
    report = _batch(path, verifier=Model("c", checks={"speaker": 0.1}))
    assert report["failed"] == 0 and report["passed"] == 1, report["failures"]
    with AnnotationDatabase(path) as db:
        events = {row["event_id"]: dict(row) for row in db.connection.execute("SELECT * FROM decision_events")}
        final = next(e for e in events.values() if e["event_type"] == "arbitration" and e["label_id"] == REJECTION)
        chain, event = [], final
        while event:
            chain.append(event["event_type"])
            event = events.get(event["parent_event_id"])
        assert chain[0] == "arbitration" and chain[1:3] == ["verification", "model_call"] and chain[-1] == "retrieval"
        assert "label_prediction" in chain
        assert sum(e["event_type"] == "arbitration" for e in events.values()) == 13
        calls = [e for e in events.values() if e["event_type"] == "model_call"]
        assert calls and all(e["input_sha256"] and e["output_sha256"] and json.loads(e["model_json"])["digest"] for e in calls)
        assert all(e["ontology_version"] and e["question_version"] and e["created_at"] for e in events.values())
        for statement in ("UPDATE decision_events SET status='x'", "DELETE FROM decision_events"):
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                db.connection.execute(statement)


def test_human_decisions_are_added_without_changing_the_machine_decision(tmp_path):
    path = tmp_path / "a.sqlite"
    _batch(path)
    with AnnotationDatabase(path) as db:
        assert [event["label_id"] for event in disagreements(db)] == [REJECTION]
        item, = pending_reviews(db)
        assert item["quote"] == "I miss her." and "score" not in json.dumps(item)
        options = {"adjudicator": "judge-1", "rationale": "Clear from the text."}
        for wrong in ({"decision": "replace"}, {"decision": "accept", "replacement": SAD}, {"decision": "replace", "replacement": "invented.label"},
                      {"decision": "replace", "replacement": REJECTION}, {"decision": "accept", "rationale": " "}, {"decision": "gold"}):
            with pytest.raises(ValueError):
                adjudicate(db, item["event_id"], QUESTIONS, **{**options, **wrong})
        first = adjudicate(db, item["event_id"], QUESTIONS, decision="accept", **options)
        assert pending_reviews(db) == []
        with pytest.raises(ValueError, match="already reviewed"):
            adjudicate(db, item["event_id"], QUESTIONS, decision="reject", **options)
        adjudicate(db, item["event_id"], QUESTIONS, decision="replace", replacement=BELONGING, supersede=True, **options)
        current = current_decisions(db, item["task_id"])[REJECTION]
        assert current["status"] == "replace" and current["payload"]["supersedes"] == first
        machine = db.connection.execute("SELECT status FROM decision_events WHERE event_id=?", (item["event_id"],)).fetchone()
        assert machine["status"] == "review"
    _batch(path)  # A new machine run does not replace the human decision.
    with AnnotationDatabase(path) as db:
        assert current_decisions(db, item["task_id"])[REJECTION]["status"] == "replace"


def test_failed_history_write_leaves_no_annotation(tmp_path, monkeypatch):
    def broken(*args):
        raise RuntimeError("disk")
    monkeypatch.setattr("psychbench.decision_runs.record_cascade", broken)
    path = tmp_path / "a.sqlite"
    assert _batch(path)["failed"] == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT (SELECT COUNT(*) FROM annotations), (SELECT COUNT(*) FROM decision_events)").fetchone() == (0, 0)


def test_version_five_database_is_upgraded_and_keeps_its_data(tmp_path, monkeypatch):
    path = tmp_path / "a.sqlite"
    monkeypatch.setattr("psychbench.annotation_database.SCHEMA_VERSION", 5)
    with AnnotationDatabase(path) as db:
        db.add_task(make_task())
    monkeypatch.undo()
    with AnnotationDatabase(path) as db:
        assert db.connection.execute("SELECT COUNT(*) FROM annotation_tasks").fetchone()[0] == 1
        assert db.connection.execute("SELECT COUNT(*) FROM decision_events").fetchone()[0] == 0


# --- calibration

def test_calibration_is_fitted_on_dev_and_bound_to_model_and_questions(tmp_path):
    model = {"model": "m", "digest": "1"}
    scores = {SAD: [0.9] * 100 + [0.1] * 100, CALM: [0.5] * 200}
    actual = {SAD: [True] * 60 + [False] * 40 + [False] * 100, CALM: [True] + [False] * 199}
    fit, skipped = fit_calibration(model, QUESTIONS, scores, actual, split_id="x:dev")
    path = tmp_path / "c.json"
    path.write_text(json.dumps(fit.data))
    loaded = load_calibration(path)
    assert loaded.apply(model, QUESTIONS, SAD, 0.9) == 0.6 and loaded.apply(model, QUESTIONS, SAD, 0.1) == 0.0
    assert set(skipped) == {CALM} and loaded.apply(model, QUESTIONS, CALM, 0.5) is None
    assert loaded.apply({"model": "m", "digest": "2"}, QUESTIONS, SAD, 0.9) is None
    assert loaded.apply(model, replace(QUESTIONS, content_sha256="other"), SAD, 0.9) is None
    with pytest.raises(ValueError, match="dev"):
        fit_calibration(model, QUESTIONS, scores, actual, split_id="x:test")
    _, rows = run(Model("a", {SAD: 0.9}), calibration=CalibrationSet({**fit.data, "models": {"a@a": fit.data["models"]["m@1"]}}))
    assert rows[SAD]["screen_score"] == 0.9 and rows[SAD]["calibrated_score"] == 0.6


def test_quality_measures_match_hand_worked_values():
    assert auroc([0.9, 0.4, 0.4, 0.1], [True, True, False, False]) == 0.875
    assert auroc([0.5], [True]) is None
    result = quality([0.8, 0.2], [True, False])
    assert result["brier"] == pytest.approx(0.04) and result["expected_calibration_error"] == pytest.approx(0.2)


# --- configuration and commands

def _config(tmp_path, change=lambda data: None):
    data = yaml.safe_load((ROOT / "configs" / "decision_pipeline.yaml").read_text())
    change(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("change", [
    lambda d: d.update(extra=1), lambda d: d["roles"].update(primary=None), lambda d: d["roles"].update(primary="unknown"),
    lambda d: d["roles"].update(secondary=d["roles"]["primary"]), lambda d: d.update(endpoint="http://example.com"),
    lambda d: d["decision_models"]["d1"].update(model="d1:cloud"), lambda d: d["retrieval"].update(top_k=0),
    lambda d: d["verification"].update(minimum_support=2), lambda d: d["embedding"].update(active="unknown"),
    lambda d: d["routing"].update(always_second_opinion=["traits"]), lambda d: d["retrieval"].update(include_related="no"),
])
def test_bad_configuration_is_refused(tmp_path, change):
    with pytest.raises((ValueError, PermissionError)):
        load_decision_config(_config(tmp_path, change))


def test_shipped_configuration_runs_without_a_verifier(tmp_path):
    config = load_decision_config()
    assert set(build_cascade(config).adapters) == {"primary", "secondary"}
    assert set(build_cascade(config, "primary").adapters) == {"primary"}
    # An experiment named "cascade" must not silently run without its verifier.
    with pytest.raises(ValueError, match="verifier"):
        build_cascade(config, "cascade")
    full = load_decision_config(_config(tmp_path, lambda data: data["roles"].update(verifier="pplx-decider-flash")))
    assert set(build_cascade(full, "cascade").adapters) == set(build_cascade(full).adapters) == {"primary", "secondary", "verifier"}
    assert build_cascade(config).embedder is None and not build_cascade(config).independent()


def _cli(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["psychbench", *map(str, arguments)])
    cli.main()


def test_commands_run_the_whole_path(tmp_path, monkeypatch, capsys):
    from psychbench.generator import generate
    fake = FakeOllama()
    names = {"d3:2b": "1", "tev1:4b-q4_K_M": "2"}
    fake.models = [{"name": name, "model": name, "digest": digest, "capabilities": ["decision"]} for name, digest in names.items()]
    config = _config(tmp_path, lambda data: data.update(endpoint=fake.url))
    good = fake.respond

    def respond(body):
        answer = good(body)
        if body["model"].startswith("d3"):  # The second model says no to everything.
            for item in answer["answers"].values():
                if item["type"] == "noul":
                    item["noul"] = 0.0
        for key, question in body["questions"].items():
            if question["type"] == "choice" and "stated" in question["criteria"]:
                answer["answers"][key].update(choice="stated", probabilities={o: float(o == "stated") for o in question["criteria"]})
        return answer

    fake.respond = respond
    try:
        run_dir = generate(7, 1, tmp_path / "run", 2)
        database = tmp_path / "a.sqlite"
        _cli(monkeypatch, "decision", "models", "--config", config)
        ready = {item["model"] for item in json.loads(capsys.readouterr().out)["models"] if item["ready"]}
        assert ready == set(names)
        assert fake.posts == []  # checking sends no text
        _cli(monkeypatch, "annotate", "decision-run", run_dir, "--cascade", "--config", config, "--database", database, "--out", tmp_path / "r.json")
        assert json.loads((tmp_path / "r.json").read_text())["failed"] == 0
        sent = json.dumps(fake.posts)
        capsys.readouterr()
        _cli(monkeypatch, "decision", "reviews", "--database", database)
        reviews = json.loads(capsys.readouterr().out)
        assert reviews
        assert not any(item["task_id"] in sent for item in reviews)
        _cli(monkeypatch, "decision", "adjudicate", reviews[0]["event_id"], "--database", database, "--adjudicator", "j1", "--decision", "reject", "--rationale", "No support")
        capsys.readouterr()
        _cli(monkeypatch, "decision", "reviews", "--database", database)
        assert len(json.loads(capsys.readouterr().out)) == len(reviews) - 1
        _cli(monkeypatch, "decision", "disagreements", "--database", database)
        assert json.loads(capsys.readouterr().out)
        with pytest.raises((SystemExit, ValueError)):
            _cli(monkeypatch, "decision", "reviews", "--database", tmp_path / "missing.sqlite")
        assert not (tmp_path / "missing.sqlite").exists()
        with pytest.raises((SystemExit, ValueError)):
            _cli(monkeypatch, "annotate", "decision-run", run_dir, "--cascade", "--provider", "gemini", "--database", database, "--out", tmp_path / "x.json")
    finally:
        fake.server.shutdown()
        fake.server.server_close()
