import json
import sqlite3

import pytest
from jsonschema import Draft202012Validator

from psychbench.generator import CONDITIONS, generate
from psychbench.validation import CASE_SCHEMA, validate_cases, validate_run


def test_generate_paired_conditions_and_private_store_separation(tmp_path):
    run = generate(7, 3, tmp_path / "run-a", texts_per_person=2)
    tasks_dir = run / "candidate" / "tasks"
    expected = 3 * (2 + 1) * len(CONDITIONS)
    assert validate_cases(tasks_dir) == expected

    tasks = [json.loads(path.read_text()) for path in tasks_dir.glob("*.json")]
    Draft202012Validator(CASE_SCHEMA).validate(tasks[0])
    assert all("person_id" not in task for task in tasks)
    assert all("case_family_id" not in task for task in tasks)
    assert all("condition" not in task for task in tasks)
    assert all("generator_version" not in task for task in tasks)
    assert all("seed" not in task for task in tasks)
    assert all(set(task) == {"schema_version", "task_id", "task_type", "texts", "visible_metadata", "language", "instruction"} for task in tasks)

    with sqlite3.connect(run / "oracle" / "oracle.sqlite") as oracle:
        profile_count = oracle.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        intent_count = oracle.execute("SELECT COUNT(*) FROM generation_intents").fetchone()[0]
        linkage_count = oracle.execute("SELECT COUNT(*) FROM task_linkage").fetchone()[0]
    assert profile_count == 3
    assert intent_count == 6
    assert linkage_count == expected
    assert validate_run(run)["candidate_task_count"] == expected


def test_generation_refuses_to_overwrite_and_preserves_existing_run(tmp_path):
    run = generate(11, 1, tmp_path / "run", texts_per_person=1, include_all_conditions=False)
    sentinel = run / "sentinel.txt"
    sentinel.write_text("keep me")
    with pytest.raises(FileExistsError):
        generate(12, 2, run, texts_per_person=2)
    assert sentinel.read_text() == "keep me"
    assert len(list((run / "candidate" / "tasks").glob("*.json"))) == 2


def test_dataset_content_is_reproducible_but_opaque_ids_are_per_run(tmp_path):
    run_a = generate(23, 2, tmp_path / "a", texts_per_person=2)
    run_b = generate(23, 2, tmp_path / "b", texts_per_person=2)
    manifest_a = json.loads((run_a / "generation_manifest.json").read_text())
    manifest_b = json.loads((run_b / "generation_manifest.json").read_text())
    assert manifest_a["dataset_content_sha256"] == manifest_b["dataset_content_sha256"]

    task_a = json.loads(next((run_a / "candidate" / "tasks").glob("*.json")).read_text())
    task_b = json.loads(next((run_b / "candidate" / "tasks").glob("*.json")).read_text())
    assert task_a["task_id"] != task_b["task_id"]


def test_metadata_conditions_are_real_transformations_and_hidden(tmp_path):
    run = generate(31, 1, tmp_path / "metadata", texts_per_person=2)
    with sqlite3.connect(run / "oracle" / "oracle.sqlite") as oracle:
        rows = oracle.execute(
            "SELECT l.condition, a.true_metadata_json, a.visible_metadata_json, a.transformation_audit_json "
            "FROM metadata_audit a JOIN task_linkage l ON a.task_id=l.task_id"
        ).fetchall()
    by_condition = {condition: (json.loads(true), json.loads(visible), json.loads(audit)) for condition, true, visible, audit in rows}
    assert set(by_condition) == set(CONDITIONS)
    true_metadata = by_condition["contextual"][0]
    assert by_condition["text_only"][1] == {}
    assert set(by_condition["minimal"][1]).issubset({"relative_time_gaps_weeks"})
    assert by_condition["contextual"][1] == true_metadata
    assert by_condition["incomplete"][2]["withheld_fields"]
    assert by_condition["noisy"][1] != true_metadata
    assert by_condition["noisy"][2]["transformations"][0]["reason"] == "plausible_metadata_noise"
    assert by_condition["misleading"][1] != true_metadata
    assert by_condition["misleading"][2]["transformations"][0]["reason"] == "deliberately_contradictory_context"

    # Candidate data has no explicit condition name or condition identifier.
    for path in (run / "candidate" / "tasks").glob("*.json"):
        task = json.loads(path.read_text())
        assert "condition" not in task
        assert "case_family_id" not in task


def test_candidate_text_aliases_do_not_repeat_across_task_exposures(tmp_path):
    run = generate(42, 1, tmp_path / "aliases", texts_per_person=2)
    all_aliases = []
    for path in (run / "candidate" / "tasks").glob("*.json"):
        task = json.loads(path.read_text())
        all_aliases.extend(text["text_id"] for text in task["texts"])
    assert len(all_aliases) == len(set(all_aliases))


def test_validate_run_detects_tampered_candidate_payload(tmp_path):
    run = generate(9, 1, tmp_path / "tamper", texts_per_person=1, include_all_conditions=False)
    task_path = next((run / "candidate" / "tasks").glob("*.json"))
    task = json.loads(task_path.read_text())
    task["condition"] = "text_only"
    task_path.write_text(json.dumps(task))
    with pytest.raises(Exception):
        validate_run(run)
