"""Schema and run-integrity validation for trusted local workflows."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, validate


def _content_fingerprint(records: list[dict[str, Any]]) -> str:
    import hashlib
    normalized: list[dict[str, Any]] = []
    for record in records:
        item = {key: value for key, value in record.items() if key != "task_id"}
        item["texts"] = [
            {**text, "text_id": f"TEXT-{index}"}
            for index, text in enumerate(item["texts"])
        ]
        normalized.append(item)
    normalized.sort(key=lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    raw = json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


ROOT = Path(__file__).resolve().parents[2]
def _load_schema(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))


CASE_SCHEMA = _load_schema("case.schema.json")
PRED_SCHEMA = _load_schema("prediction.schema.json")
PROFILE_SCHEMA = _load_schema("profile.schema.json")
SCENARIO_SCHEMA = _load_schema("scenario.schema.json")
TEXT_SCHEMA = _load_schema("text.schema.json")
INTENT_SCHEMA = _load_schema("generation_intent.schema.json")
METADATA_AUDIT_SCHEMA = _load_schema("metadata_condition.schema.json")


def validate_cases(path: str | Path) -> int:
    case_path = Path(path)
    files = sorted(case_path.glob("*.json"))
    if case_path.is_symlink():
        raise ValueError(f"Candidate task directory must not be a symlink: {case_path}")
    if not files:
        raise ValueError(f"No candidate task JSON files found in {case_path}")
    unexpected = [path for path in case_path.iterdir() if path.is_symlink() or path.suffix != ".json" or not path.is_file()]
    if unexpected:
        raise ValueError(f"Unexpected or symlinked candidate task entries: {unexpected}")
    validator = Draft202012Validator(CASE_SCHEMA)
    seen_ids: set[str] = set()
    for file_path in files:
        if file_path.is_symlink():
            raise ValueError(f"Candidate task file must not be a symlink: {file_path}")
        obj = json.loads(file_path.read_text(encoding="utf-8"))
        validator.validate(obj)
        task_id = obj["task_id"]
        if task_id in seen_ids:
            raise ValueError(f"Duplicate candidate task ID: {task_id}")
        seen_ids.add(task_id)
        if file_path.stem != task_id:
            raise ValueError(f"Candidate task filename does not match task_id: {file_path}")
        text_ids = [text["text_id"] for text in obj["texts"]]
        if len(text_ids) != len(set(text_ids)):
            raise ValueError(f"Duplicate text alias inside candidate task: {task_id}")
    return len(files)


def validate_prediction(obj: dict[str, Any]) -> None:
    validate(obj, PRED_SCHEMA)


def validate_prediction_for_task(prediction: dict[str, Any], task: dict[str, Any]) -> None:
    """Validate prediction schema, task binding and exact evidence offsets.

    Offsets are zero-based, half-open Unicode code-point offsets, matching Python
    string slicing. This checks structure and quotation integrity, not semantics.
    """
    validate_prediction(prediction)
    if prediction["task_id"] != task["task_id"]:
        raise ValueError("Prediction task_id does not match the candidate task")
    texts = {text["text_id"]: text["text"] for text in task["texts"]}
    for claim_index, claim in enumerate(prediction["claims"]):
        for span_index, span in enumerate(claim["evidence_spans"]):
            text_id = span["text_id"]
            if text_id not in texts:
                raise ValueError(f"Claim {claim_index} evidence span {span_index} references text outside this task")
            source_text = texts[text_id]
            start, end = span["start"], span["end"]
            if not (0 <= start < end <= len(source_text)):
                raise ValueError(f"Claim {claim_index} evidence span {span_index} has out-of-range offsets")
            if source_text[start:end] != span["quote"]:
                raise ValueError(f"Claim {claim_index} evidence span {span_index} quote does not match its offsets")


def validate_run(path: str | Path) -> dict[str, Any]:
    """Validate candidate exports and required private stores in a trusted process."""
    run_dir = Path(path)
    if run_dir.is_symlink():
        raise ValueError(f"Run directory must not be a symlink: {run_dir}")
    manifest_path = run_dir / "generation_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"Missing or unsafe generation manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidate_root = run_dir / "candidate"
    tasks_dir = candidate_root / "tasks"
    if candidate_root.is_symlink() or tasks_dir.is_symlink():
        raise ValueError("Candidate export directories must not be symlinks")
    unexpected_candidate_entries = {entry.name for entry in candidate_root.iterdir()} - {"README.md", "tasks"}
    if unexpected_candidate_entries:
        raise ValueError(f"Unexpected candidate export entries: {sorted(unexpected_candidate_entries)}")
    count = validate_cases(tasks_dir)
    if count != manifest.get("candidate_task_count"):
        raise ValueError(f"Manifest says {manifest.get('candidate_task_count')} tasks but found {count}")

    generation_db = run_dir / "private" / "generation.sqlite"
    oracle_db = run_dir / "oracle" / "oracle.sqlite"
    if (run_dir / "private").is_symlink() or (run_dir / "oracle").is_symlink():
        raise ValueError("Private/oracle directories must not be symlinks")
    for db_path in (generation_db, oracle_db):
        if db_path.is_symlink() or not db_path.is_file():
            raise ValueError(f"Missing private database: {db_path}")
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise ValueError(f"SQLite integrity check failed for {db_path}: {integrity}")
            foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
            if foreign_key_errors:
                raise ValueError(f"SQLite foreign-key check failed for {db_path}: {foreign_key_errors[:5]}")

    # Private directories/databases must not be world-readable on POSIX systems.
    if os.name == "posix":
        for private_path in (run_dir / "private", run_dir / "oracle", generation_db, oracle_db):
            if private_path.stat().st_mode & 0o077:
                raise PermissionError(f"Private path has group/world permissions: {private_path}")

    tasks: dict[str, dict[str, Any]] = {}
    all_text_aliases: set[str] = set()
    for task_file in tasks_dir.glob("*.json"):
        task = json.loads(task_file.read_text(encoding="utf-8"))
        tasks[task["task_id"]] = task
        for text in task["texts"]:
            if text["text_id"] in all_text_aliases:
                raise ValueError("A candidate text alias is reused across task exposures")
            all_text_aliases.add(text["text_id"])

    with sqlite3.connect(f"file:{oracle_db}?mode=ro", uri=True) as oracle, sqlite3.connect(f"file:{generation_db}?mode=ro", uri=True) as generation:
        profile_count = oracle.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
        intent_count = oracle.execute("SELECT COUNT(*) FROM generation_intents").fetchone()[0]
        text_count = generation.execute("SELECT COUNT(*) FROM texts").fetchone()[0]
        person_count = generation.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
        if profile_count != manifest.get("people_count") or person_count != profile_count:
            raise ValueError("Generation/oracle person counts do not match the manifest")
        if intent_count != text_count:
            raise ValueError("Generation intent count does not match canonical text count")
        if "profiles" in {row[0] for row in generation.execute("SELECT name FROM sqlite_master WHERE type='table'")}:
            raise ValueError("Hidden profiles must not be stored in the generation database")

        for profile_json, in oracle.execute("SELECT profile_json FROM profiles"):
            validate(json.loads(profile_json), PROFILE_SCHEMA)
        for intent_json, in oracle.execute("SELECT intent_json FROM generation_intents"):
            validate(json.loads(intent_json), INTENT_SCHEMA)
        for scenario_id, description, domain in generation.execute("SELECT scenario_id, description, domain FROM scenarios"):
            validate({"scenario_id": scenario_id, "description": description, "domain": domain}, SCENARIO_SCHEMA)
        for row in generation.execute("SELECT text_id, person_id, scenario_id, sequence_index, relative_day, source_genre, domain, text, generator_version FROM texts"):
            text_record = {
                "text_id": row[0], "person_id": row[1], "scenario_id": row[2],
                "sequence_index": row[3], "relative_day": row[4], "source_genre": row[5],
                "domain": row[6], "text": row[7], "generator_version": row[8],
            }
            validate(text_record, TEXT_SCHEMA)

        linkage_rows = oracle.execute(
            "SELECT task_id, canonical_task_id, case_family_id, condition, task_type FROM task_linkage"
        ).fetchall()
        linkage_by_task = {row[0]: row for row in linkage_rows}
        if len(linkage_by_task) != count:
            raise ValueError("Oracle linkage count does not match candidate task count")
        if set(tasks) != set(linkage_by_task):
            raise ValueError("Candidate/oracle task linkage is inconsistent")

        expected_conditions = set(manifest["conditions_generated"])
        family_conditions: dict[str, set[str]] = {}
        family_true_metadata: dict[str, set[str]] = {}
        fingerprint_records: list[dict[str, Any]] = []
        for task_id, task in tasks.items():
            _, _, family_id, condition, task_type = linkage_by_task[task_id]
            family_conditions.setdefault(family_id, set()).add(condition)
            if task["task_type"] != task_type:
                raise ValueError(f"Candidate task type differs from oracle linkage: {task_id}")
            audit_row = oracle.execute(
                "SELECT true_metadata_json, visible_metadata_json FROM metadata_audit WHERE task_id=?",
                (task_id,),
            ).fetchone()
            if audit_row is None:
                raise ValueError(f"Missing private metadata audit for task {task_id}")
            true_metadata_json, visible_metadata_json = audit_row
            audit_detail = oracle.execute(
                "SELECT transformation_audit_json FROM metadata_audit WHERE task_id=?", (task_id,)
            ).fetchone()[0]
            validate({
                "task_id": task_id,
                "canonical_task_id": linkage_by_task[task_id][1],
                "case_family_id": family_id,
                "condition": condition,
                "true_metadata": json.loads(true_metadata_json),
                "visible_metadata": json.loads(visible_metadata_json),
                "transformation_audit": json.loads(audit_detail),
            }, METADATA_AUDIT_SCHEMA)
            family_true_metadata.setdefault(family_id, set()).add(true_metadata_json)
            if task["visible_metadata"] != json.loads(visible_metadata_json):
                raise ValueError(f"Candidate metadata differs from private condition record: {task_id}")
            fingerprint_records.append(task)

            canonical_text_ids = json.loads(oracle.execute(
                "SELECT canonical_text_ids_json FROM task_linkage WHERE task_id=?", (task_id,)
            ).fetchone()[0])
            alias_rows = oracle.execute(
                "SELECT canonical_id FROM aliases WHERE kind='text' AND opaque_id IN ({})".format(",".join("?" for _ in task["texts"])),
                [text["text_id"] for text in task["texts"]],
            ).fetchall()
            alias_canonical_ids = [row[0] for row in alias_rows]
            if set(alias_canonical_ids) != set(canonical_text_ids) or len(alias_canonical_ids) != len(canonical_text_ids):
                raise ValueError(f"Candidate text alias mapping is inconsistent: {task_id}")

        for family_id, conditions in family_conditions.items():
            if conditions != expected_conditions:
                raise ValueError(f"Incomplete paired conditions for private case family {family_id}")
            if len(family_true_metadata[family_id]) != 1:
                raise ValueError(f"Underlying true metadata differs across paired conditions: {family_id}")

    actual_fingerprint = _content_fingerprint(fingerprint_records)
    if actual_fingerprint != manifest.get("dataset_content_sha256"):
        raise ValueError("Candidate content fingerprint does not match generation manifest")

    return {
        "candidate_task_count": count,
        "run_id": manifest.get("run_id"),
        "dataset_content_sha256": actual_fingerprint,
    }


def schema_files_valid(schema_dir: Path | None = None) -> int:
    directory = schema_dir or (ROOT / "schemas")
    count = 0
    for path in sorted(directory.glob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        count += 1
    return count
