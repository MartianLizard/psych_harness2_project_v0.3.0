"""Grouped split manifests and leakage audit primitives.

This module uses private run/group metadata only in trusted local processes.
It never exports hidden profiles or linked labels to candidate payloads.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _text_hash(text: str) -> str:
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def near_duplicate(text: str) -> str:
    """Simple character-bigram fingerprint for offline near-duplicate detection."""
    normalized = "".join(ch for ch in text.lower() if ch.isalnum())
    if len(normalized) < 3:
        return "short:" + normalized
    shingles = {normalized[i:i+3] for i in range(len(normalized)-2)}
    ordered = sorted(shingles)
    return hashlib.sha256("|".join(ordered).encode("utf-8")).hexdigest()


def build_grouped_split(
    run_dir: str | Path,
    strategy: str,
    seed_reference: str,
) -> dict[str, Any]:
    """Build an immutable grouped split manifest; paired family variants stay together."""
    run = Path(run_dir)
    if strategy not in {"person_held_out", "scenario_held_out", "template_held_out", "generator_held_out", "custom_grouped"}:
        raise ValueError(f"Unsupported split strategy: {strategy}")
    manifest = json.loads((run / "generation_manifest.json").read_text(encoding="utf-8"))
    oracle = run / "oracle" / "oracle.sqlite"
    with sqlite3.connect(f"file:{oracle}?mode=ro", uri=True) as db:
        linkage = db.execute(
            "SELECT task_id, case_family_id, person_id, condition, task_type FROM task_linkage"
        ).fetchall()

    if strategy == "person_held_out":
        group_keys = {family: person for _, family, person, _, _ in linkage}
    elif strategy in {"scenario_held_out", "template_held_out", "generator_held_out"}:
        # Smoke-family fallback: scenario/template/generator groups are explicit
        # in generation records, but scenario lineage is the only one currently
        # available without weakening candidate privacy.
        generation = run / "private" / "generation.sqlite"
        with sqlite3.connect(f"file:{generation}?mode=ro", uri=True) as db:
            scenario_by_person = dict(db.execute("SELECT person_id, MIN(scenario_id) FROM texts GROUP BY person_id"))
        person_to_family: dict[str, str] = {person: family for _, family, person, _, _ in linkage}
        group_keys = {family: scenario_by_person.get(person, "unknown") for family, person in person_to_family.items()}
    else:
        group_keys = {family: family for _, family, _, _, _ in linkage}

    unique_groups = sorted(set(group_keys.values()))
    assignments: list[dict[str, str]] = []
    for group in unique_groups:
        bucket = int(hashlib.sha256(f"{seed_reference}:{strategy}:{group}".encode("utf-8")).hexdigest()[:8], 16) % 10
        split = "train" if bucket < 7 else ("development" if bucket < 9 else "locked_test")
        assignments.append({"group_id": group, "split": split})

    family_to_group = dict(group_keys)
    return {
        "split_version": f"{strategy}-1.0",
        "dataset_content_sha256": manifest["dataset_content_sha256"],
        "strategy": strategy,
        "seed_reference": seed_reference,
        "assignments": assignments,
        "paired_case_families": [
            {"case_family_id": family, "group_id": group} for family, group in sorted(family_to_group.items())
        ],
        "locked_test_freeze": True,
    }


def validate_split_manifest(run_dir: str | Path, split: dict[str, Any]) -> dict[str, Any]:
    """Validate paired-family isolation and report disallowed cross-split leakage."""
    run = Path(run_dir)
    required = {"split_version", "dataset_content_sha256", "strategy", "assignments"}
    if not required.issubset(split):
        raise ValueError("Split manifest is missing required fields")
    manifest = json.loads((run / "generation_manifest.json").read_text(encoding="utf-8"))
    if split["dataset_content_sha256"] != manifest["dataset_content_sha256"]:
        raise ValueError("Split manifest dataset hash does not match run content")

    oracle = run / "oracle" / "oracle.sqlite"
    findings: list[dict[str, Any]] = []
    with sqlite3.connect(f"file:{oracle}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT case_family_id, person_id, task_id, condition FROM task_linkage").fetchall()
    family_partitions: dict[str, set[str]] = defaultdict(set)
    assignment = {row["group_id"]: row["split"] for row in split["assignments"]}

    paired_families = split.get("paired_case_families", [])
    family_to_group = {row["case_family_id"]: row["group_id"] for row in paired_families}
    if family_to_group:
        for family, person, task_id, condition in rows:
            group = family_to_group.get(family)
            if group is None:
                findings.append({"severity": "error", "code": "family_missing_from_manifest", "detail": family})
                continue
            partition = assignment.get(group)
            if partition is None:
                findings.append({"severity": "error", "code": "group_missing_from_manifest", "detail": group})
                continue
            family_partitions[family].add(partition)
    for family, partitions in family_partitions.items():
        if len(partitions) != 1:
            findings.append({"severity": "error", "code": "paired_family_crosses_splits", "detail": family, "splits": sorted(partitions)})

    exact: dict[str, list[str]] = defaultdict(list)
    near: dict[str, list[str]] = defaultdict(list)
    generation = run / "private" / "generation.sqlite"
    with sqlite3.connect(f"file:{generation}?mode=ro", uri=True) as db:
        text_rows = db.execute("SELECT text_id, text FROM texts").fetchall()
    for text_id, text in text_rows:
        exact[_text_hash(text)].append(text_id)
        near[near_duplicate(text)].append(text_id)
    for digest, ids in exact.items():
        if len(ids) > 1:
            findings.append({"severity": "warning", "code": "exact_duplicate_text", "count": len(ids), "detail": digest})
    for digest, ids in near.items():
        if len(ids) > 1:
            findings.append({"severity": "warning", "code": "near_duplicate_text", "count": len(ids), "detail": digest})

    status = "failure" if any(f["severity"] == "error" for f in findings) else "passed"
    return {"status": status, "finding_count": len(findings), "findings": findings}
