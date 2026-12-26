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
    """Build a grouped split manifest in which no text appears in two partitions.

    Person groups and custom groups (families connected by shared texts) are
    disjoint by construction. For the attribute strategies a longitudinal case
    can span several groups; if those groups land in different partitions the
    case is listed in ``excluded_case_families`` instead of leaking its texts.
    """
    run = Path(run_dir)
    if strategy not in {"person_held_out", "scenario_held_out", "template_held_out", "generator_held_out", "custom_grouped"}:
        raise ValueError(f"Unsupported split strategy: {strategy}")
    manifest = json.loads((run / "generation_manifest.json").read_text(encoding="utf-8"))
    oracle = run / "oracle" / "oracle.sqlite"
    with sqlite3.connect(f"file:{oracle}?mode=ro", uri=True) as db:
        linkage = db.execute(
            "SELECT DISTINCT case_family_id, person_id, canonical_text_ids_json FROM task_linkage"
        ).fetchall()

    family_texts = {family: json.loads(text_ids) for family, _, text_ids in linkage}

    if strategy == "person_held_out":
        family_groups = {family: {person} for family, person, _ in linkage}
    elif strategy == "custom_grouped":
        family_groups = {family: {group} for family, group in _connected_families(family_texts).items()}
    else:
        attributes = _text_attributes(run, strategy)
        family_groups = {
            family: {attributes.get(text_id) or "unknown" for text_id in text_ids}
            for family, text_ids in family_texts.items()
        }

    partition: dict[str, str] = {}
    for group in sorted(set().union(*family_groups.values())):
        bucket = int(hashlib.sha256(f"{seed_reference}:{strategy}:{group}".encode("utf-8")).hexdigest()[:8], 16) % 10
        partition[group] = "train" if bucket < 7 else ("development" if bucket < 9 else "locked_test")

    paired: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    for family, groups in sorted(family_groups.items()):
        if len({partition[group] for group in groups}) == 1:
            paired.append({"case_family_id": family, "group_id": min(groups)})
        else:
            excluded.append({"case_family_id": family, "reason": "groups_cross_splits"})
    return {
        "split_version": f"{strategy}-1.1",
        "dataset_content_sha256": manifest["dataset_content_sha256"],
        "strategy": strategy,
        "seed_reference": seed_reference,
        "assignments": [{"group_id": group, "split": split} for group, split in partition.items()],
        "paired_case_families": paired,
        "excluded_case_families": excluded,
        "locked_test_freeze": True,
    }


def _connected_families(family_texts: dict[str, list[str]]) -> dict[str, str]:
    """Label each family with the smallest family ID it is linked to through shared texts."""
    parent = {family: family for family in family_texts}

    def find(family: str) -> str:
        while parent[family] != family:
            parent[family] = parent[parent[family]]
            family = parent[family]
        return family

    first_family: dict[str, str] = {}
    for family, text_ids in sorted(family_texts.items()):
        for text_id in text_ids:
            a, b = sorted((find(family), find(first_family.setdefault(text_id, family))))
            parent[b] = a
    return {family: find(family) for family in family_texts}


def _text_attributes(run: Path, strategy: str) -> dict[str, str]:
    """Map canonical text IDs to the private attribute that a strategy holds out."""
    if strategy == "scenario_held_out":
        with sqlite3.connect(f"file:{run / 'private' / 'generation.sqlite'}?mode=ro", uri=True) as db:
            return dict(db.execute("SELECT text_id, scenario_id FROM texts"))
    field = "template_family_id" if strategy == "template_held_out" else "generator_version"
    with sqlite3.connect(f"file:{run / 'oracle' / 'oracle.sqlite'}?mode=ro", uri=True) as db:
        return {
            text_id: json.loads(intent).get(field)
            for text_id, intent in db.execute("SELECT text_id, intent_json FROM generation_intents")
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
        rows = db.execute("SELECT DISTINCT case_family_id, person_id, canonical_text_ids_json FROM task_linkage").fetchall()
    assignment: dict[str, str] = {}
    for row in split["assignments"]:
        if assignment.setdefault(row["group_id"], row["split"]) != row["split"]:
            findings.append({"severity": "error", "code": "group_assigned_twice", "detail": row["group_id"]})

    if "paired_case_families" in split:
        family_groups: dict[str, set[str]] = defaultdict(set)
        for row in split["paired_case_families"]:
            family_groups[row["case_family_id"]].add(row["group_id"])
    elif split["strategy"] == "person_held_out":
        family_groups = {family: {person} for family, person, _ in rows}
    else:
        raise ValueError("Split manifest must list paired_case_families for this strategy")
    excluded = {row["case_family_id"] for row in split.get("excluded_case_families", [])}

    text_partitions: dict[str, set[str]] = defaultdict(set)
    person_partitions: dict[str, set[str]] = defaultdict(set)
    for family, person, text_ids_json in rows:
        if family in excluded:
            continue
        if not family_groups.get(family):
            findings.append({"severity": "error", "code": "family_missing_from_manifest", "detail": family})
            continue
        partitions = set()
        for group in sorted(family_groups[family]):
            if group in assignment:
                partitions.add(assignment[group])
            else:
                findings.append({"severity": "error", "code": "group_missing_from_manifest", "detail": group})
        if len(partitions) > 1:
            findings.append({"severity": "error", "code": "paired_family_crosses_splits", "detail": family, "splits": sorted(partitions)})
        person_partitions[person] |= partitions
        for text_id in json.loads(text_ids_json):
            text_partitions[text_id] |= partitions
    for text_id, partitions in sorted(text_partitions.items()):
        if len(partitions) > 1:
            findings.append({"severity": "error", "code": "text_crosses_splits", "detail": text_id, "splits": sorted(partitions)})
    for person, partitions in sorted(person_partitions.items()):
        if len(partitions) > 1:
            # Expected when holding out another attribute, but it must be visible.
            severity = "error" if split["strategy"] == "person_held_out" else "warning"
            findings.append({"severity": severity, "code": "person_crosses_splits", "detail": person, "splits": sorted(partitions)})
    for name in ("train", "development", "locked_test"):
        if not any(name in partitions for partitions in text_partitions.values()):
            findings.append({"severity": "warning", "code": "empty_split", "detail": name})
    if excluded:
        findings.append({"severity": "warning", "code": "case_families_excluded", "count": len(excluded), "detail": split["strategy"]})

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
            findings.append({"severity": "warning", "code": "exact_duplicate_text", "count": len(ids), "detail": digest, "splits": sorted(set().union(*(text_partitions.get(i, set()) for i in ids)))})
    for digest, ids in near.items():
        if len(ids) > 1:
            findings.append({"severity": "warning", "code": "near_duplicate_text", "count": len(ids), "detail": digest, "splits": sorted(set().union(*(text_partitions.get(i, set()) for i in ids)))})

    status = "failure" if any(f["severity"] == "error" for f in findings) else "passed"
    return {"status": status, "finding_count": len(findings), "warning_count": sum(f["severity"] == "warning" for f in findings), "findings": findings}
