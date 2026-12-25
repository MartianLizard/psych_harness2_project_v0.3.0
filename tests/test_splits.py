from psychbench.generator import generate
from psychbench.splits import build_grouped_split, near_duplicate, validate_split_manifest


def test_grouped_split_manifest_keeps_paired_families_together(tmp_path):
    run = generate(81, 3, tmp_path / "run", texts_per_person=2)
    split = build_grouped_split(run, "person_held_out", "private-split-81")
    report = validate_split_manifest(run, split)
    assert report["status"] == "passed"
    assert split["locked_test_freeze"] is True
    assert len(split["paired_case_families"]) == len({row["case_family_id"] for row in split["paired_case_families"]})


def test_grouped_split_detects_paired_family_cross_partition(tmp_path):
    run = generate(82, 2, tmp_path / "run", texts_per_person=2)
    split = build_grouped_split(run, "custom_grouped", "private-split-82")
    target_family = split["paired_case_families"][0]
    original_group = target_family["group_id"]
    split["assignments"] = [
        {"group_id": row["group_id"], "split": ("locked_test" if row["group_id"] == original_group else row["split"])}
        for row in split["assignments"]
    ]
    target_family["group_id"] = "tampered-group"
    report = validate_split_manifest(run, split)
    assert report["status"] == "failure"
    assert any(finding["code"] in {"group_missing_from_manifest", "paired_family_crosses_splits", "family_missing_from_manifest"} for finding in report["findings"])


def test_exact_and_near_duplicate_fingerprints_are_deterministic():
    first = "I felt uncertain about the answer."
    second = "I   felt uncertain about the answer."
    assert near_duplicate(first) == near_duplicate(second)
