import json
import shutil
from pathlib import Path

import pytest
import yaml

from psychbench.config import load_project_config
from psychbench.generator import (
    COMPETING_CONCERN_REALIZATION_PROBABILITY,
    _sample_person_texts,
    _sample_profile,
    generate,
)
from psychbench.sampling import (
    apportion_counts,
    load_sampling_coverage,
    load_sampling_design,
    validate_sampling_design,
)


def test_stratified_marginal_quotas_are_matched_and_stored_privately(tmp_path):
    run = generate(
        101,
        36,
        tmp_path / "run",
        texts_per_person=1,
        include_all_conditions=False,
    )
    design = load_sampling_design(run)
    coverage = load_sampling_coverage(run)
    config = load_project_config()
    assert design["version"] == config.generation["sampling_design"]["version"]
    assert coverage["matched"] is True
    assert coverage["profile_axis_count"] == 36
    assert coverage["text_count"] == 36

    profile_axes = {entry["axis"]: entry for entry in coverage["profile_axes"]}
    assert set(profile_axes) == set(design["axes"])
    for entry in profile_axes.values():
        assert entry["matched"] is True
        assert sum(row["realized_count"] for row in entry["rows"]) == 36
        assert sum(row["target_count"] for row in entry["rows"]) == 36
        for row in entry["rows"]:
            assert row["target_count"] == row["realized_count"]

    text_axes = {entry["axis"]: entry for entry in coverage["text_axes"]}
    assert set(text_axes) == set(design["text_axes"])
    for entry in text_axes.values():
        assert entry["matched"] is True
        assert sum(row["realized_count"] for row in entry["rows"]) == 36

    manifest = json.loads((run / "generation_manifest.json").read_text())
    assert manifest["sampling_design_version"] == design["version"]
    assert manifest["sampling_coverage_matched"] is True
    assert (run / "oracle" / "sampling_design.json").is_file()
    assert (run / "oracle" / "sampling_coverage.json").is_file()

    # Private sampling metadata must never appear in candidate-visible tasks.
    for task_path in (run / "candidate" / "tasks").glob("*.json"):
        raw = task_path.read_text()
        assert "sampling_design" not in raw
        assert "sampling_coverage" not in raw
        assert "secondary_concern_theme" not in raw
        assert "concern_multiplicity" not in raw


def test_stratified_sampling_is_deterministic_and_seed_sensitive():
    config = load_project_config()
    design = config.generation["sampling_design"]
    for seed in (11, 12):
        from psychbench.sampling import sample_profile_dimensions

        rows, targets = sample_profile_dimensions(seed, 18, design["axes"])
        again, _ = sample_profile_dimensions(seed, 18, design["axes"])
        assert rows == again
        assert all(sum(counts.values()) == 18 for counts in targets.values())
        if seed == 11:
            first = rows
        else:
            assert rows != first


def test_sampling_design_validation_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_sampling_design({
            "version": "bad",
            "axes": {"concern_salience": {"low": 0.5, "high": 0.4}},
        })
    with pytest.raises(ValueError, match="positive"):
        validate_sampling_design({
            "version": "bad",
            "axes": {"concern_salience": {"low": 1.0, "high": 0.0}},
        })

    root = tmp_path / "project"
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", root / "configs")
    path = root / "configs" / "generation.yaml"
    generation = yaml.safe_load(path.read_text())
    generation["sampling_design"]["axes"]["concern_salience"] = {"low": 0.5, "high": 0.4}
    path.write_text(yaml.safe_dump(generation))
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_project_config(root)


def test_apportionment_is_exact_and_stable():
    weights = {"a": 0.3, "b": 0.4, "c": 0.3}
    counts = apportion_counts(36, weights, seed=5, axis="x")
    assert counts == {"a": 11, "b": 14, "c": 11}
    assert counts == apportion_counts(36, weights, seed=5, axis="x")


def test_competing_concern_profile_and_secondary_realization():
    seed = 23
    sampled = {
        "concern_theme": "rejection",
        "concern_salience": "low",
        "state_tendency": "calm",
        "response_tendency": "approach",
        "self_appraisal": "unspecified",
        "ambivalence": False,
        "profile_disclosure": "partial",
        "concern_multiplicity": "competing",
    }
    profile = _sample_profile(seed, 0, sampled, None)
    assert profile["dimensions"]["concern_multiplicity"] == "competing"
    secondary = profile["dimensions"]["secondary_concern_theme"]
    assert secondary not in {"none", "rejection"}

    realized = 0
    total = 0
    for trial in range(200):
        _, intents, _ = _sample_person_texts(
            trial + 100, 0, profile["person_id"], profile, texts_per_person=2
        )
        for intent in intents:
            total += 1
            secondary_record = intent["profile_realization"]["secondary_concern_theme"]
            assert secondary_record["probability"] == COMPETING_CONCERN_REALIZATION_PROBABILITY
            if secondary_record["realized"]:
                realized += 1
                assert intent["intended_dimensions"]["concern_theme"] == secondary
                assert intent["profile_realization"]["concern_theme"]["intention_realized"] is False
    assert 0.15 < realized / total < 0.55

    single = _sample_profile(seed, 0, {**sampled, "concern_multiplicity": "single"}, None)
    assert single["dimensions"]["secondary_concern_theme"] == "none"
    _, intents, _ = _sample_person_texts(seed, 0, single["person_id"], single, texts_per_person=2)
    for intent in intents:
        record = intent["profile_realization"]["secondary_concern_theme"]
        assert record["probability"] == 0.0
        assert record["realized"] is False
