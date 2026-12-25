from pathlib import Path
import shutil

import pytest
import yaml

from psychbench.config import load_project_config


def test_project_configs_load_and_enforce_local_only_defaults():
    config = load_project_config()
    assert config.safety["candidate_oracle_access"] is False
    assert config.safety["candidate_network_access"] is False


def test_config_fails_closed_when_candidate_network_is_enabled(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", root / "configs")
    safety_path = root / "configs" / "safety.yaml"
    safety = yaml.safe_load(safety_path.read_text())
    safety["candidate_network_access"] = True
    safety_path.write_text(yaml.safe_dump(safety))
    with pytest.raises(PermissionError):
        load_project_config(root)


def test_config_fails_closed_if_score_a_is_not_primary(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", root / "configs")
    evaluation_path = root / "configs" / "evaluation.yaml"
    evaluation = yaml.safe_load(evaluation_path.read_text())
    evaluation["score_families"]["A_text_grounded"]["primary"] = False
    evaluation_path.write_text(yaml.safe_dump(evaluation))
    with pytest.raises(PermissionError):
        load_project_config(root)
