#!/usr/bin/env python3
"""Offline repository, schema and fail-closed configuration checks."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psychbench.config import load_project_config  # noqa: E402
from psychbench.validation import schema_files_valid, validate_run  # noqa: E402

errors: list[str] = []
notes: list[str] = []

# Validate JSON syntax and Draft 2020-12 schema structure.
try:
    schema_count = schema_files_valid(ROOT / "schemas")
except Exception as exc:
    schema_count = 0
    errors.append(f"Schema validation failed: {exc}")

# Parse all repository YAML configuration/data files.
yaml_count = 0
for path in sorted(ROOT.rglob("*.yaml")):
    if any(part in {".git", ".venv", "runs", "oracle", "private"} for part in path.parts):
        continue
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if value is not None and not isinstance(value, (dict, list)):
            errors.append(f"YAML root must be a mapping or list: {path.relative_to(ROOT)}")
        yaml_count += 1
    except Exception as exc:
        errors.append(f"Invalid YAML {path.relative_to(ROOT)}: {exc}")

# Load the actual runtime configuration and verify the approved local-only gate.
try:
    config = load_project_config(ROOT)
    if config.safety.get("candidate_network_access") is not False:
        errors.append("Candidate network access must remain disabled")
except Exception as exc:
    errors.append(f"Runtime config failed closed: {exc}")

# Keep package metadata and source version aligned.
try:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dynamic_version = pyproject.get("project", {}).get("dynamic", [])
    version_attr = pyproject.get("tool", {}).get("setuptools", {}).get("dynamic", {}).get("version", {}).get("attr")
    init_text = (ROOT / "src/psychbench/__init__.py").read_text(encoding="utf-8")
    if "version" not in dynamic_version or version_attr != "psychbench.__version__":
        errors.append("pyproject.toml must obtain package version from psychbench.__version__")
    if '__version__ = "0.3.0"' not in init_text:
        notes.append("Source version differs from initial v0.3.0 release; update release metadata deliberately.")
except Exception as exc:
    errors.append(f"Package metadata validation failed: {exc}")

required = [
    "AGENT_HANDOFF.md",
    "CODING_AGENT_IMPLEMENTATION_BRIEF.md",
    "IMPLEMENTATION_STATUS.md",
    "NEXT_AGENT_TASK.md",
    "DECISIONS.md",
    "docs/HARNESS2_INTEGRATION.md",
    "docs/SCORING_AND_VALIDATION.md",
    "adapters/harness2/TASK_CONTRACT.md",
    "schemas/case.schema.json",
    "schemas/prediction.schema.json",
    "schemas/score_report.schema.json",
    "data/profile_ontology.yaml",
    "data/ontology_crosswalk.yaml",
]
for relative_path in required:
    if not (ROOT / relative_path).is_file():
        errors.append(f"Missing required file: {relative_path}")

# Optionally validate a run selected explicitly by the caller. Never scan private stores automatically.
import os
run_path = os.environ.get("PSYCHBENCH_RUN_PATH")
if run_path:
    try:
        result = validate_run(run_path)
        notes.append(f"Validated selected run {result['run_id']} with {result['candidate_task_count']} tasks")
    except Exception as exc:
        errors.append(f"Selected run validation failed: {exc}")

if errors:
    print("FAIL")
    print("\n".join(f"- {error}" for error in errors))
    sys.exit(1)

print(f"PASS: {schema_count} JSON Schemas valid; {yaml_count} YAML files parsed; local-only config enforced; required files present")
for note in notes:
    print(f"NOTE: {note}")
