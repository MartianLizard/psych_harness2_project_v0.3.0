import json
import re
import sqlite3
from collections import Counter

import pytest
import yaml

from psychbench import cli
from psychbench.concern_sets import CONCERN_SETS, LINK_SCOPE, PERSON, SELECTED, SYNTHETIC, build_concern_sets, read_concern_set, texts_for_person
from psychbench.decision_pipeline import ROOT, load_question_set
from psychbench.identity_vault import IdentityVault
from psychbench.reference_datasets import ALL_DATASETS, evaluate_reference, load_reference
from test_reference_datasets import SMALL, _by_text, _small, ollama  # noqa: F401


def _build(tmp_path):
    """Invented mini source files; t1 and t3 have the same writer, s2 names a person."""
    external = tmp_path / "external"
    mapping = {"datasets": {}}
    for dataset in ("crowd_envent", "story_commonsense"):
        (external / dataset).mkdir(parents=True)
        _small(external / dataset, dataset)
        mapping["datasets"][dataset] = yaml.safe_load((external / dataset / "mapping.yaml").read_text())["datasets"][dataset]
    picks = {"crowd_envent": {"present": ["t1"], "absent": ["t3"]}, "story_commonsense": {"present": ["s1"], "absent": ["s2"]}}
    for name, value in (("mapping", mapping), ("selection", {"reviewer": "test", "labels": {label: picks for label in SELECTED}})):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(value))
    (tmp_path / "private").mkdir(mode=0o700, exist_ok=True)
    out = tmp_path / "concerns"
    with IdentityVault(tmp_path / "private" / "vault.sqlite", b"k" * 32) as vault:
        return out, build_concern_sets(out, vault, data_directory=external, selection_path=tmp_path / "selection.yaml", mapping_path=tmp_path / "mapping.yaml")


def _rows(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return [dict(row) for row in connection.execute("SELECT * FROM examples")]


def test_new_labels_have_enough_examples_and_only_hashed_people():
    texts, people = [], []
    for label in SYNTHETIC:
        rows = [json.loads(line) for line in (ROOT / "data" / "synthetic" / "concerns" / f"{label}.jsonl").read_text().splitlines()]
        counts = Counter(row["present"] for row in rows)
        assert counts[True] >= 200 and counts[False] >= 50
        assert all(PERSON.fullmatch(row["sender_id"]) and PERSON.fullmatch(row["receiver_id"]) and row["sender_id"] != row["receiver_id"] for row in rows)
        by_split = {split: {row[key] for row in rows if row["split"] == split for key in ("sender_id", "receiver_id")} for split in ("dev", "test")}
        assert not by_split["dev"] & by_split["test"]
        texts += [row["text"].lower() for row in rows]
        people.append({row["sender_id"] for row in rows})
    assert len(set(texts)) == len(texts)
    assert people[0] == people[1] == people[2]


def test_people_are_hashed_and_linkable_across_databases(tmp_path):
    out, counts = _build(tmp_path)
    assert counts["safety"] == {"present": 2, "absent": 2, "people": 1}
    assert b"WORKER1" not in b"".join(path.read_bytes() for path in [*out.iterdir(), tmp_path / "private" / "vault.sqlite"])
    senders = {row["sender_id"] for label in SELECTED for row in _rows(out / f"{label}.sqlite") if row["source"] == "crowd_envent"}
    assert len(senders) == 1
    found = texts_for_person(senders.pop(), out)
    assert Counter(row["label"] for row in found) == {label: 2 for label in SELECTED} and {row["role"] for row in found} == {"sender"}
    with pytest.raises(ValueError, match="hashed"):
        texts_for_person("WORKER1", out)


def test_sender_and_receiver_are_found_in_both_roles(tmp_path):
    out, _ = _build(tmp_path)
    person = _rows(out / "failure.sqlite")[0]["sender_id"]
    roles = Counter(row["role"] for row in texts_for_person(person, out))
    assert roles["sender"] and roles["receiver"]


def test_names_in_texts_are_hashed_and_models_see_neither(tmp_path):
    out, _ = _build(tmp_path)
    stored = " ".join(row["text"] for row in _rows(out / "safety.sqlite"))
    assert not re.search(r"\bBo\b", stored) and PERSON.search(stored)
    visible = [text for split in ("dev", "test") for text, _, _ in read_concern_set("concern_safety", split, out)[1]]
    assert "Person A saw a cat." in visible and not any(PERSON.search(text) for text in visible)
    reference = load_reference("concern_rejection", "dev", out)
    assert not PERSON.search(json.dumps([example.task for example in reference.examples]))


def test_a_concern_set_can_be_evaluated(tmp_path, ollama):  # noqa: F811
    out, _ = _build(tmp_path)
    ollama.respond = _by_text({("bear", "concern_themes.safety"): 0.9})
    report = evaluate_reference(load_reference("concern_safety", "dev", out), ollama.adapter(), load_question_set(), mode="screen_only")
    assert list(report["per_label"]) == ["concern_themes.safety"]
    assert any("AI" in text for text in report["limitations"])
    assert "bear" not in json.dumps(report)


def test_building_never_overwrites_and_refuses_changed_files(tmp_path):
    out, _ = _build(tmp_path)
    selection = {"selection_path": tmp_path / "selection.yaml", "mapping_path": tmp_path / "mapping.yaml", "data_directory": tmp_path / "external"}
    with IdentityVault(tmp_path / "private" / "vault.sqlite", b"k" * 32) as vault:
        with pytest.raises(FileExistsError):
            build_concern_sets(out, vault, **selection)
        (tmp_path / "external" / "crowd_envent" / next(iter(SMALL["crowd_envent"]))).write_bytes(b"changed")
        with pytest.raises(ValueError, match="Checksum"):
            build_concern_sets(tmp_path / "other", vault, **selection)
        assert vault.resolve_person_id(LINK_SCOPE, "crowd_envent", "WORKER1").startswith("person_")


def test_every_concern_set_has_a_command_option():
    for name in ALL_DATASETS:
        assert cli.build_parser().parse_args(["decision-evaluate", "--dataset", name, "--split", "dev", "--out", "x"]).dataset == name
    selection = yaml.safe_load((ROOT / "data" / "concern_selection.yaml").read_text())
    assert set(selection["labels"]) == set(SELECTED) and len(CONCERN_SETS) == 7


def test_missing_database_names_the_build_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="concerns build"):
        load_reference("concern_failure", "dev", tmp_path)
