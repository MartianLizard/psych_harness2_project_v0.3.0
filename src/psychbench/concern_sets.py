"""One small local database per concern label, with every person stored as a hash.

Rejection, failure and competence hold invented messages. Fairness, uncertainty,
loss of control and safety hold hand-picked texts from the local public datasets.
Sender and receiver get the same pseudonym in every database, so several texts can
be attributed to one person. Models never see the pseudonyms.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sqlite3
import tarfile
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from .decision_pipeline import ROOT
from .identity_vault import IdentityVault

SYNTHETIC = ("rejection", "failure", "competence")
SELECTED = ("fairness", "uncertainty", "loss_of_control", "safety")
CONCERN_SETS = tuple(f"concern_{label}" for label in (*SYNTHETIC, *SELECTED))
DEFAULT_DIRECTORY = Path("data") / "external" / "concerns"
LINK_SCOPE = "concern_sets:v1"
PERSON = re.compile(r"person_[a-f0-9]{32}")
SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE people (person_id TEXT PRIMARY KEY CHECK (person_id GLOB 'person_*' AND length(person_id) = 39));
CREATE TABLE examples (
    example_id TEXT PRIMARY KEY,
    text TEXT NOT NULL UNIQUE,
    present INTEGER NOT NULL CHECK (present IN (0, 1)),
    split TEXT NOT NULL CHECK (split IN ('dev', 'test')),
    origin TEXT NOT NULL CHECK (origin IN ('synthetic', 'public_dataset')),
    source TEXT NOT NULL,
    sender_id TEXT REFERENCES people(person_id),
    receiver_id TEXT REFERENCES people(person_id),
    CHECK (sender_id IS NULL OR receiver_id IS NULL OR sender_id <> receiver_id)
);
CREATE INDEX examples_sender ON examples(sender_id);
CREATE INDEX examples_receiver ON examples(receiver_id);
"""

# One text from a source file: text, sender token, receiver token, split, names in the text.
Record = tuple[str, "str | None", "str | None", str, frozenset[str]]


def _side(value: str) -> str:
    # The same rule as in reference_datasets, so a text is never dev in one set and test in another.
    return ("dev", "test")[hashlib.sha256(value.encode("utf-8")).digest()[0] % 2]


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _table(raw: bytes, delimiter: str = ",") -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter=delimiter))


def _empathetic_dialogues(raw: bytes) -> dict[str, Record]:
    texts: dict[str, tuple[str, str]] = {}
    speakers: dict[str, list[str]] = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for name in ("train", "valid", "test"):
            for line in archive.extractfile(f"empatheticdialogues/{name}.csv").read().decode("utf-8").split("\n")[1:]:
                if line:
                    source_id, _, _, situation, speaker = line.split(",")[:5]
                    text = situation.replace("_comma_", ",").strip()
                    texts.setdefault(source_id, (text, {"valid": "dev", "test": "test"}.get(name) or _side(_normalized(text))))
                    if speaker not in speakers.setdefault(source_id, []):
                        speakers[source_id].append(speaker)
    # The first speaker wrote the situation and told it to the second one.
    return {key: (text, speakers[key][0], (speakers[key] + [None])[1], split, frozenset()) for key, (text, split) in texts.items()}


def _crowd_envent(raw: bytes) -> dict[str, Record]:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        rows = _table(archive.read("corpus/crowd-enVent_generation.tsv"), "\t")
    return {row["text_id"]: (row["hidden_emo_text"].strip(), row["prolific_id"], None, _side(row["prolific_id"]), frozenset()) for row in rows}


def _appraisal_enisear(raw: bytes) -> dict[str, Record]:
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        rows = _table(archive.read("emotion_appraisal_corpus.tsv"), "\t")
    return {row["Sentence_id"]: (row["Sentence"], None, None, _side(_normalized(row["Sentence"])), frozenset()) for row in rows}


def _mfrc(raw: bytes) -> dict[str, Record]:
    return {hashlib.sha256(row["text"].encode("utf-8")).hexdigest(): (row["text"], None, None, _side(_normalized(row["text"])), frozenset()) for row in _table(raw)}


def _story_commonsense(raw: bytes) -> dict[str, Record]:
    result: dict[str, Record] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for split in ("dev", "test"):
            lines: dict[str, dict[int, str]] = {}
            names: dict[str, set[str]] = {}
            for row in _table(archive.read(f"csv_version/{split}/motiv/allcharlinepairs.csv")):
                lines.setdefault(row["storyid"], {})[int(row["linenum"])] = row["sentence"]
                if re.fullmatch(r"[A-Z][a-z]+", row["char"]):
                    names.setdefault(row["storyid"], set()).add(row["char"])
            for key, story in lines.items():
                result[key] = (" ".join(story[number] for number in sorted(story)), None, None, split, frozenset(names.get(key, ())))
    return result


SOURCES: dict[str, Callable[[bytes], dict[str, Record]]] = {
    "empathetic_dialogues": _empathetic_dialogues, "crowd_envent": _crowd_envent, "appraisal_enisear": _appraisal_enisear,
    "mfrc": _mfrc, "story_commonsense": _story_commonsense,
}


def _synthetic_rows(label: str, directory: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (directory / f"{label}.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if not all(PERSON.fullmatch(row[key]) for key in ("sender_id", "receiver_id")):
            raise ValueError("Sender and receiver must be stored as hashed person IDs")
    return [{**row, "origin": "synthetic", "source": "synthetic_concerns"} for row in rows]


def _selected_rows(selection: Mapping[str, Any], sources: Mapping[str, Mapping[str, Record]], vault: IdentityVault) -> list[dict[str, Any]]:
    rows = []
    for dataset, choices in selection.items():
        for status, source_ids in choices.items():
            if status not in ("present", "absent"):
                raise ValueError(f"Unknown selection status: {status}")
            for source_id in source_ids:
                if str(source_id) not in sources[dataset]:
                    raise ValueError(f"A selected text is missing from {dataset}")
                text, sender, receiver, split, names = sources[dataset][str(source_id)]
                for name in names:  # The same first name in two stories is not the same person.
                    text = re.sub(rf"\b{name}\b", vault.resolve_person_id(LINK_SCOPE, f"{dataset}:{source_id}", name), text)
                sender_id, receiver_id = (
                    vault.resolve_person_id(LINK_SCOPE, dataset, token) if token else None for token in (sender, receiver)
                )
                rows.append({
                    "example_id": "example_" + hashlib.sha256(f"{dataset}:{source_id}".encode("utf-8")).hexdigest()[:32],
                    "text": text, "present": status == "present", "split": split, "sender_id": sender_id, "receiver_id": receiver_id,
                    "origin": "public_dataset", "source": dataset,
                })
    return rows


def _write(path: Path, label: str, rows: list[dict[str, Any]], reviewer: str) -> None:
    part = path.with_suffix(".part")
    part.unlink(missing_ok=True)
    with closing(sqlite3.connect(part)) as connection, connection:
        connection.executescript(SCHEMA)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.executemany("INSERT INTO metadata VALUES (?, ?)", [
            ("format", "concern-set-v1"), ("label_id", f"concern_themes.{label}"), ("link_scope_id", LINK_SCOPE), ("labels_made_by", reviewer),
        ])
        people = sorted({row[key] for row in rows for key in ("sender_id", "receiver_id") if row[key]} | {p for row in rows for p in PERSON.findall(row["text"])})
        connection.executemany("INSERT INTO people VALUES (?)", [(person,) for person in people])
        connection.executemany(
            "INSERT INTO examples VALUES (:example_id, :text, :present, :split, :origin, :source, :sender_id, :receiver_id)", rows)
    part.chmod(0o600)
    part.rename(path)


def build_concern_sets(
    out: str | Path, vault: IdentityVault, *, data_directory: str | Path = Path("data") / "external",
    synthetic_directory: str | Path | None = None, selection_path: str | Path | None = None, mapping_path: str | Path | None = None,
) -> dict[str, dict[str, int]]:
    """Write all databases; existing ones are never overwritten."""
    out = Path(out)
    selection = yaml.safe_load(Path(selection_path or ROOT / "data" / "concern_selection.yaml").read_text(encoding="utf-8"))
    pinned = yaml.safe_load(Path(mapping_path or ROOT / "data" / "reference_mappings.yaml").read_text(encoding="utf-8"))["datasets"]
    if set(selection["labels"]) != set(SELECTED):
        raise ValueError(f"The selection must cover exactly {SELECTED}")
    targets = {label: out / f"{label}.sqlite" for label in (*SYNTHETIC, *SELECTED)}
    if any(path.exists() for path in targets.values()):
        raise FileExistsError(f"Concern databases already exist in {out}; move them away first")
    sources = {}
    for dataset in sorted({name for choices in selection["labels"].values() for name in choices}):
        (name, expected), = pinned[dataset]["files"].items()
        raw = (Path(data_directory) / dataset / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch; not the reviewed dataset file: {dataset}/{name}")
        sources[dataset] = SOURCES[dataset](raw)
    rows = {label: _synthetic_rows(label, Path(synthetic_directory or ROOT / "data" / "synthetic" / "concerns")) for label in SYNTHETIC}
    rows |= {label: _selected_rows(selection["labels"][label], sources, vault) for label in SELECTED}
    out.mkdir(parents=True, exist_ok=True)
    for label, path in targets.items():
        _write(path, label, rows[label], "written and labelled by AI" if label in SYNTHETIC else selection["reviewer"])
    return {label: {
        "present": sum(row["present"] for row in part), "absent": sum(not row["present"] for row in part),
        "people": len({row[key] for row in part for key in ("sender_id", "receiver_id") if row[key]}),
    } for label, part in rows.items()}


def read_concern_set(name: str, split: str, directory: str | Path | None = None) -> tuple[str, list[tuple[str, bool, str]], str]:
    """Label ID, (text, present, example ID) rows and content hash. Pseudonyms become 'Person A', 'Person B'."""
    label = name.removeprefix("concern_")
    path = Path(directory or DEFAULT_DIRECTORY) / f"{label}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; create it with: psychbench concerns build")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        if metadata.get("label_id") != f"concern_themes.{label}":
            raise ValueError(f"{path} does not hold the label {label}")
        rows = connection.execute("SELECT text, present, example_id FROM examples WHERE split=? ORDER BY example_id", (split,)).fetchall()
    visible = []
    for text, present, example_id in rows:
        people = list(dict.fromkeys(PERSON.findall(text)))
        for number, person in enumerate(people):
            text = text.replace(person, f"Person {chr(ord('A') + number)}")
        visible.append((text, bool(present), example_id))
    return metadata["label_id"], visible, hashlib.sha256(json.dumps(visible).encode("utf-8")).hexdigest()


def texts_for_person(person_id: str, directory: str | Path | None = None) -> list[dict[str, Any]]:
    """Everything one hashed person sent or received, across all databases."""
    if not PERSON.fullmatch(person_id):
        raise ValueError("person_id must be a hashed person ID")
    found = []
    for name in CONCERN_SETS:
        label = name.removeprefix("concern_")
        path = Path(directory or DEFAULT_DIRECTORY) / f"{label}.sqlite"
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            for row in connection.execute(
                "SELECT example_id, text, present, sender_id, receiver_id FROM examples WHERE sender_id=? OR receiver_id=? ORDER BY example_id", (person_id, person_id)
            ):
                found.append({"label": label, "role": "sender" if row["sender_id"] == person_id else "receiver", **dict(row), "present": bool(row["present"])})
    return found
