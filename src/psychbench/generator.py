"""Offline deterministic smoke generator with atomic runs and private oracle stores.

This generator is a software-pipeline fixture, not a validated human simulator.
Its output is synthetic and its intents are not human gold labels.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import hmac
import json
import os
import random
import secrets
import shutil
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_project_config

VERSION = "smoke-generator-0.3.0"
SCHEMA_VERSION = "1.0"
CONDITIONS = ("text_only", "minimal", "contextual", "incomplete", "noisy", "misleading")
THEMES = ("rejection", "failure", "uncertainty", "loss_of_control", "fairness", "belonging", "competence", "safety", "none")
STATES = ("calm", "anxious", "frustrated", "sad", "hopeful", "mixed", "neutral")
RESPONSES = ("approach", "avoid", "appease", "confront", "negotiate", "observe", "mixed")
SELF_APPRAISALS = ("self_doubt", "self_trust", "context_dependent", "unspecified")
DISCLOSURES = ("subtle", "partial", "low", "none")
SCENARIOS = (
    ("work_feedback", "After receiving feedback on a work task", "work"),
    ("friend_silence", "After a friend has not replied", "relationship"),
    ("group_meeting", "During a group discussion", "social"),
    ("unexpected_change", "After plans changed unexpectedly", "daily_life"),
    ("shared_decision", "During a disagreement about a shared decision", "social"),
    ("new_challenge", "When starting an unfamiliar task", "work"),
)
SOURCE_GENRES = ("private_note", "chat_message", "forum_post", "journal_entry")
DOMAINS = ("work", "relationship", "social", "daily_life")

BACKEND_FAMILIES = {
    "smoke": VERSION,
    "curated": "curated-deterministic-0.4.0",
    "structural": "structural-deterministic-0.4.0",
}


class GenerationError(RuntimeError):
    """Raised when a generation run cannot be safely completed."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _derive_seed(master_seed: int, *parts: object) -> int:
    raw = ":".join([str(master_seed), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "big")


def _rng(master_seed: int, *parts: object) -> random.Random:
    return random.Random(_derive_seed(master_seed, *parts))


def _stable_id(seed: int, kind: str, *parts: object) -> str:
    raw = ":".join([str(seed), kind, *(str(part) for part in parts)])
    return f"{kind}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:20]}"


def _opaque_id(secret: bytes, kind: str, canonical_value: str) -> str:
    digest = hmac.new(secret, f"{kind}:{canonical_value}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{kind}_{digest[:32]}"


def _text_for(theme: str, state: str, response: str, scenario_desc: str, rng: random.Random) -> tuple[str, list[str]]:
    """Intentionally simple, transparent language for smoke tests only."""
    pools = {
        "rejection": [
            "I keep wondering whether the silence means they are annoyed with me.",
            "Part of me worries I will be left out, though I may be reading too much into it.",
        ],
        "failure": [
            "I made a mistake and keep thinking about what might go wrong next.",
            "I want to do well, but I am worried this will turn into a bigger problem.",
        ],
        "uncertainty": [
            "I do not know what will happen, so I would rather wait for more information.",
            "The uncertainty is uncomfortable, but there may be several explanations.",
        ],
        "loss_of_control": [
            "The changes make it difficult to plan what I can do next.",
            "I would like to know which parts of this decision I can influence.",
        ],
        "fairness": [
            "The decision does not seem fair to me, although I might be missing some context.",
            "I want to understand how that decision was made before judging it.",
        ],
        "belonging": [
            "Everyone seemed occupied, and I felt a little out of place.",
            "I was unsure whether I was included in the plan, so I asked rather than assume.",
        ],
        "competence": [
            "I am not sure I handled that well, and I keep comparing my work with everyone else's.",
            "I worry that I am not quite capable enough for this, even though I have prepared.",
        ],
        "safety": [
            "I would like to understand the possible risks before deciding what to do.",
            "I felt more comfortable once I knew what the next steps would be.",
        ],
        "none": [
            "The meeting started late because the previous session ran over.",
            "I finished the task and sent the file before the deadline.",
        ],
    }
    text = rng.choice(pools[theme])
    if state == "calm":
        text += " I can take a little time and decide what to do."
    elif state == "mixed":
        text += " I feel two ways about it, and I am not sure which reaction makes sense."
    elif state == "hopeful":
        text += " I think there is a reasonable way forward."
    elif state == "frustrated":
        text += " It is frustrating, but I can still work out my next step."
    elif state == "anxious":
        text += " I keep replaying it in my head."
    elif state == "sad":
        text += " It left me feeling low for a while."
    if response == "approach" and rng.random() < 0.35:
        text += " I decided to ask them directly."
    elif response == "avoid" and rng.random() < 0.35:
        text += " I left it for now instead of bringing it up."
    elif response == "appease" and rng.random() < 0.35:
        text += " I agreed for now because I did not want to make the discussion harder."
    elif response == "confront" and rng.random() < 0.35:
        text += " I told them directly that I disagreed."
    elif response == "negotiate" and rng.random() < 0.35:
        text += " I suggested that we talk through another option."
    elif response == "observe" and rng.random() < 0.35:
        text += " I decided to listen a little longer before responding."

    # Include the sampled context in a restrained way; this remains a toy template.
    if theme != "none" and rng.random() < 0.30:
        text = f"Thinking about {scenario_desc.lower()}, {text[0].lower()}{text[1:]}"
    return text, [scenario_desc]


def _sample_profile(seed: int, person_index: int) -> dict[str, Any]:
    rng = _rng(seed, "profile", person_index)
    return {
        "person_id": _stable_id(seed, "person", person_index),
        "profile_version": "profile-ontology-smoke-0.3",
        "dimensions": {
            "concern_theme": rng.choice(THEMES),
            "concern_salience": rng.choice(("low", "medium", "high")),
            "state_tendency": rng.choice(STATES),
            "response_tendency": rng.choice(RESPONSES),
            "self_appraisal": rng.choice(SELF_APPRAISALS),
            "ambivalence": rng.choice((True, False)),
            "profile_disclosure": rng.choice(DISCLOSURES),
        },
        "sampler": {"name": "independent_stage_random_streams", "version": VERSION, "seed": seed},
        "generation_notes": ["Synthetic authoring control only; not psychological truth."],
    }


def _sample_person_texts(
    seed: int,
    person_index: int,
    person_id: str,
    profile: dict[str, Any],
    texts_per_person: int,
    backend: str = "smoke",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    texts: list[dict[str, Any]] = []
    intents: list[dict[str, Any]] = []
    scenarios: dict[str, dict[str, Any]] = {}
    concern_theme = profile["dimensions"]["concern_theme"]
    response = profile["dimensions"]["response_tendency"]

    for text_index in range(texts_per_person):
        scenario_rng = _rng(seed, "scenario", person_index, text_index)
        scenario_id, scenario_desc, domain = scenario_rng.choice(SCENARIOS)

        intention_rng = _rng(seed, "intent", person_index, text_index)
        if intention_rng.random() < 0.22:
            expressed_theme, generator_realized = "none", False
        elif intention_rng.random() < 0.12:
            alternatives = [theme for theme in THEMES if theme != concern_theme]
            expressed_theme, generator_realized = intention_rng.choice(alternatives), False
        else:
            expressed_theme, generator_realized = concern_theme, concern_theme != "none"

        state_rng = _rng(seed, "state", person_index, text_index)
        state = profile["dimensions"]["state_tendency"] if text_index == 0 else state_rng.choice(STATES)

        # Generate text via the selected backend.
        language_rng = _rng(seed, "language", person_index, text_index)
        if backend == "smoke":
            text, _ = _text_for(expressed_theme, state, response, scenario_desc, language_rng)
            generator_id = VERSION
            template_family_id = "smoke-template-v1"
            backend_scenario_id = scenario_id
            backend_domain = domain
            backend_scenario_desc = scenario_desc
        else:
            from .generation_backends import curated_text_family, structural_text_family

            if backend == "curated":
                result = curated_text_family(seed, person_index, text_index, profile)
            elif backend == "structural":
                result = structural_text_family(seed, person_index, text_index, profile)
            else:
                raise ValueError(f"Unknown backend: {backend}")
            text = result["text"]
            backend_scenario_id = result["scenario_id"]
            backend_domain = result["domain"]
            generator_id = result["generator_id"]
            template_family_id = result["template_family_id"]
            backend_scenario_desc = f"{backend} scenario"

        scenario = {
            "scenario_id": backend_scenario_id,
            "description": backend_scenario_desc,
            "domain": backend_domain,
        }
        scenarios[backend_scenario_id] = scenario

        source_rng = _rng(seed, "source", person_index, text_index)
        source_genre = source_rng.choice(SOURCE_GENRES)
        text_id = _stable_id(seed, "text", person_index, text_index)
        # Synthetic relative time is deterministic and deliberately not exposed exactly.
        relative_day = text_index * 19
        text_record = {
            "text_id": text_id,
            "person_id": person_id,
            "sequence_index": text_index,
            "relative_day": relative_day,
            "scenario_id": backend_scenario_id,
            "domain": backend_domain,
            "source_genre": source_genre,
            "text": text,
        }
        texts.append(text_record)
        intents.append({
            "text_id": text_id,
            "person_id": person_id,
            "intended_dimensions": {
                "concern_theme": expressed_theme,
                "profile_theme_realized_by_generator": generator_realized,
            },
            "state": state,
            "generation_intent": "Express a natural response to the scenario; do not state a trait inventory.",
            "generator_version": generator_id,
            "template_family_id": template_family_id,
        })

    return texts, intents, list(scenarios.values())


def _true_metadata(texts: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "source_genres": [text["source_genre"] for text in texts],
        "domains": [text["domain"] for text in texts],
        "scenario_types": [text["scenario_id"] for text in texts],
        "relative_time_gaps_weeks": [
            (texts[index]["relative_day"] - texts[index - 1]["relative_day"] + 3) // 7
            for index in range(1, len(texts))
        ],
    }


def _other_value(current: str, choices: tuple[str, ...], rng: random.Random) -> str:
    alternatives = [choice for choice in choices if choice != current]
    if not alternatives:
        raise GenerationError("Cannot perturb metadata: no alternative value exists")
    return rng.choice(alternatives)


def _apply_condition(true_metadata: dict[str, Any], condition: str, seed: int, family_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return visible metadata and a private transformation audit record."""
    rng = _rng(seed, "metadata-condition", family_id, condition)
    shown = json.loads(_canonical_json(true_metadata))
    audit: dict[str, Any] = {"condition": condition, "withheld_fields": [], "transformations": []}

    if condition == "text_only":
        return {}, audit
    if condition == "minimal":
        minimal = {}
        if true_metadata["relative_time_gaps_weeks"]:
            minimal["relative_time_gaps_weeks"] = list(true_metadata["relative_time_gaps_weeks"])
        return minimal, audit
    if condition == "contextual":
        return shown, audit
    if condition == "incomplete":
        fields = list(shown)
        # Randomly withhold about half the fields, while retaining at least one.
        rng.shuffle(fields)
        count_to_remove = max(1, len(fields) // 2) if fields else 0
        withheld = fields[:count_to_remove]
        for field in withheld:
            shown.pop(field, None)
        audit["withheld_fields"] = withheld
        return shown, audit
    if condition == "noisy":
        # Plausible source-genre substitution; only one item is corrupted.
        index = rng.randrange(len(shown["source_genres"]))
        old = shown["source_genres"][index]
        new = _other_value(old, SOURCE_GENRES, rng)
        shown["source_genres"][index] = new
        audit["transformations"].append({"field": "source_genres", "index": index, "true_value": old, "visible_value": new, "reason": "plausible_metadata_noise"})
        return shown, audit
    if condition == "misleading":
        # Replace one domain with a plausible but false contextual domain.
        index = rng.randrange(len(shown["domains"]))
        old = shown["domains"][index]
        new = _other_value(old, DOMAINS, rng)
        shown["domains"][index] = new
        audit["transformations"].append({"field": "domains", "index": index, "true_value": old, "visible_value": new, "reason": "deliberately_contradictory_context"})
        return shown, audit
    raise ValueError(f"Unsupported metadata condition: {condition}")


def _initialize_databases(generation_db: Path, oracle_db: Path) -> tuple[sqlite3.Connection, sqlite3.Connection]:
    generation = sqlite3.connect(generation_db)
    oracle = sqlite3.connect(oracle_db)
    generation.execute("PRAGMA foreign_keys=ON")
    oracle.execute("PRAGMA foreign_keys=ON")
    generation.executescript("""
        CREATE TABLE persons (
            person_id TEXT PRIMARY KEY,
            cohort TEXT NOT NULL
        );
        CREATE TABLE scenarios (
            scenario_id TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            domain TEXT NOT NULL
        );
        CREATE TABLE texts (
            text_id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL REFERENCES persons(person_id),
            scenario_id TEXT NOT NULL REFERENCES scenarios(scenario_id),
            sequence_index INTEGER NOT NULL,
            relative_day INTEGER NOT NULL,
            source_genre TEXT NOT NULL,
            domain TEXT NOT NULL,
            text TEXT NOT NULL,
            generator_version TEXT NOT NULL
        );
        CREATE INDEX texts_person_idx ON texts(person_id, sequence_index);
    """)
    oracle.executescript("""
        CREATE TABLE profiles (
            person_id TEXT PRIMARY KEY,
            profile_json TEXT NOT NULL
        );
        CREATE TABLE generation_intents (
            text_id TEXT PRIMARY KEY,
            person_id TEXT NOT NULL,
            intent_json TEXT NOT NULL
        );
        CREATE TABLE task_linkage (
            task_id TEXT PRIMARY KEY,
            canonical_task_id TEXT NOT NULL,
            case_family_id TEXT NOT NULL,
            person_id TEXT NOT NULL,
            condition TEXT NOT NULL,
            task_type TEXT NOT NULL,
            canonical_text_ids_json TEXT NOT NULL
        );
        CREATE TABLE metadata_audit (
            task_id TEXT PRIMARY KEY REFERENCES task_linkage(task_id),
            true_metadata_json TEXT NOT NULL,
            visible_metadata_json TEXT NOT NULL,
            transformation_audit_json TEXT NOT NULL
        );
        CREATE TABLE aliases (
            opaque_id TEXT PRIMARY KEY,
            canonical_id TEXT NOT NULL,
            kind TEXT NOT NULL
        );
        CREATE TABLE private_run_values (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    """)
    return generation, oracle


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _canonical_content_fingerprint(records: list[dict[str, Any]]) -> str:
    normalized: list[dict[str, Any]] = []
    for record in records:
        item = {key: value for key, value in record.items() if key not in {"task_id"}}
        normalized_texts = []
        for index, text in enumerate(item["texts"]):
            normalized_texts.append({**text, "text_id": f"TEXT-{index}"})
        item["texts"] = normalized_texts
        normalized.append(item)
    normalized.sort(key=_canonical_json)
    raw = _canonical_json(normalized).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()



def _publish_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing an existing path on Linux."""
    if os.name == "posix" and hasattr(ctypes.CDLL(None), "renameat2"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        at_fdcwd = -100
        rename_noreplace = 1
        result = renameat2(
            at_fdcwd,
            os.fsencode(source),
            at_fdcwd,
            os.fsencode(destination),
            rename_noreplace,
        )
        if result == 0:
            return
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise FileExistsError(f"Run path already exists; refusing to overwrite: {destination}")
        raise OSError(error_number, os.strerror(error_number), str(destination))

    # Windows os.rename refuses an existing destination. Other POSIX platforms
    # are checked immediately before rename; Linux (the primary target) uses
    # RENAME_NOREPLACE above to close the destination race.
    if destination.exists():
        raise FileExistsError(f"Run path already exists; refusing to overwrite: {destination}")
    os.rename(source, destination)

def generate(
    seed: int,
    people: int,
    out: str | Path,
    texts_per_person: int = 3,
    include_all_conditions: bool = True,
    *,
    project_root: str | Path | None = None,
    backend: str = "smoke",
) -> Path:
    """Generate and atomically publish a new immutable run directory.

    `out` must not exist. Candidate tasks are written to `candidate/tasks`; all
    databases, seed material and linkage are private and separate from that tree.
    """
    if people < 1 or texts_per_person < 1:
        raise ValueError("people and texts_per_person must be >= 1")
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if backend not in BACKEND_FAMILIES:
        raise ValueError(f"Unknown backend: {backend}. Available: {sorted(BACKEND_FAMILIES)}")

    config = load_project_config(project_root)
    configured_conditions = tuple(config.generation["metadata_conditions"])
    conditions = configured_conditions if include_all_conditions else tuple(
        condition for condition in ("text_only", "contextual") if condition in configured_conditions
    )
    if not conditions:
        raise ValueError("No metadata conditions remain after applying --two-conditions")

    base = Path(out).expanduser().resolve()
    if base.exists():
        raise FileExistsError(f"Run path already exists; generation never overwrites: {base}")
    base.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{base.name}.tmp-", dir=base.parent))

    try:
        candidate_dir = temp / "candidate" / "tasks"
        oracle_dir = temp / "oracle"
        private_dir = temp / "private"
        candidate_dir.mkdir(parents=True)
        oracle_dir.mkdir(mode=0o700)
        private_dir.mkdir(mode=0o700)
        os.chmod(oracle_dir, 0o700)
        os.chmod(private_dir, 0o700)
        generation_db_path = private_dir / "generation.sqlite"
        oracle_db_path = oracle_dir / "oracle.sqlite"
        generation_db, oracle_db = _initialize_databases(generation_db_path, oracle_db_path)
        alias_secret = secrets.token_bytes(32)
        run_id = f"run-{uuid.uuid4().hex}"

        all_profiles: list[dict[str, Any]] = []
        all_intents: list[dict[str, Any]] = []
        candidate_records_for_fingerprint: list[dict[str, Any]] = []
        scenario_rows: dict[str, dict[str, Any]] = {}
        task_count = 0

        try:
            generation_db.execute("BEGIN")
            oracle_db.execute("BEGIN")
            for person_index in range(people):
                profile = _sample_profile(seed, person_index)
                person_id = profile["person_id"]
                all_profiles.append(profile)
                generation_db.execute(
                    "INSERT INTO persons(person_id, cohort) VALUES (?, ?)",
                    (person_id, "smoke-cohort-v1"),
                )
                oracle_db.execute(
                    "INSERT INTO profiles(person_id, profile_json) VALUES (?, ?)",
                    (person_id, _canonical_json(profile)),
                )

                texts, intents, scenarios = _sample_person_texts(seed, person_index, person_id, profile, texts_per_person, backend=backend)
                all_intents.extend(intents)
                for scenario in scenarios:
                    scenario_rows[scenario["scenario_id"]] = scenario
                    generation_db.execute(
                        "INSERT OR IGNORE INTO scenarios(scenario_id, description, domain) VALUES (?, ?, ?)",
                        (scenario["scenario_id"], scenario["description"], scenario["domain"]),
                    )
                for text, intent in zip(texts, intents, strict=True):
                    generation_db.execute(
                        "INSERT INTO texts(text_id, person_id, scenario_id, sequence_index, relative_day, source_genre, domain, text, generator_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (text["text_id"], person_id, text["scenario_id"], text["sequence_index"], text["relative_day"], text["source_genre"], text["domain"], text["text"], VERSION),
                    )
                    oracle_db.execute(
                        "INSERT INTO generation_intents(text_id, person_id, intent_json) VALUES (?, ?, ?)",
                        (text["text_id"], person_id, _canonical_json(intent)),
                    )

                bundles: list[tuple[str, str, list[dict[str, Any]]]] = [
                    (f"single-{text['text_id']}", "single_text", [text]) for text in texts
                ]
                if len(texts) > 1:
                    bundles.append(("longitudinal", "longitudinal", texts))

                for bundle_key, task_type, bundle_texts in bundles:
                    canonical_task_id = _stable_id(seed, "case", person_index, bundle_key)
                    family_id = _stable_id(seed, "family", person_index, bundle_key)
                    true_metadata = _true_metadata(bundle_texts)
                    for condition in conditions:
                        visible_metadata, metadata_audit = _apply_condition(true_metadata, condition, seed, family_id)
                        opaque_task_id = _opaque_id(alias_secret, "task", f"{canonical_task_id}:{condition}")
                        candidate_texts = []
                        for text_index, text_record in enumerate(bundle_texts):
                            opaque_text_id = _opaque_id(alias_secret, "text", f"{opaque_task_id}:{text_record['text_id']}")
                            candidate_texts.append({"text_id": opaque_text_id, "text": text_record["text"]})
                            oracle_db.execute(
                                "INSERT INTO aliases(opaque_id, canonical_id, kind) VALUES (?, ?, ?)",
                                (opaque_text_id, text_record["text_id"], "text"),
                            )
                        instruction = (
                            "Analyze only the supplied text and visible metadata. Distinguish explicit statements from supported interpretations. "
                            "Cite exact evidence spans with zero-based, half-open Unicode code-point offsets. State uncertainty and abstain when evidence is insufficient. "
                            "Do not diagnose or infer enduring personal characteristics. Return JSON matching the prediction schema."
                        )
                        task = {
                            "schema_version": SCHEMA_VERSION,
                            "task_id": opaque_task_id,
                            "task_type": task_type,
                            "texts": candidate_texts,
                            "visible_metadata": visible_metadata,
                            "language": "en",
                            "instruction": instruction,
                        }
                        task_path = candidate_dir / f"{opaque_task_id}.json"
                        _write_json(task_path, task)
                        os.chmod(task_path, 0o644)

                        oracle_db.execute(
                            "INSERT INTO task_linkage(task_id, canonical_task_id, case_family_id, person_id, condition, task_type, canonical_text_ids_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (opaque_task_id, canonical_task_id, family_id, person_id, condition, task_type, _canonical_json([t["text_id"] for t in bundle_texts])),
                        )
                        oracle_db.execute(
                            "INSERT INTO metadata_audit(task_id, true_metadata_json, visible_metadata_json, transformation_audit_json) VALUES (?, ?, ?, ?)",
                            (opaque_task_id, _canonical_json(true_metadata), _canonical_json(visible_metadata), _canonical_json(metadata_audit)),
                        )
                        oracle_db.execute(
                            "INSERT INTO aliases(opaque_id, canonical_id, kind) VALUES (?, ?, ?)",
                            (opaque_task_id, canonical_task_id, "task"),
                        )
                        candidate_records_for_fingerprint.append(task)
                        task_count += 1

            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("master_seed", str(seed)))
            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("alias_secret_hex", alias_secret.hex()))
            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("run_id", run_id))
            generation_db.commit()
            oracle_db.commit()
        except Exception:
            generation_db.rollback()
            oracle_db.rollback()
            raise
        finally:
            generation_db.close()
            oracle_db.close()

        content_fingerprint = _canonical_content_fingerprint(candidate_records_for_fingerprint)
        manifest = {
            "manifest_version": 1,
            "run_id": run_id,
            "generator_version": VERSION,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "people_count": people,
            "texts_per_person": texts_per_person,
            "candidate_task_count": task_count,
            "conditions_generated": list(conditions),
            "dataset_content_sha256": content_fingerprint,
            "config_sha256": config.config_hashes,
            "storage": {
                "candidate_tasks": "candidate/tasks/",
                "generation_database": "private/generation.sqlite",
                "oracle_database": "oracle/oracle.sqlite",
            },
            "security_note": "Only candidate/tasks/ may be exposed to a candidate. Mount one task file per isolated session. Never mount private/ or oracle/.",
            "validity_note": "Smoke-test generator only. Synthetic intent is not human gold or psychological truth.",
        }
        _write_json(temp / "generation_manifest.json", manifest)
        (candidate_dir.parent / "README.md").write_text(
            "# Candidate task export\n\n"
            "This directory contains sanitized task payloads only. Mount exactly one task JSON file, read-only, "
            "into a fresh isolated candidate session. Do not mount the parent run directory or either private store.\n",
            encoding="utf-8",
        )
        os.chmod(oracle_db_path, 0o600)
        os.chmod(generation_db_path, 0o600)
        # Ensure atomic publication on the same filesystem and reject races.
        _publish_directory_no_replace(temp, base)
        return base
    except Exception as exc:
        shutil.rmtree(temp, ignore_errors=True)
        if isinstance(exc, (ValueError, TypeError, PermissionError, FileExistsError)):
            raise
        raise GenerationError(f"Generation failed; no completed run was published: {exc}") from exc
