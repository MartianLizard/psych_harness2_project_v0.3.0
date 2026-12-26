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

import yaml

from .config import load_project_config
from .sampling import (
    build_coverage_report,
    sample_profile_dimensions,
    sample_text_attributes,
    validate_sampling_design,
)

VERSION = "smoke-generator-0.3.1"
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
CONCERN_MULTIPLICITIES = ("single", "competing")

# Documented probabilistic profile-dimension effects (authoring controls only).
SALIENCE_REALIZATION_PROBABILITIES = {"low": 0.15, "medium": 0.45, "high": 0.75}
SALIENCE_FRAMING_PROBABILITIES = {"low": 0.10, "medium": 0.30, "high": 0.55}
SELF_APPRAISAL_REALIZATION_PROBABILITIES = {
    "self_doubt": 0.60,
    "self_trust": 0.40,
    "context_dependent": 0.45,
    "unspecified": 0.0,
}
AMBIVALENCE_REALIZATION_PROBABILITY = 0.60
COMPETING_CONCERN_REALIZATION_PROBABILITY = 0.35
DISCLOSURE_SUPPRESSION_PROBABILITIES = {"subtle": 0.0, "partial": 0.0, "low": 0.0, "none": 0.80}
DISCLOSURE_HEDGE_PROBABILITIES = {"subtle": 0.55, "low": 0.65, "partial": 0.20, "none": 0.0}

SELF_APPRAISAL_PHRASES = {
    "self_doubt": (
        "I doubt whether I handled it well.",
        "I am not sure I made the right call.",
        "I keep questioning my part in it.",
    ),
    "self_trust": (
        "I think I handled it reasonably well.",
        "I trust my judgment on this more than I did before.",
        "I am comfortable with the choice I made.",
    ),
    "context_dependent": (
        "How I see my part depends on the situation.",
        "I am not sure how much of this is about me and how much is the context.",
        "My view of my own role changes with what else is going on.",
    ),
}
AMBIVALENCE_PHRASES = (
    "I can see both sides of this.",
    "Part of me wants to act, while another part wants to wait.",
    "I am torn between two reactions.",
)
DISCLOSURE_HEDGE_PHRASES = (
    "I cannot tell which explanation is more likely.",
    "I may be reading too much into it.",
    "I am still unsure how to put it into words.",
)

BACKEND_FAMILIES = {
    "smoke": VERSION,
    "curated": "curated-deterministic-0.5.0",
    "structural": "structural-deterministic-0.5.0",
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


def _profile_language_modifiers(dimensions: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Roll the shared probabilistic language effects for profile dimensions.

    Each dimension has a documented realization probability, multiple possible
    phrasings and a non-realization outcome; no dimension maps deterministically
    to a single phrase.  Every roll is taken so streams remain deterministic.
    """
    disclosure = dimensions.get("profile_disclosure", "partial")
    suppression_p = DISCLOSURE_SUPPRESSION_PROBABILITIES.get(disclosure, 0.0)
    suppressed = rng.random() < suppression_p
    hedge_p = DISCLOSURE_HEDGE_PROBABILITIES.get(disclosure, 0.0)
    hedged = (not suppressed) and rng.random() < hedge_p
    hedge_phrase = rng.choice(DISCLOSURE_HEDGE_PHRASES) if hedged else None

    appraisal = dimensions.get("self_appraisal", "unspecified")
    appraisal_p = SELF_APPRAISAL_REALIZATION_PROBABILITIES.get(appraisal, 0.0)
    appraisal_realized = (
        (not suppressed)
        and appraisal in SELF_APPRAISAL_PHRASES
        and rng.random() < appraisal_p
    )
    appraisal_phrase = rng.choice(SELF_APPRAISAL_PHRASES[appraisal]) if appraisal_realized else None

    ambivalence = bool(dimensions.get("ambivalence", False))
    ambivalence_p = AMBIVALENCE_REALIZATION_PROBABILITY if ambivalence else 0.0
    ambivalence_realized = (not suppressed) and rng.random() < ambivalence_p
    ambivalence_phrase = rng.choice(AMBIVALENCE_PHRASES) if ambivalence_realized else None

    return {
        "profile_disclosure": {
            "value": disclosure,
            "suppressed_theme_content": suppressed,
            "suppression_probability": suppression_p,
            "hedged": hedged,
            "hedge_probability": hedge_p,
            "hedge_phrase": hedge_phrase,
        },
        "self_appraisal": {
            "value": appraisal,
            "realized": appraisal_realized,
            "probability": appraisal_p,
            "phrase": appraisal_phrase,
        },
        "ambivalence": {
            "value": ambivalence,
            "realized": ambivalence_realized,
            "probability": ambivalence_p,
            "phrase": ambivalence_phrase,
        },
    }


def _modifier_phrases(modifiers: dict[str, Any]) -> list[str]:
    phrases: list[str] = []
    if modifiers["self_appraisal"]["phrase"]:
        phrases.append(modifiers["self_appraisal"]["phrase"])
    if modifiers["ambivalence"]["phrase"]:
        phrases.append(modifiers["ambivalence"]["phrase"])
    if modifiers["profile_disclosure"]["hedge_phrase"]:
        phrases.append(modifiers["profile_disclosure"]["hedge_phrase"])
    return phrases


def _text_for(
    theme: str,
    state: str,
    response: str,
    scenario_desc: str,
    rng: random.Random,
    dimensions: dict[str, Any] | None = None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Intentionally simple, transparent language for smoke tests only."""
    dims = dimensions or {}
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
    modifiers = _profile_language_modifiers(dims, rng)
    suppressed = modifiers["profile_disclosure"]["suppressed_theme_content"]
    salience = dims.get("concern_salience", "medium")
    framing_p = SALIENCE_FRAMING_PROBABILITIES.get(salience, 0.30)
    framing_realized = (not suppressed) and theme != "none" and rng.random() < framing_p
    modifiers["concern_salience"] = {
        "value": salience,
        "context_framing_realized": framing_realized,
        "context_framing_probability": framing_p,
    }

    # Low-disclosure suppression removes theme-specific content, not the scenario.
    text = rng.choice(pools["none" if suppressed else theme])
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
    response_realized = False
    if response == "approach" and rng.random() < 0.35:
        text += " I decided to ask them directly."
        response_realized = True
    elif response == "avoid" and rng.random() < 0.35:
        text += " I left it for now instead of bringing it up."
        response_realized = True
    elif response == "appease" and rng.random() < 0.35:
        text += " I agreed for now because I did not want to make the discussion harder."
        response_realized = True
    elif response == "confront" and rng.random() < 0.35:
        text += " I told them directly that I disagreed."
        response_realized = True
    elif response == "negotiate" and rng.random() < 0.35:
        text += " I suggested that we talk through another option."
        response_realized = True
    elif response == "observe" and rng.random() < 0.35:
        text += " I decided to listen a little longer before responding."
        response_realized = True
    modifiers["response_tendency"] = {
        "value": response,
        "realized": response_realized,
        "probability": 0.35,
    }

    # Salience modulates the probability of foregrounding scenario context.
    if framing_realized:
        opening = text if text.startswith("I ") else f"{text[0].lower()}{text[1:]}"
        text = f"{scenario_desc}, {opening}"
    for phrase in _modifier_phrases(modifiers):
        text += " " + phrase
    return text, [scenario_desc], modifiers


def _sample_profile(
    seed: int,
    person_index: int,
    sampled_dimensions: dict[str, Any] | None = None,
    design: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if sampled_dimensions is None:
        rng = _rng(seed, "profile", person_index)
        sampled_dimensions = {
            "concern_theme": rng.choice(THEMES),
            "concern_multiplicity": rng.choice(CONCERN_MULTIPLICITIES),
            "concern_salience": rng.choice(("low", "medium", "high")),
            "state_tendency": rng.choice(STATES),
            "response_tendency": rng.choice(RESPONSES),
            "self_appraisal": rng.choice(SELF_APPRAISALS),
            "ambivalence": rng.choice((True, False)),
            "profile_disclosure": rng.choice(DISCLOSURES),
        }
    dimensions = dict(sampled_dimensions)
    primary_theme = dimensions.get("concern_theme", "none")
    multiplicity = dimensions.get("concern_multiplicity", "single")
    if multiplicity == "competing":
        candidates = [theme for theme in THEMES if theme not in {primary_theme, "none"}]
        secondary_theme = (
            _rng(seed, "secondary_concern", person_index).choice(candidates)
            if candidates
            else "none"
        )
    else:
        secondary_theme = "none"
    dimensions["secondary_concern_theme"] = secondary_theme
    sampler: dict[str, Any] = {
        "name": "constrained_stratified_marginal",
        "version": design["version"] if design else VERSION,
        "seed": seed,
        "note": "Synthetic authoring control only; not psychological truth.",
    }
    if design is not None:
        sampler["target_proportions"] = design.get("axes", {})
    return {
        "person_id": _stable_id(seed, "person", person_index),
        "profile_version": "profile-ontology-smoke-0.4",
        "dimensions": dimensions,
        "sampler": sampler,
        "generation_notes": ["Synthetic authoring control only; not psychological truth."],
    }


def _sample_person_texts(
    seed: int,
    person_index: int,
    person_id: str,
    profile: dict[str, Any],
    texts_per_person: int,
    backend: str = "smoke",
    text_attributes: list[dict[str, Any]] | None = None,
    scenario_overrides: list[str | None] | None = None,
    state_overrides: list[str | None] | None = None,
    stream_key: str | None = None,
    id_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    texts: list[dict[str, Any]] = []
    intents: list[dict[str, Any]] = []
    scenarios: dict[str, dict[str, Any]] = {}
    dimensions = profile["dimensions"]
    concern_theme = dimensions["concern_theme"]
    response = dimensions["response_tendency"]
    salience = dimensions["concern_salience"]

    def stream_rng(stage: str, index: int) -> random.Random:
        if stream_key is None:
            return _rng(seed, stage, person_index, index)
        return _rng(seed, stage, person_index, stream_key, index)

    for text_index in range(texts_per_person):
        text_attribute_row = (
            text_attributes[text_index] if text_attributes is not None else {}
        )
        scenario_rng = stream_rng("scenario", text_index)
        requested_scenario = text_attribute_row.get("scenario_id")
        if scenario_overrides is not None and scenario_overrides[text_index] is not None:
            requested_scenario = scenario_overrides[text_index]
        if requested_scenario is not None:
            matches = [scenario for scenario in SCENARIOS if scenario[0] == requested_scenario]
            if not matches:
                raise ValueError(f"Sampling design references unknown scenario_id: {requested_scenario!r}")
            scenario_id, scenario_desc, domain = matches[0]
        else:
            scenario_id, scenario_desc, domain = scenario_rng.choice(SCENARIOS)

        intention_rng = stream_rng("intent", text_index)
        theme_realization_probability = (
            SALIENCE_REALIZATION_PROBABILITIES[salience] if concern_theme != "none" else 0.0
        )
        competing_theme = dimensions.get("secondary_concern_theme", "none")
        multiplicity = dimensions.get("concern_multiplicity", "single")
        competing_probability = (
            COMPETING_CONCERN_REALIZATION_PROBABILITY
            if multiplicity == "competing" and competing_theme not in {"none", concern_theme}
            else 0.0
        )
        secondary_realized = False
        if concern_theme != "none" and intention_rng.random() < theme_realization_probability:
            expressed_theme, generator_realized = concern_theme, True
        else:
            generator_realized = False
            if competing_probability and intention_rng.random() < competing_probability:
                expressed_theme = competing_theme
                secondary_realized = True
            elif concern_theme == "none":
                expressed_theme = "none"
            else:
                alternatives = [theme for theme in THEMES if theme != concern_theme]
                expressed_theme = intention_rng.choice(alternatives)
                secondary_realized = (
                    expressed_theme == competing_theme and competing_probability > 0
                )

        state_rng = stream_rng("state", text_index)
        state = dimensions["state_tendency"] if text_index == 0 else state_rng.choice(STATES)
        if state_overrides is not None and state_overrides[text_index] is not None:
            state = state_overrides[text_index]

        # Generate text via the selected backend.
        language_rng = stream_rng("language", text_index)
        language_realization: dict[str, Any] = {}
        backend_text_index = (
            text_index
            if stream_key is None
            else _derive_seed(seed, "counterfactual-backend-index", stream_key, text_index)
        )
        if backend == "smoke":
            text, _, language_realization = _text_for(
                expressed_theme, state, response, scenario_desc, language_rng, dimensions
            )
            generator_id = VERSION
            template_family_id = "smoke-template-v1"
            backend_scenario_id = scenario_id
            backend_domain = domain
            backend_scenario_desc = scenario_desc
        else:
            from .generation_backends import curated_text_family, structural_text_family

            if backend == "curated":
                result = curated_text_family(
                    seed, person_index, backend_text_index, profile,
                    expressed_theme=expressed_theme, state=state,
                )
            elif backend == "structural":
                result = structural_text_family(
                    seed, person_index, backend_text_index, profile,
                    expressed_theme=expressed_theme, state=state,
                )
            else:
                raise ValueError(f"Unknown backend: {backend}")
            text = result["text"]
            language_realization = result.get("profile_realization", {})
            # Sampled scenario/source axes remain the canonical text metadata for
            # every backend; backend fixture scenario ids are descriptive only.
            backend_scenario_id = scenario_id
            backend_domain = domain
            generator_id = result["generator_id"]
            template_family_id = result["template_family_id"]
            backend_scenario_desc = f"{backend} scenario ({result['scenario_id']})"

        scenario = {
            "scenario_id": backend_scenario_id,
            "description": backend_scenario_desc,
            "domain": backend_domain,
        }
        scenarios[backend_scenario_id] = scenario

        source_rng = stream_rng("source", text_index)
        requested_source_genre = text_attribute_row.get("source_genre")
        if requested_source_genre is not None:
            if requested_source_genre not in SOURCE_GENRES:
                raise ValueError(
                    f"Sampling design references unknown source_genre: {requested_source_genre!r}"
                )
            source_genre = requested_source_genre
        else:
            source_genre = source_rng.choice(SOURCE_GENRES)
        if stream_key is None and id_key is None:
            text_id = _stable_id(seed, "text", person_index, text_index)
        else:
            text_id = _stable_id(
                seed, "text", person_index, id_key or stream_key, text_index
            )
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
        disclosure_record = language_realization.get("profile_disclosure") or {}
        suppressed = bool(disclosure_record.get("suppressed_theme_content", False))
        salience_record = {
            "value": salience,
            "theme_realization_intended": generator_realized,
            "theme_realization_probability": theme_realization_probability,
        }
        if language_realization.get("concern_salience"):
            salience_record.update(language_realization["concern_salience"])
        intents.append({
            "text_id": text_id,
            "person_id": person_id,
            "intended_dimensions": {
                "concern_theme": expressed_theme,
                "profile_theme_realized_by_generator": generator_realized,
            },
            "profile_realization": {
                "concern_theme": {
                    "value": concern_theme,
                    "expressed_theme": expressed_theme,
                    "intention_realized": generator_realized,
                    "realized": generator_realized and not suppressed,
                    "suppressed_by_disclosure": suppressed,
                    "realization_probability": theme_realization_probability,
                },
                "concern_salience": salience_record,
                "concern_multiplicity": {
                    "value": multiplicity,
                    "secondary_theme": competing_theme,
                    "secondary_realized": secondary_realized,
                    "secondary_realization_probability": competing_probability,
                },
                "secondary_concern_theme": {
                    "value": competing_theme,
                    "realized": secondary_realized,
                    "probability": competing_probability,
                },
                "state_tendency": {
                    "value": dimensions["state_tendency"],
                    "sampled_state": state,
                    "suffix_applied": bool(language_realization.get(
                        "state_applied",
                        state in {"calm", "mixed", "hopeful", "frustrated", "anxious", "sad"},
                    )),
                },
                "response_tendency": language_realization.get("response_tendency"),
                "self_appraisal": language_realization.get("self_appraisal"),
                "ambivalence": language_realization.get("ambivalence"),
                "profile_disclosure": language_realization.get("profile_disclosure"),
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
        CREATE TABLE sampling_design (
            version TEXT PRIMARY KEY,
            design_json TEXT NOT NULL
        );
        CREATE TABLE sampling_coverage (
            version TEXT PRIMARY KEY,
            report_json TEXT NOT NULL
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



def _load_ontology_yaml(name: str) -> dict[str, Any]:
    """Load an ontology YAML file from the data directory."""
    root = Path(__file__).resolve().parents[2]
    path = root / "data" / name

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate_generated_data_against_ontologies(
    all_profiles: list[dict[str, Any]], all_intents: list[dict[str, Any]]
) -> None:
    """Validate sampled profile dimension values and text dimension values
    against their respective ontologies at generation time.

    Raises ValueError if any sampled value is not a valid ontology value.
    """
    profile_ontology = _load_ontology_yaml("profile_ontology.yaml")
    text_ontology = _load_ontology_yaml("ontology.yaml")

    profile_dims = profile_ontology["dimensions"]
    text_dims = text_ontology["dimensions"]

    def _get_allowed_values(dim_def: Any) -> list[str]:
        """Extract allowed values from an ontology dimension definition.

        Handles both dict form ({"values": [...]}) and list form ([...]).
        """
        if isinstance(dim_def, dict):
            return dim_def["values"]
        return list(dim_def)

    # Validate profile dimension values against profile ontology
    for profile in all_profiles:
        dims = profile["dimensions"]
        for dim_name, dim_def in profile_dims.items():
            if dim_name not in dims:
                continue
            allowed = _get_allowed_values(dim_def)
            value = dims[dim_name]
            if value not in allowed:
                raise ValueError(
                    f"Profile dimension '{dim_name}' value '{value}' is not in "
                    f"allowed values {allowed} for profile {profile['person_id']}"
                )

    # Validate text dimension values (expressed_theme) against text ontology
    for intent in all_intents:
        expressed_theme = intent["intended_dimensions"]["concern_theme"]
        concern_themes = _get_allowed_values(text_dims["concern_themes"])
        if expressed_theme not in concern_themes:
            raise ValueError(
                f"Text intent expressed_theme '{expressed_theme}' is not in "
                f"allowed concern_themes values {concern_themes} for text {intent['text_id']}"
            )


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

    design = validate_sampling_design(config.generation["sampling_design"])
    required_profile_axes = {
        "concern_theme",
        "concern_salience",
        "state_tendency",
        "response_tendency",
        "self_appraisal",
        "ambivalence",
        "profile_disclosure",
        "concern_multiplicity",
    }
    missing_axes = sorted(required_profile_axes - set(design["axes"]))
    if missing_axes:
        raise ValueError(f"Sampling design is missing required profile axes: {missing_axes}")
    profile_dimensions, _ = sample_profile_dimensions(seed, people, design["axes"])
    text_attributes = sample_text_attributes(
        seed, people * texts_per_person, design.get("text_axes")
    )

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
        all_text_records: list[dict[str, Any]] = []
        candidate_records_for_fingerprint: list[dict[str, Any]] = []
        scenario_rows: dict[str, dict[str, Any]] = {}
        task_count = 0
        coverage_report_data: dict[str, Any] = {}

        try:
            generation_db.execute("BEGIN")
            oracle_db.execute("BEGIN")
            for person_index in range(people):
                profile = _sample_profile(
                    seed, person_index, profile_dimensions[person_index], design
                )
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

                person_text_attributes = text_attributes[
                    person_index * texts_per_person : (person_index + 1) * texts_per_person
                ]
                texts, intents, scenarios = _sample_person_texts(
                    seed,
                    person_index,
                    person_id,
                    profile,
                    texts_per_person,
                    backend=backend,
                    text_attributes=person_text_attributes,
                )
                all_intents.extend(intents)
                all_text_records.extend(texts)
                for scenario in scenarios:
                    scenario_rows[scenario["scenario_id"]] = scenario
                    generation_db.execute(
                        "INSERT OR IGNORE INTO scenarios(scenario_id, description, domain) VALUES (?, ?, ?)",
                        (scenario["scenario_id"], scenario["description"], scenario["domain"]),
                    )
                for text, intent in zip(texts, intents, strict=True):
                    generation_db.execute(
                        "INSERT INTO texts(text_id, person_id, scenario_id, sequence_index, relative_day, source_genre, domain, text, generator_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (text["text_id"], person_id, text["scenario_id"], text["sequence_index"], text["relative_day"], text["source_genre"], text["domain"], text["text"], intent["generator_version"]),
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

            coverage_report_data = build_coverage_report(
                seed,
                design,
                [profile["dimensions"] for profile in all_profiles],
                all_text_records,
            )
            if not coverage_report_data["matched"]:
                raise GenerationError("Realized sampling coverage does not match apportioned quotas")
            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("master_seed", str(seed)))
            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("alias_secret_hex", alias_secret.hex()))
            oracle_db.execute("INSERT INTO private_run_values(key, value) VALUES (?, ?)", ("run_id", run_id))
            oracle_db.execute(
                "INSERT INTO sampling_design(version, design_json) VALUES (?, ?)",
                (design["version"], _canonical_json(design)),
            )
            oracle_db.execute(
                "INSERT INTO sampling_coverage(version, report_json) VALUES (?, ?)",
                (design["version"], _canonical_json(coverage_report_data)),
            )
            generation_db.commit()
            oracle_db.commit()
        except Exception:
            generation_db.rollback()
            oracle_db.rollback()
            raise
        finally:
            generation_db.close()
            oracle_db.close()

        # Validate all generated data against ontologies before publishing
        validate_generated_data_against_ontologies(all_profiles, all_intents)

        content_fingerprint = _canonical_content_fingerprint(candidate_records_for_fingerprint)
        manifest = {
            "manifest_version": 1,
            "run_id": run_id,
            "generator_version": BACKEND_FAMILIES[backend],
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "people_count": people,
            "texts_per_person": texts_per_person,
            "candidate_task_count": task_count,
            "conditions_generated": list(conditions),
            "sampling_design_version": design["version"],
            "sampling_coverage_matched": coverage_report_data["matched"],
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
        sampling_design_path = oracle_dir / "sampling_design.json"
        sampling_coverage_path = oracle_dir / "sampling_coverage.json"
        _write_json(sampling_design_path, design)
        _write_json(sampling_coverage_path, coverage_report_data)
        os.chmod(sampling_design_path, 0o600)
        os.chmod(sampling_coverage_path, 0o600)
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
