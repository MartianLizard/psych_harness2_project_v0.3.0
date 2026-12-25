"""Additional offline deterministic generation backends.

The existing smoke backend remains the default and is not promoted to human gold.
These backends are deliberately small, auditable fixtures for pipeline and
counterfactual testing only.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Iterable

from .generator import _rng, _stable_id

CURATED_VERSION = "curated-deterministic-0.4.0"
STRUCTURAL_VERSION = "structural-deterministic-0.4.0"


@dataclass(frozen=True)
class StageContract:
    stage_id: str
    version: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


GENERATION_STAGES = (
    StageContract("profile_sampling", "1.0", ("master_seed", "stable_person_id"), ("profile",)),
    StageContract("scenario_sampling", "1.0", ("master_seed", "stable_person_id", "text_index"), ("scenario",)),
    StageContract("short_term_state_sampling", "1.0", ("master_seed", "profile", "text_index"), ("state",)),
    StageContract("intention_planning", "1.0", ("master_seed", "profile", "scenario", "state"), ("intention",)),
    StageContract("text_generation", "1.0", ("master_seed", "intention", "scenario", "state"), ("text",)),
    StageContract("true_metadata_generation", "1.0", ("master_seed", "scenario", "text"), ("metadata",)),
    StageContract("metadata_condition_transform", "1.0", ("master_seed", "true_metadata", "condition"), ("visible_metadata", "audit")),
    StageContract("leakage_audit", "1.0", ("candidate_tasks", "private_provenance"), ("audit_report",)),
    StageContract("human_review_export", "1.0", ("candidate_tasks", "text_records"), ("review_export",)),
)


_CURATED_SEEDS = (
    ("feedback", "A colleague asked for feedback: “Your notes helped,” they said. I thought they might only be trying to be kind.", "work"),
    ("silence", "We have not exchanged messages for a week. I may be excluded, or they may simply be busy.", "relationship"),
    ("change", "The schedule changed again. I am making a new plan rather than assuming the reason.", "daily_life"),
    ("decision", "The proposal was divided: one choice felt fair, while another protected people with less power.", "social"),
)


_STRUCTURAL_PARTS = (
    ("ANALYSIS", "Current constraint:", "Next test:"),
    ("OBSERVER", "What was heard:", "What remains unclear:"),
)


def derive_stage_seed(master_seed: int, stage_id: str, stable_entity_id: str) -> int:
    raw = f"{master_seed}:{stage_id}:{stable_entity_id}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big")


def curated_text_family(master_seed: int, person_index: int, text_index: int, profile: dict[str, Any]) -> dict[str, Any]:
    """Human-authored seed constraints with deterministic family selection."""
    entity = f"person-{person_index}:text-{text_index}"
    rng = random.Random(derive_stage_seed(master_seed, "curated_text_generation", entity))
    seed_index = rng.randrange(len(_CURATED_SEEDS))
    scenario_id, text, domain = _CURATED_SEEDS[seed_index]
    disclosure = profile["dimensions"]["profile_disclosure"]
    ambiguity = " I cannot tell which explanation is more likely." if disclosure in {"subtle", "low"} else ""
    return {
        "text": text + ambiguity,
        "scenario_id": f"curated_{scenario_id}",
        "domain": domain,
        "template_family_id": "human_authored_seed_v1",
        "generator_id": CURATED_VERSION,
    }


def structural_text_family(master_seed: int, person_index: int, text_index: int, profile: dict[str, Any]) -> dict[str, Any]:
    """Second structurally distinct bullet/label generator family."""
    entity = f"person-{person_index}:text-{text_index}"
    rng = random.Random(derive_stage_seed(master_seed, "structural_text_generation", entity))
    label, observed, next_step = _STRUCTURAL_PARTS[rng.randrange(len(_STRUCTURAL_PARTS))]
    state = profile["dimensions"]["state_tendency"]
    theme = profile["dimensions"]["concern_theme"]
    text = f"{label}: {observed} The situation prompted a state of {state}. {next_step} Consider whether {theme} is supported by this account."
    return {
        "text": text,
        "scenario_id": "structural_review",
        "domain": "daily_life",
        "template_family_id": "structured_note_v1",
        "generator_id": STRUCTURAL_VERSION,
    }


def declared_profile_effects() -> dict[str, dict[str, Any]]:
    """Document implemented authoring-control effects without human-trait claims."""
    return {
        "concern_theme": {"effect": "selects theme in smoke/curated/structural fixtures", "realization": "0.35-0.78", "absent_allowed": True},
        "concern_salience": {"effect": "changes additive ambiguity and prominence probability", "realization": "low 0.15, medium 0.45, high 0.75", "absent_allowed": True},
        "state_tendency": {"effect": "state-specific suffix in smoke and structured state label", "realization": "text_index dependent", "absent_allowed": True},
        "response_tendency": {"effect": "probabilistic response suffix", "realization": "0.35 in smoke backend", "absent_allowed": True},
        "self_appraisal": {"effect": "influences uncertainty/appraisal wording", "realization": "0.25-0.60", "absent_allowed": True},
        "ambivalence": {"effect": "adds mixed/alternative wording", "realization": "0.60 when true", "absent_allowed": True},
        "profile_disclosure": {"effect": "controls low/subtle disclosure vs fuller prose", "realization": "subtle/low can remain ambiguous", "absent_allowed": True},
    }
