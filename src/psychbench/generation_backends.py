"""Additional offline deterministic generation backends.

The existing smoke backend remains the default and is not promoted to human gold.
These backends are deliberately small, auditable fixtures for pipeline and
counterfactual testing only.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from .generator import (
    AMBIVALENCE_REALIZATION_PROBABILITY,
    BACKEND_FAMILIES,
    COMPETING_CONCERN_REALIZATION_PROBABILITY,
    DISCLOSURE_HEDGE_PROBABILITIES,
    DISCLOSURE_SUPPRESSION_PROBABILITIES,
    SALIENCE_FRAMING_PROBABILITIES,
    SALIENCE_REALIZATION_PROBABILITIES,
    SELF_APPRAISAL_REALIZATION_PROBABILITIES,
    _modifier_phrases,
    _profile_language_modifiers,
    _rng,
)

CURATED_VERSION = BACKEND_FAMILIES["curated"]
STRUCTURAL_VERSION = BACKEND_FAMILIES["structural"]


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


# Fixture sentences keyed by expressed theme. They are not human-reviewed.
_CURATED_SEEDS = {
    "rejection": (
        ("silence", "We have not exchanged messages for a week. They may not want me around, or they may simply be busy.", "relationship"),
        ("invitation", "I heard about the get-together afterwards. Nobody had mentioned it to me.", "social"),
    ),
    "failure": (
        ("missed_target", "The result fell short of what I had promised. I keep going back over the step I got wrong.", "work"),
        ("second_try", "This was my second try and it still did not work out. I am not sure a third would go better.", "daily_life"),
    ),
    "uncertainty": (
        ("pending_answer", "There is still no answer, and I cannot tell which way it will go.", "daily_life"),
        ("mixed_signals", "I have heard two versions of the plan. I do not know which one to prepare for.", "work"),
    ),
    "loss_of_control": (
        ("change", "The schedule changed again without anyone asking me. I can only react to it.", "daily_life"),
        ("decided_elsewhere", "It was all settled before I got there. Nothing I said would have altered it.", "social"),
    ),
    "fairness": (
        ("decision", "Two people did the same work and only one was thanked. That does not sit right with me.", "social"),
        ("uneven_rules", "The rule was applied to me and not to the others. I would like to hear the reason.", "work"),
    ),
    "belonging": (
        ("inside_joke", "They all laughed at something from last year. I smiled along without knowing the story.", "social"),
        ("new_group", "Everyone here has known each other for ages. I am still looking for my place among them.", "relationship"),
    ),
    "competence": (
        ("feedback", "A colleague said my notes helped. I wondered whether they had noticed how long they took me.", "work"),
        ("comparison", "The others picked it up quickly. I needed the instructions three times.", "work"),
    ),
    "safety": (
        ("precaution", "I checked the route twice before leaving and told someone when I would be back.", "daily_life"),
        ("risk_check", "Before I agree, I want to know what could go wrong and who would help.", "daily_life"),
    ),
    "none": (
        ("errand", "I picked up the parcel on the way home and put it on the table.", "daily_life"),
        ("handover", "The handover took ten minutes. The files are in the shared folder.", "work"),
    ),
}

_STRUCTURAL_PARTS = (
    ("ANALYSIS", "Current constraint:", "Next test:"),
    ("OBSERVER", "What was heard:", "What remains unclear:"),
)

# Natural-language cues only: authoring labels must never appear in visible text.
_STRUCTURAL_THEME_CUES = {
    "rejection": ("no reply to the last two messages, and a sense of not being wanted there.", "ask whether the silence was meant that way."),
    "failure": ("the attempt did not work, and the mistake keeps coming back to mind.", "look at which step went wrong."),
    "uncertainty": ("several outcomes are still open and nobody has confirmed one.", "find out when an answer is due."),
    "loss_of_control": ("the plan was changed by others and there was no say in it.", "list what can still be decided."),
    "fairness": ("the same rule was applied differently to two people.", "ask how the choice was made."),
    "belonging": ("the others already knew each other and talked among themselves.", "see whether joining in changes that."),
    "competence": ("the task took longer than it took everyone else.", "check which part needs more practice."),
    "safety": ("the possible risks were not explained beforehand.", "ask what happens if something goes wrong."),
    "none": ("the meeting started at ten and the file was sent afterwards.", "file the notes."),
}
_STRUCTURAL_STATE_CUES = {
    "calm": "There is no rush about it.",
    "anxious": "It is hard to stop thinking about it.",
    "frustrated": "This has become tiresome.",
    "sad": "The day felt heavy afterwards.",
    "hopeful": "It could still turn out well.",
    "mixed": "One moment it seems fine, the next it does not.",
}
_STRUCTURAL_EMPHASIS = "This point came up more than once."


def derive_stage_seed(master_seed: int, stage_id: str, stable_entity_id: str) -> int:
    raw = f"{master_seed}:{stage_id}:{stable_entity_id}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big")


def curated_text_family(
    master_seed: int,
    person_index: int,
    text_index: int,
    profile: dict[str, Any],
    *,
    expressed_theme: str | None = None,
    state: str | None = None,
) -> dict[str, Any]:
    """Select a fixture passage for the expressed theme; sampled state is not rendered."""
    entity = f"person-{person_index}:text-{text_index}"
    rng = random.Random(derive_stage_seed(master_seed, "curated_text_generation", entity))
    modifiers = _profile_language_modifiers(profile["dimensions"], rng)
    if modifiers["profile_disclosure"]["suppressed_theme_content"]:
        scenario_id = "curated_neutral"
        text = "A few things happened recently, and I am still deciding what to make of them."
        domain = "daily_life"
    else:
        theme = expressed_theme if expressed_theme is not None else profile["dimensions"]["concern_theme"]
        scenario_id, text, domain = rng.choice(_CURATED_SEEDS[theme])
    modifiers["state_applied"] = False
    for phrase in _modifier_phrases(modifiers):
        text += " " + phrase
    return {
        "text": text,
        "scenario_id": f"curated_{scenario_id}" if not scenario_id.startswith("curated_") else scenario_id,
        "domain": domain,
        "template_family_id": "curated_seed_v2",
        "generator_id": CURATED_VERSION,
        "profile_realization": modifiers,
    }


def structural_text_family(
    master_seed: int,
    person_index: int,
    text_index: int,
    profile: dict[str, Any],
    *,
    expressed_theme: str | None = None,
    state: str | None = None,
) -> dict[str, Any]:
    """Second structurally distinct bullet/label generator family."""
    entity = f"person-{person_index}:text-{text_index}"
    rng = random.Random(derive_stage_seed(master_seed, "structural_text_generation", entity))
    modifiers = _profile_language_modifiers(profile["dimensions"], rng)
    label, observed, next_step = _STRUCTURAL_PARTS[rng.randrange(len(_STRUCTURAL_PARTS))]
    state_value = state or profile["dimensions"]["state_tendency"]
    theme_value = (
        expressed_theme if expressed_theme is not None else profile["dimensions"]["concern_theme"]
    )
    suppressed = modifiers["profile_disclosure"]["suppressed_theme_content"]
    salience = profile["dimensions"]["concern_salience"]
    emphasis_p = SALIENCE_FRAMING_PROBABILITIES[salience]
    emphasized = (not suppressed) and theme_value != "none" and rng.random() < emphasis_p
    state_cue = None if suppressed else _STRUCTURAL_STATE_CUES.get(state_value)
    modifiers["concern_salience"] = {
        "value": salience,
        "context_framing_realized": emphasized,
        "context_framing_probability": emphasis_p,
    }
    modifiers["state_applied"] = state_cue is not None
    if suppressed:
        text = f"{label}: {observed} nothing specific. {next_step} review the available facts before drawing a conclusion."
    else:
        observation, follow_up = _STRUCTURAL_THEME_CUES[theme_value]
        parts = [f"{label}: {observed} {observation}"]
        if emphasized:
            parts.append(_STRUCTURAL_EMPHASIS)
        if state_cue:
            parts.append(state_cue)
        parts.append(f"{next_step} {follow_up}")
        text = " ".join(parts)
    for phrase in _modifier_phrases(modifiers):
        text += " " + phrase
    return {
        "text": text,
        "scenario_id": "structural_review",
        "domain": "daily_life",
        "template_family_id": "structured_note_v2",
        "generator_id": STRUCTURAL_VERSION,
        "profile_realization": modifiers,
    }


def declared_profile_effects() -> dict[str, dict[str, Any]]:
    """Document implemented authoring-control effects without human-trait claims."""
    return {
        "concern_theme": {
            "construct": "Synthetic topic-authoring selector from profile_ontology.yaml; not a validated human trait.",
            "effect": "Selects a theme pool whose probability of appearing in text depends on concern_salience.",
            "realization": (
                "theme realized with salience probability low "
                f"{SALIENCE_REALIZATION_PROBABILITIES['low']}, medium "
                f"{SALIENCE_REALIZATION_PROBABILITIES['medium']}, high "
                f"{SALIENCE_REALIZATION_PROBABILITIES['high']}"
            ),
            "observable_manifestations": [
                "theme-specific sentence pool in smoke text",
                "theme-specific passage in curated text and theme-specific cue in structural text",
            ],
            "non_realization": "Text uses a different eligible theme or neutral content; private intent records realized=false.",
            "eligible_text_labels": ["concern_themes"],
            "confounds": ["scenario topic", "sampled state", "generator family", "disclosure suppression"],
            "absent_allowed": True,
        },
        "concern_multiplicity": {
            "construct": "Authoring control for whether a competing concern can appear; not a clinical construct.",
            "effect": "When competing, a secondary concern may replace the primary concern in the expressed theme when the primary is not realized.",
            "realization": (
                f"competing secondary-expression probability "
                f"{COMPETING_CONCERN_REALIZATION_PROBABILITY} when the primary theme is not realized; 0.0 when single"
            ),
            "observable_manifestations": [
                "expressed theme equals secondary_concern_theme",
                "private intent secondary_realized record",
            ],
            "non_realization": "Expressed theme is the primary theme, another theme, or neutral; intent records secondary_realized=false.",
            "eligible_text_labels": [],
            "confounds": ["primary concern salience", "concern_theme", "disclosure suppression"],
            "absent_allowed": True,
        },
        "secondary_concern_theme": {
            "construct": "Authoring selector for the competing concern theme; ignored when multiplicity is single.",
            "effect": "Candidate theme for the competing-concern draw in intention planning.",
            "realization": (
                f"{COMPETING_CONCERN_REALIZATION_PROBABILITY} probability of expression when competing and the primary is not realized"
            ),
            "observable_manifestations": [
                "theme-specific sentence pool when selected as expressed theme",
                "private intent record of the secondary theme value",
            ],
            "non_realization": "Secondary theme never appears in the expressed theme; intent records realized=false.",
            "eligible_text_labels": ["concern_themes"],
            "confounds": ["primary concern salience", "concern_theme", "disclosure suppression"],
            "absent_allowed": True,
        },
        "concern_salience": {
            "construct": "Authoring control for topic prominence, not an observed intensity measure.",
            "effect": (
                "Sets theme realization probability; smoke additionally varies scenario-context framing; "
                "structural may add one emphasis sentence with the same probability."
            ),
            "realization": (
                "theme realization low "
                f"{SALIENCE_REALIZATION_PROBABILITIES['low']}, medium "
                f"{SALIENCE_REALIZATION_PROBABILITIES['medium']}, high "
                f"{SALIENCE_REALIZATION_PROBABILITIES['high']}; smoke context framing low "
                f"{SALIENCE_FRAMING_PROBABILITIES['low']}, medium "
                f"{SALIENCE_FRAMING_PROBABILITIES['medium']}, high "
                f"{SALIENCE_FRAMING_PROBABILITIES['high']}"
            ),
            "observable_manifestations": [
                "theme sentence present or absent",
                "scenario framing prefix in smoke",
                "emphasis sentence in structural",
            ],
            "non_realization": "Non-realized themes may produce neutral or alternate-theme text; framing may be absent.",
            "eligible_text_labels": [],
            "confounds": ["intention sampling stream", "profile_disclosure suppression", "generator family"],
            "absent_allowed": True,
        },
        "state_tendency": {
            "construct": "Short-term state prior, not a stable trait.",
            "effect": (
                "First text uses the profile state; later texts sample a state; smoke adds a state-dependent suffix "
                "and structural adds a state cue; curated does not render state."
            ),
            "realization": "text_index dependent; deterministic suffix when the sampled state is in the suffix set",
            "observable_manifestations": ["state-specific suffix in smoke", "state cue in structural"],
            "non_realization": "Neutral state yields no smoke suffix; private intent records the sampled state.",
            "eligible_text_labels": ["expressed_affect"],
            "confounds": ["text position", "scenario", "sampling stream"],
            "absent_allowed": True,
        },
        "response_tendency": {
            "construct": "Authoring prior for observable response style; not a diagnosis.",
            "effect": "Smoke appends one response-specific sentence with fixed probability.",
            "realization": "0.35 probability in smoke backend",
            "observable_manifestations": ["response-style suffix from a response-specific phrase"],
            "non_realization": "No response-style suffix is added; private intent records realized=false.",
            "eligible_text_labels": ["interpersonal_stances"],
            "confounds": ["state", "scenario", "language stream"],
            "absent_allowed": True,
        },
        "self_appraisal": {
            "construct": "Authoring control for appraisal wording; unspecified carries no active effect.",
            "effect": "With value-specific probability, appends one of several appraisal phrases.",
            "realization": (
                "self_doubt "
                f"{SELF_APPRAISAL_REALIZATION_PROBABILITIES['self_doubt']}, self_trust "
                f"{SELF_APPRAISAL_REALIZATION_PROBABILITIES['self_trust']}, context_dependent "
                f"{SELF_APPRAISAL_REALIZATION_PROBABILITIES['context_dependent']}, unspecified "
                f"{SELF_APPRAISAL_REALIZATION_PROBABILITIES['unspecified']}"
            ),
            "observable_manifestations": [
                "one of multiple appraisal phrasings in the text",
                "private intent phrase and realization record",
            ],
            "non_realization": "No appraisal phrase is added; intent records realized=false.",
            "eligible_text_labels": [],
            "confounds": ["disclosure suppression", "language stream"],
            "absent_allowed": True,
        },
        "ambivalence": {
            "construct": "Authoring flag for mixed or conflicting expression, not a clinical construct.",
            "effect": "When true, appends one of several mixed/alternative phrasings with documented probability.",
            "realization": (
                f"{AMBIVALENCE_REALIZATION_PROBABILITY} when true, 0.0 when false"
            ),
            "observable_manifestations": [
                "mixed or alternative wording phrase",
                "private intent realization record",
            ],
            "non_realization": "No ambivalence phrase is added; intent records realized=false.",
            "eligible_text_labels": [],
            "confounds": ["disclosure suppression", "language stream", "state wording"],
            "absent_allowed": True,
        },
        "profile_disclosure": {
            "construct": "Authoring control for explicitness only; not content truth.",
            "effect": (
                "none suppresses theme content with documented probability; subtle, low and partial add "
                "hedging phrases with value-specific probabilities."
            ),
            "realization": (
                "theme suppression none "
                f"{DISCLOSURE_SUPPRESSION_PROBABILITIES['none']}; hedging subtle "
                f"{DISCLOSURE_HEDGE_PROBABILITIES['subtle']}, low "
                f"{DISCLOSURE_HEDGE_PROBABILITIES['low']}, partial "
                f"{DISCLOSURE_HEDGE_PROBABILITIES['partial']}, none "
                f"{DISCLOSURE_HEDGE_PROBABILITIES['none']}"
            ),
            "observable_manifestations": [
                "neutralized theme content when suppressed",
                "hedging phrase from a shared pool when realized",
            ],
            "non_realization": "Theme content remains and no hedge phrase is added; intent records flags.",
            "eligible_text_labels": [],
            "confounds": ["concern_theme", "concern_salience", "language stream"],
            "absent_allowed": True,
        },
    }
