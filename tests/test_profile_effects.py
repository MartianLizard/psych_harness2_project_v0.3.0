import json
import random
import sqlite3

from psychbench.generation_backends import declared_profile_effects
from psychbench.generator import (
    AMBIVALENCE_PHRASES,
    AMBIVALENCE_REALIZATION_PROBABILITY,
    DISCLOSURE_HEDGE_PHRASES,
    DISCLOSURE_HEDGE_PROBABILITIES,
    DISCLOSURE_SUPPRESSION_PROBABILITIES,
    SALIENCE_REALIZATION_PROBABILITIES,
    SELF_APPRAISAL_PHRASES,
    SELF_APPRAISAL_REALIZATION_PROBABILITIES,
    _profile_language_modifiers,
    _sample_person_texts,
    generate,
)


def _dimensions(**overrides):
    dimensions = {
        "concern_theme": "rejection",
        "concern_salience": "medium",
        "state_tendency": "calm",
        "response_tendency": "approach",
        "self_appraisal": "self_doubt",
        "ambivalence": True,
        "profile_disclosure": "subtle",
    }
    dimensions.update(overrides)
    return dimensions


def _profile(dimensions):
    return {
        "person_id": "person-test",
        "profile_version": "profile-ontology-smoke-0.3",
        "dimensions": dimensions,
    }


def test_declared_profile_effects_document_required_fields_for_every_dimension():
    effects = declared_profile_effects()
    assert set(effects) == {
        "concern_theme",
        "concern_multiplicity",
        "secondary_concern_theme",
        "concern_salience",
        "state_tendency",
        "response_tendency",
        "self_appraisal",
        "ambivalence",
        "profile_disclosure",
    }
    required = {
        "construct",
        "effect",
        "realization",
        "observable_manifestations",
        "non_realization",
        "eligible_text_labels",
        "confounds",
        "absent_allowed",
    }
    for name, spec in effects.items():
        assert required <= set(spec), name
        assert spec["absent_allowed"] is True
        assert spec["observable_manifestations"]
        assert isinstance(spec["eligible_text_labels"], list)
        assert spec["confounds"]


def test_concern_salience_changes_theme_realization_frequency():
    counts = {}
    for salience in ("low", "high"):
        realized = 0
        total = 0
        profile = _profile(_dimensions(concern_salience=salience))
        for seed in range(300):
            _, intents, _ = _sample_person_texts(
                seed, 0, "person-test", profile, texts_per_person=2
            )
            for intent in intents:
                total += 1
                record = intent["profile_realization"]["concern_theme"]
                assert record["realization_probability"] == SALIENCE_REALIZATION_PROBABILITIES[salience]
                assert record["intention_realized"] == (
                    intent["intended_dimensions"]["profile_theme_realized_by_generator"]
                )
                realized += int(record["intention_realized"])
        counts[salience] = realized / total

    assert counts["low"] < 0.25
    assert counts["high"] > 0.65
    assert counts["high"] - counts["low"] > 0.35


def test_language_modifiers_realize_at_documented_probabilities_and_use_pools():
    trials = 2000
    for name, value, expected_probability, phrase_pool in (
        ("self_appraisal", "self_doubt", SELF_APPRAISAL_REALIZATION_PROBABILITIES["self_doubt"], SELF_APPRAISAL_PHRASES["self_doubt"]),
        ("self_appraisal", "self_trust", SELF_APPRAISAL_REALIZATION_PROBABILITIES["self_trust"], SELF_APPRAISAL_PHRASES["self_trust"]),
        ("self_appraisal", "unspecified", SELF_APPRAISAL_REALIZATION_PROBABILITIES["unspecified"], ()),
        ("ambivalence", True, AMBIVALENCE_REALIZATION_PROBABILITY, AMBIVALENCE_PHRASES),
        ("ambivalence", False, 0.0, ()),
    ):
        dimensions = _dimensions(**{name: value})
        realized = 0
        for seed in range(trials):
            modifiers = _profile_language_modifiers(dimensions, random.Random(seed))
            record = modifiers[name]
            assert record["probability"] == expected_probability
            if record["realized"]:
                realized += 1
                assert record["phrase"] in phrase_pool
            else:
                assert record["phrase"] is None
        rate = realized / trials
        assert abs(rate - expected_probability) < 0.06, (name, value, rate)

    for value, expected_suppression, expected_hedge in (
        ("none", DISCLOSURE_SUPPRESSION_PROBABILITIES["none"], DISCLOSURE_HEDGE_PROBABILITIES["none"]),
        ("subtle", DISCLOSURE_SUPPRESSION_PROBABILITIES["subtle"], DISCLOSURE_HEDGE_PROBABILITIES["subtle"]),
        ("low", DISCLOSURE_SUPPRESSION_PROBABILITIES["low"], DISCLOSURE_HEDGE_PROBABILITIES["low"]),
        ("partial", DISCLOSURE_SUPPRESSION_PROBABILITIES["partial"], DISCLOSURE_HEDGE_PROBABILITIES["partial"]),
    ):
        dimensions = _dimensions(profile_disclosure=value, self_appraisal="unspecified", ambivalence=False)
        suppressed = 0
        hedged = 0
        for seed in range(trials):
            record = _profile_language_modifiers(dimensions, random.Random(seed))["profile_disclosure"]
            assert record["suppression_probability"] == expected_suppression
            assert record["hedge_probability"] == expected_hedge
            suppressed += int(record["suppressed_theme_content"])
            hedged += int(record["hedged"])
            if record["hedged"]:
                assert record["hedge_phrase"] in DISCLOSURE_HEDGE_PHRASES
            if record["suppressed_theme_content"]:
                assert not record["hedged"]
        assert abs(suppressed / trials - expected_suppression) < 0.06
        assert abs(hedged / trials - expected_hedge) < 0.06


def test_generated_intents_record_profile_realization_without_candidate_leakage(tmp_path):
    required_fields = {
        "concern_theme",
        "concern_multiplicity",
        "secondary_concern_theme",
        "concern_salience",
        "state_tendency",
        "response_tendency",
        "self_appraisal",
        "ambivalence",
        "profile_disclosure",
    }
    private_markers = (
        "profile_realization",
        "self_appraisal",
        "ambivalence",
        "profile_disclosure",
        "concern_salience",
        "generator_version",
    )
    for backend in ("smoke", "curated", "structural"):
        run = generate(
            53,
            2,
            tmp_path / f"run-{backend}",
            texts_per_person=2,
            include_all_conditions=False,
            backend=backend,
        )
        with sqlite3.connect(run / "oracle" / "oracle.sqlite") as db:
            intents = [json.loads(row[0]) for row in db.execute("SELECT intent_json FROM generation_intents")]
        assert len(intents) == 4
        for intent in intents:
            realization = intent["profile_realization"]
            assert required_fields <= set(realization)
            for record in realization.values():
                if record is not None:
                    assert isinstance(record, dict)
            for key in ("self_appraisal", "ambivalence"):
                phrase = realization[key].get("phrase")
                if phrase is not None:
                    assert phrase
            hedge_phrase = realization["profile_disclosure"].get("hedge_phrase")
            if hedge_phrase is not None:
                assert hedge_phrase

        for task_path in (run / "candidate" / "tasks").glob("*.json"):
            raw = task_path.read_text()
            task = json.loads(raw)
            assert set(task) == {
                "schema_version",
                "task_id",
                "task_type",
                "texts",
                "visible_metadata",
                "language",
                "instruction",
            }
            for marker in private_markers:
                assert marker not in raw
