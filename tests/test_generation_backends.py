from psychbench.generation_backends import (
    CURATED_VERSION,
    STRUCTURAL_VERSION,
    curated_text_family,
    declared_profile_effects,
    derive_stage_seed,
    structural_text_family,
)


def _profile():
    return {"dimensions": {
        "concern_theme": "uncertainty",
        "concern_salience": "medium",
        "state_tendency": "mixed",
        "response_tendency": "observe",
        "self_appraisal": "context_dependent",
        "ambivalence": True,
        "profile_disclosure": "subtle",
    }}


def test_stage_seeds_are_separated_by_stage_and_entity():
    seed_a = derive_stage_seed(41, "scenario_sampling", "person-1:text-0")
    seed_b = derive_stage_seed(41, "language_generation", "person-1:text-0")
    seed_c = derive_stage_seed(41, "scenario_sampling", "person-2:text-0")
    assert len({seed_a, seed_b, seed_c}) == 3


def test_curated_and_structural_families_are_deterministic_and_distinct():
    profile = _profile()
    curated_a = curated_text_family(41, 1, 0, profile)
    curated_b = curated_text_family(41, 1, 0, profile)
    structural = structural_text_family(41, 1, 0, profile)
    assert curated_a == curated_b
    assert curated_a["generator_id"] == CURATED_VERSION
    assert structural["generator_id"] == STRUCTURAL_VERSION
    assert curated_a["text"] != structural["text"]
    assert curated_a["template_family_id"]
    assert structural["template_family_id"]


def test_every_profile_dimension_has_declared_effect():
    effects = declared_profile_effects()
    expected = {"concern_theme", "concern_multiplicity", "secondary_concern_theme", "concern_salience", "state_tendency", "response_tendency", "self_appraisal", "ambivalence", "profile_disclosure"}
    assert set(effects) == expected
    assert all(effect["absent_allowed"] is True for effect in effects.values())
