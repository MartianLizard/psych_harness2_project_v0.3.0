import os

import pytest

from psychbench.identity_vault import IdentityVault, load_identity_key


def test_person_pseudonyms_are_stable_within_scope_and_separate_across_scope(tmp_path):
    key = b"k" * 32
    vault_path = tmp_path / "identity" / "vault.sqlite"
    with IdentityVault(vault_path, key) as vault:
        first = vault.resolve_person_id("study-a", "source-system", "synthetic-subject-17")
        repeated = vault.resolve_person_id("study-a", "source-system", "synthetic-subject-17")
        separate_scope = vault.resolve_person_id("study-b", "source-system", "synthetic-subject-17")
        separate_source = vault.resolve_person_id("study-a", "other-source", "synthetic-subject-17")
        assert first.startswith("person_")
        assert first == repeated
        assert first != separate_scope
        assert first != separate_source

    raw_database = vault_path.read_bytes()
    assert b"synthetic-subject-17" not in raw_database
    assert key not in raw_database
    if os.name == "posix":
        assert vault_path.stat().st_mode & 0o777 == 0o600
        assert vault_path.parent.stat().st_mode & 0o777 == 0o700


def test_cross_source_alias_link_requires_explicit_target_and_reason(tmp_path):
    with IdentityVault(tmp_path / "vault.sqlite", b"s" * 32) as vault:
        person_id = vault.resolve_person_id("study-a", "source-a", "subject-1")
        vault.link_alias_to_person("study-a", "source-b", "different-source-token", person_id, rationale="Reviewed source crosswalk")
        assert vault.resolve_person_id("study-a", "source-b", "different-source-token") == person_id
        assert vault.connection.execute("SELECT COUNT(*) FROM identity_link_events").fetchone()[0] == 1


def test_vault_refuses_wrong_key_and_insecure_key_file(tmp_path):
    vault_path = tmp_path / "vault.sqlite"
    with IdentityVault(vault_path, b"a" * 32):
        pass
    with pytest.raises(PermissionError, match="does not match"):
        IdentityVault(vault_path, b"b" * 32)

    key_path = tmp_path / "identity.key"
    key_path.write_bytes(b"c" * 32)
    if os.name == "posix":
        key_path.chmod(0o644)
        with pytest.raises(PermissionError, match="group/world accessible"):
            load_identity_key(key_path)
        key_path.chmod(0o600)
    assert load_identity_key(key_path) == b"c" * 32
