"""Protected, local HMAC pseudonymization for explicit identity aliases.

This module never stores source identity tokens or the HMAC key. Callers must
provide a stable source namespace and an explicit cross-case link scope.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


_PERSON_ID = re.compile(r"^person_[a-f0-9]{32}$")


def load_identity_key(path: str | Path) -> bytes:
    """Load an operator-provisioned key file; never generate or print a key."""
    key_path = Path(path)
    if key_path.is_symlink() or not key_path.is_file():
        raise PermissionError("Identity key must be an existing, regular, non-symlink file")
    if os.name == "posix" and key_path.stat().st_mode & 0o077:
        raise PermissionError("Identity key file must not be group/world accessible")
    key = key_path.read_bytes()
    if len(key) < 32:
        raise ValueError("Identity key must contain at least 32 random bytes")
    return key


class IdentityVault:
    """Separate alias vault mapping source tokens to opaque, scope-bound person IDs."""

    def __init__(self, path: str | Path, key: bytes):
        if not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("Identity HMAC key must contain at least 32 bytes")
        self.path = Path(path)
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise PermissionError("Identity vault path and parent must not be symlinks")
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name == "posix" and self.path.parent.stat().st_mode & 0o077:
            raise PermissionError("Identity vault directory must be owner-only (mode 0700)")
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        if os.name == "posix":
            os.chmod(self.path, 0o600)
        self.connection.executescript(
            """
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS vault_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS identity_people (
                person_id TEXT PRIMARY KEY,
                link_scope_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS identity_aliases (
                link_scope_id TEXT NOT NULL,
                source_namespace TEXT NOT NULL,
                alias_hmac TEXT NOT NULL,
                person_id TEXT NOT NULL REFERENCES identity_people(person_id) ON DELETE RESTRICT,
                created_at TEXT NOT NULL,
                PRIMARY KEY(link_scope_id, source_namespace, alias_hmac)
            );
            CREATE TABLE IF NOT EXISTS identity_link_events (
                event_id TEXT PRIMARY KEY,
                link_scope_id TEXT NOT NULL,
                source_namespace TEXT NOT NULL,
                alias_hmac TEXT NOT NULL,
                person_id TEXT NOT NULL REFERENCES identity_people(person_id) ON DELETE RESTRICT,
                rationale_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS identity_alias_person_idx ON identity_aliases(person_id);
            """
        )
        fingerprint = hashlib.sha256(key).hexdigest()
        existing = self.connection.execute(
            "SELECT value FROM vault_metadata WHERE key='hmac_key_fingerprint'"
        ).fetchone()
        if existing is not None and not hmac.compare_digest(existing["value"], fingerprint):
            self.connection.close()
            raise PermissionError("Identity key does not match this vault; refusing to remap pseudonyms")
        if existing is None:
            with self.connection:
                self.connection.execute(
                    "INSERT INTO vault_metadata(key, value) VALUES ('hmac_key_fingerprint', ?)",
                    (fingerprint,),
                )
        self._key = key

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _hmac(self, purpose: str, link_scope_id: str, source_namespace: str, token: str) -> str:
        material = "\0".join((purpose, link_scope_id, source_namespace, token)).encode("utf-8")
        return hmac.new(self._key, material, hashlib.sha256).hexdigest()

    def resolve_person_id(self, link_scope_id: str, source_namespace: str, identity_token: str) -> str:
        """Resolve a stable alias within one explicit linkage scope.

        Source tokens are HMACed in memory and are never written to SQLite,
        emitted to logs, or included in returned records.
        """
        if not all(isinstance(value, str) and value for value in (link_scope_id, source_namespace, identity_token)):
            raise ValueError("link_scope_id, source_namespace and identity token are required")
        alias_hmac = self._hmac("alias:v1", link_scope_id, source_namespace, identity_token)
        person_digest = self._hmac("person:v1", link_scope_id, source_namespace, identity_token)[:32]
        person_id = f"person_{person_digest}"
        existing = self.connection.execute(
            "SELECT person_id FROM identity_aliases WHERE link_scope_id=? AND source_namespace=? AND alias_hmac=?",
            (link_scope_id, source_namespace, alias_hmac),
        ).fetchone()
        if existing is not None:
            return existing["person_id"]
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO identity_people(person_id, link_scope_id, created_at) VALUES (?, ?, ?)",
                (person_id, link_scope_id, self._now()),
            )
            self.connection.execute(
                "INSERT INTO identity_aliases(link_scope_id, source_namespace, alias_hmac, person_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (link_scope_id, source_namespace, alias_hmac, person_id, self._now()),
            )
        return person_id

    def link_alias_to_person(
        self,
        link_scope_id: str,
        source_namespace: str,
        identity_token: str,
        person_id: str,
        *,
        rationale: str,
    ) -> None:
        """Explicitly bind a new source alias to an existing person; never merges silently."""
        if not all(isinstance(value, str) and value for value in (link_scope_id, source_namespace, identity_token, rationale)):
            raise ValueError("link scope, source namespace, identity token and rationale are required")
        if not _PERSON_ID.fullmatch(person_id):
            raise ValueError("person_id must be an opaque PsychBench person ID")
        person = self.connection.execute(
            "SELECT link_scope_id FROM identity_people WHERE person_id=?", (person_id,)
        ).fetchone()
        if person is None or person["link_scope_id"] != link_scope_id:
            raise ValueError("Target person must already exist in the same link scope")
        alias_hmac = self._hmac("alias:v1", link_scope_id, source_namespace, identity_token)
        existing = self.connection.execute(
            "SELECT person_id FROM identity_aliases WHERE link_scope_id=? AND source_namespace=? AND alias_hmac=?",
            (link_scope_id, source_namespace, alias_hmac),
        ).fetchone()
        if existing is not None:
            if existing["person_id"] != person_id:
                raise ValueError("Alias is already bound to another person; explicit merge workflow is required")
            return
        with self.connection:
            self.connection.execute(
                "INSERT INTO identity_aliases(link_scope_id, source_namespace, alias_hmac, person_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (link_scope_id, source_namespace, alias_hmac, person_id, self._now()),
            )
            self.connection.execute(
                "INSERT INTO identity_link_events(event_id, link_scope_id, source_namespace, alias_hmac, person_id, rationale_sha256, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (f"identity-link-{uuid.uuid4().hex}", link_scope_id, source_namespace, alias_hmac, person_id, hashlib.sha256(rationale.encode("utf-8")).hexdigest(), self._now()),
            )

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "IdentityVault":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
