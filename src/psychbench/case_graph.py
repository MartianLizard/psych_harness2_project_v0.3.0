"""Trusted relational operations for cases, interactions and participant roles.

This module stores only opaque person IDs. It never reads the identity vault,
raw identifiers, profiles, generation intent, or oracle stores.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any

from .annotation_database import AnnotationDatabase, _canonical, utc_now


PERSON_ID_PATTERN = re.compile(r"^person_[a-f0-9]{32}$")
INFORMATION_STATUSES = {
    "explicitly_recorded",
    "directly_observed",
    "reported_by_participant",
    "reported_by_third_party",
    "inferred",
    "unknown",
}
OBSERVATION_TYPES = {
    "directly_observed",
    "reported_by_participant",
    "reported_by_third_party",
    "inferred",
    "unknown",
}
def _check_digest(value: str | None, label: str) -> None:
    if value is not None and not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


class CaseGraph:
    """Domain API backed by the existing annotation SQLite database."""

    def __init__(self, database: AnnotationDatabase):
        self.db = database
        self.connection = database.connection

    def register_person(self, person_id: str, link_scope_id: str, *, pseudonym_version: str = "hmac-sha256-v1") -> str:
        if not PERSON_ID_PATTERN.fullmatch(person_id):
            raise ValueError("Person IDs must be opaque HMAC pseudonyms")
        if not link_scope_id:
            raise ValueError("link_scope_id is required")
        existing = self.connection.execute("SELECT link_scope_id FROM people WHERE person_id=?", (person_id,)).fetchone()
        if existing is not None:
            if existing["link_scope_id"] != link_scope_id:
                raise ValueError("Person ID is already registered in another link scope")
            return person_id
        with self.connection:
            self.connection.execute(
                "INSERT INTO people(person_id, link_scope_id, pseudonym_method, pseudonym_version, created_at) VALUES (?, ?, ?, ?, ?)",
                (person_id, link_scope_id, "hmac-sha256", pseudonym_version, utc_now()),
            )
        return person_id

    def add_provenance(
        self,
        *,
        source_type: str,
        observation_type: str,
        source_namespace: str | None = None,
        source_record_sha256: str | None = None,
        reporter_person_id: str | None = None,
        observer_person_id: str | None = None,
        confidence: float | None = None,
        recorded_at: str | None = None,
        uncertainty: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> str:
        if not source_type:
            raise ValueError("source_type is required")
        if observation_type not in INFORMATION_STATUSES:
            raise ValueError(f"Unsupported observation_type: {observation_type}")
        _check_digest(source_record_sha256, "source_record_sha256")
        if confidence is not None and (isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0,1]")
        for person_id in (reporter_person_id, observer_person_id):
            if person_id is not None:
                self._require_person(person_id)
        provenance_id = f"provenance-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO provenance_records(provenance_id, source_type, source_namespace, source_record_sha256, observation_type, reporter_person_id, observer_person_id, confidence, uncertainty_json, recorded_at, created_at, details_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (provenance_id, source_type, source_namespace, source_record_sha256, observation_type, reporter_person_id, observer_person_id, confidence, _canonical(uncertainty or {}), recorded_at, utc_now(), _canonical(details or {})),
            )
        return provenance_id

    def create_case(
        self,
        case_type: str,
        provenance_id: str,
        *,
        case_id: str | None = None,
        source_namespace: str | None = None,
        source_record_sha256: str | None = None,
        occurred_at: str | None = None,
        time_status: str = "unknown",
    ) -> str:
        if not case_type:
            raise ValueError("case_type is required")
        self._require_provenance(provenance_id)
        _check_digest(source_record_sha256, "source_record_sha256")
        self._validate_information_status(time_status)
        if occurred_at is None and time_status != "unknown":
            raise ValueError("A missing case timestamp must use time_status='unknown'")
        case_id = case_id or f"case-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO cases(case_id, case_type, source_namespace, source_record_sha256, occurred_at, time_status, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (case_id, case_type, source_namespace, source_record_sha256, occurred_at, time_status, provenance_id, utc_now()),
            )
        return case_id

    def link_task_to_case(self, case_id: str, task_id: str, provenance_id: str, *, link_type: str = "analysis_task") -> None:
        if not link_type:
            raise ValueError("link_type is required")
        self._require_provenance(provenance_id)
        with self.connection:
            self.connection.execute(
                "INSERT INTO case_task_links(case_id, task_id, link_type, provenance_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (case_id, task_id, link_type, provenance_id, utc_now()),
            )

    def create_interaction(
        self,
        case_id: str,
        provenance_id: str,
        *,
        interaction_id: str | None = None,
        source_namespace: str | None = None,
        source_interaction_sha256: str | None = None,
        occurred_at: str | None = None,
        time_status: str = "unknown",
    ) -> str:
        self._require_provenance(provenance_id)
        _check_digest(source_interaction_sha256, "source_interaction_sha256")
        self._validate_information_status(time_status)
        if occurred_at is None and time_status != "unknown":
            raise ValueError("A missing interaction timestamp must use time_status='unknown'")
        if source_namespace and source_interaction_sha256:
            existing = self.connection.execute(
                "SELECT interaction_id, case_id FROM interactions WHERE source_namespace=? AND source_interaction_sha256=?",
                (source_namespace, source_interaction_sha256),
            ).fetchone()
            if existing is not None:
                if existing["case_id"] != case_id:
                    raise ValueError("Source interaction is already linked to another case")
                return existing["interaction_id"]
        interaction_id = interaction_id or f"interaction-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO interactions(interaction_id, case_id, source_namespace, source_interaction_sha256, occurred_at, time_status, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (interaction_id, case_id, source_namespace, source_interaction_sha256, occurred_at, time_status, provenance_id, utc_now()),
            )
        return interaction_id

    def add_participant(
        self,
        interaction_id: str,
        entity_kind: str,
        provenance_id: str,
        *,
        person_id: str | None = None,
        participant_id: str | None = None,
    ) -> str:
        if not entity_kind:
            raise ValueError("entity_kind is required")
        if entity_kind == "person":
            if person_id is None:
                raise ValueError("Known person participants require person_id")
            self._require_person(person_id)
            existing = self.connection.execute(
                "SELECT participant_id FROM interaction_participants WHERE interaction_id=? AND person_id=?",
                (interaction_id, person_id),
            ).fetchone()
            if existing is not None:
                return existing["participant_id"]
        elif person_id is not None:
            raise ValueError("Unknown/group/organization/system participants must not have person_id")
        self._require_provenance(provenance_id)
        participant_id = participant_id or f"participant-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO interaction_participants(participant_id, interaction_id, person_id, entity_kind, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (participant_id, interaction_id, person_id, entity_kind, provenance_id, utc_now()),
            )
        return participant_id

    def add_participant_role(
        self,
        participant_id: str,
        role_code: str,
        provenance_id: str,
        *,
        information_status: str,
        confidence: float | None = None,
    ) -> str:
        if not role_code:
            raise ValueError("role_code is required")
        self._validate_information_status(information_status)
        if confidence is not None and (isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0,1]")
        self._require_provenance(provenance_id)
        role_assertion_id = f"participant-role-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO participant_roles(role_assertion_id, participant_id, role_code, information_status, confidence, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (role_assertion_id, participant_id, role_code, information_status, confidence, provenance_id, utc_now()),
            )
        return role_assertion_id

    def add_context_fact(
        self,
        interaction_id: str,
        dimension: str,
        value: Any,
        provenance_id: str,
        *,
        information_status: str,
        confidence: float | None = None,
    ) -> str:
        if not dimension:
            raise ValueError("Context dimension is required")
        self._validate_information_status(information_status)
        if (value is None) != (information_status == "unknown"):
            raise ValueError("Unknown context must have null value; known context needs a value")
        if confidence is not None and (isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0,1]")
        self._require_provenance(provenance_id)
        context_id = f"context-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO interaction_context(context_id, interaction_id, dimension, value_json, information_status, confidence, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (context_id, interaction_id, dimension, _canonical(value) if value is not None else None, information_status, confidence, provenance_id, utc_now()),
            )
        return context_id

    def add_interaction_report(
        self,
        interaction_id: str,
        provenance_id: str,
        *,
        observation_type: str,
        reporter_person_id: str | None = None,
        reporter_entity_kind: str = "unknown_person",
        observer_person_id: str | None = None,
        observer_entity_kind: str = "unknown_person",
        source_record_sha256: str | None = None,
    ) -> str:
        if observation_type not in OBSERVATION_TYPES:
            raise ValueError(f"Unsupported interaction observation_type: {observation_type}")
        _check_digest(source_record_sha256, "source_record_sha256")
        for person_id, entity_kind in ((reporter_person_id, reporter_entity_kind), (observer_person_id, observer_entity_kind)):
            if entity_kind == "person":
                if person_id is None:
                    raise ValueError("Known reporter/observer requires a person_id")
                self._require_person(person_id)
            elif person_id is not None:
                raise ValueError("Non-person reporter/observer must not have person_id")
        self._require_provenance(provenance_id)
        report_id = f"interaction-report-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO interaction_reports(report_id, interaction_id, reporter_person_id, reporter_entity_kind, observer_person_id, observer_entity_kind, observation_type, source_record_sha256, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (report_id, interaction_id, reporter_person_id, reporter_entity_kind, observer_person_id, observer_entity_kind, observation_type, source_record_sha256, provenance_id, utc_now()),
            )
        return report_id

    def add_relationship_assertion(
        self,
        person_a_id: str,
        person_b_id: str,
        relationship_type: str,
        status: str,
        provenance_id: str,
        *,
        case_id: str | None = None,
        confidence: float | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
    ) -> str:
        self._require_person(person_a_id)
        self._require_person(person_b_id)
        if person_a_id == person_b_id:
            raise ValueError("A relationship assertion requires two distinct people")
        if not relationship_type:
            raise ValueError("relationship_type is required")
        self._validate_information_status(status)
        if confidence is not None and (isinstance(confidence, bool) or not 0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0,1]")
        self._require_provenance(provenance_id)
        assertion_id = f"relationship-{uuid.uuid4().hex}"
        with self.connection:
            self.connection.execute(
                "INSERT INTO relationship_assertions(relationship_assertion_id, case_id, person_a_id, person_b_id, relationship_type, status, confidence, valid_from, valid_to, provenance_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (assertion_id, case_id, person_a_id, person_b_id, relationship_type, status, confidence, valid_from, valid_to, provenance_id, utc_now()),
            )
        return assertion_id

    def interaction(self, interaction_id: str) -> dict[str, Any]:
        row = self.connection.execute("SELECT * FROM interactions WHERE interaction_id=?", (interaction_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown interaction: {interaction_id}")
        participants = self.connection.execute(
            "SELECT p.participant_id, p.person_id, p.entity_kind, r.role_code, r.information_status AS role_status, r.provenance_id AS role_provenance_id "
            "FROM interaction_participants p LEFT JOIN participant_roles r ON r.participant_id=p.participant_id "
            "WHERE p.interaction_id=? ORDER BY p.participant_id, r.role_code",
            (interaction_id,),
        ).fetchall()
        contexts = self.connection.execute(
            "SELECT dimension, value_json, information_status, confidence, provenance_id FROM interaction_context WHERE interaction_id=? ORDER BY dimension, context_id",
            (interaction_id,),
        ).fetchall()
        reports = self.connection.execute(
            "SELECT report_id, reporter_person_id, reporter_entity_kind, observer_person_id, observer_entity_kind, observation_type, provenance_id FROM interaction_reports WHERE interaction_id=? ORDER BY created_at, report_id",
            (interaction_id,),
        ).fetchall()
        return {
            "interaction": dict(row),
            "participants": [dict(item) for item in participants],
            "context": [
                {**dict(item), "value": json.loads(item["value_json"]) if item["value_json"] is not None else None}
                for item in contexts
            ],
            "reports": [dict(item) for item in reports],
        }

    def interactions_for_person(self, person_id: str, *, role_code: str | None = None) -> list[dict[str, Any]]:
        self._require_person(person_id)
        if role_code is None:
            rows = self.connection.execute(
                "SELECT DISTINCT i.interaction_id FROM interactions i "
                "JOIN interaction_participants p ON p.interaction_id=i.interaction_id "
                "WHERE p.person_id=? ORDER BY i.interaction_id",
                (person_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT DISTINCT i.interaction_id FROM interactions i "
                "JOIN interaction_participants p ON p.interaction_id=i.interaction_id "
                "JOIN participant_roles r ON r.participant_id=p.participant_id "
                "WHERE p.person_id=? AND r.role_code=? ORDER BY i.interaction_id",
                (person_id, role_code),
            ).fetchall()
        return [self.interaction(row["interaction_id"]) for row in rows]

    def cases_for_person(self, person_id: str) -> list[dict[str, Any]]:
        self._require_person(person_id)
        rows = self.connection.execute(
            "SELECT DISTINCT c.case_id, c.case_type, c.occurred_at, c.time_status, c.provenance_id "
            "FROM cases c JOIN interactions i ON i.case_id=c.case_id "
            "JOIN interaction_participants p ON p.interaction_id=i.interaction_id "
            "WHERE p.person_id=? ORDER BY c.case_id",
            (person_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _require_person(self, person_id: str) -> None:
        if self.connection.execute("SELECT 1 FROM people WHERE person_id=?", (person_id,)).fetchone() is None:
            raise ValueError(f"Unknown pseudonymous person: {person_id}")

    def _require_provenance(self, provenance_id: str) -> None:
        if self.connection.execute("SELECT 1 FROM provenance_records WHERE provenance_id=?", (provenance_id,)).fetchone() is None:
            raise ValueError(f"Unknown provenance record: {provenance_id}")

    @staticmethod
    def _validate_information_status(status: str) -> None:
        if status not in INFORMATION_STATUSES:
            raise ValueError(f"Unsupported information status: {status}")
