import sqlite3

from psychbench.annotation_database import AnnotationDatabase
from psychbench.case_graph import CaseGraph
from psychbench.identity_vault import IdentityVault


def test_interaction_is_single_record_with_distinct_roles_context_and_reporter(tmp_path):
    key = b"z" * 32
    with IdentityVault(tmp_path / "identity" / "vault.sqlite", key) as vault:
        sender_id = vault.resolve_person_id("study-1", "synthetic-source", "person-a")
        receiver_id = vault.resolve_person_id("study-1", "synthetic-source", "person-b")
        reporter_id = vault.resolve_person_id("study-1", "synthetic-source", "person-c")

        with AnnotationDatabase(tmp_path / "annotations.sqlite") as db:
            graph = CaseGraph(db)
            for person_id in (sender_id, receiver_id, reporter_id):
                graph.register_person(person_id, "study-1")
            provenance_id = graph.add_provenance(
                source_type="synthetic_test_fixture",
                source_namespace="synthetic-source",
                observation_type="reported_by_participant",
                reporter_person_id=reporter_id,
            )
            case_id = graph.create_case("interpersonal_report", provenance_id)
            interaction_id = graph.create_interaction(case_id, provenance_id)
            sender_participant = graph.add_participant(interaction_id, "person", provenance_id, person_id=sender_id)
            assert graph.add_participant(interaction_id, "person", provenance_id, person_id=sender_id) == sender_participant
            graph.add_participant_role(sender_participant, "sender", provenance_id, information_status="explicitly_recorded")
            graph.add_participant_role(sender_participant, "speaker", provenance_id, information_status="directly_observed")
            receiver_participant = graph.add_participant(interaction_id, "person", provenance_id, person_id=receiver_id)
            graph.add_participant_role(receiver_participant, "receiver", provenance_id, information_status="reported_by_participant")
            graph.add_participant(interaction_id, "unknown_person", provenance_id)
            graph.add_context_fact(interaction_id, "platform", "WhatsApp", provenance_id, information_status="explicitly_recorded")
            graph.add_context_fact(interaction_id, "place", "online", provenance_id, information_status="reported_by_participant")
            graph.add_context_fact(interaction_id, "interaction_type", "direct_message", provenance_id, information_status="explicitly_recorded")
            graph.add_context_fact(interaction_id, "meeting_room", None, provenance_id, information_status="unknown")
            graph.add_interaction_report(
                interaction_id,
                provenance_id,
                observation_type="reported_by_participant",
                reporter_person_id=reporter_id,
                reporter_entity_kind="person",
            )
            graph.add_relationship_assertion(sender_id, receiver_id, "colleague", "reported_by_participant", provenance_id, case_id=case_id)

            detail = graph.interaction(interaction_id)
            assert detail["interaction"]["case_id"] == case_id
            assert len({item["participant_id"] for item in detail["participants"]}) == 3
            assert {item["role_code"] for item in detail["participants"]} >= {"sender", "speaker", "receiver"}
            context = {item["dimension"]: item["value"] for item in detail["context"]}
            assert context == {"platform": "WhatsApp", "place": "online", "interaction_type": "direct_message", "meeting_room": None}
            assert detail["reports"][0]["reporter_person_id"] == reporter_id
            assert len(graph.interactions_for_person(sender_id, role_code="sender")) == 1
            assert graph.interactions_for_person(receiver_id, role_code="sender") == []
            assert graph.cases_for_person(receiver_id)[0]["case_id"] == case_id
            assert db.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == 1
            assert db.connection.execute("SELECT COUNT(*) FROM relationship_assertions").fetchone()[0] == 1
            assert db.connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_unknown_entities_do_not_create_person_records(tmp_path):
    with AnnotationDatabase(tmp_path / "annotations.sqlite") as db:
        graph = CaseGraph(db)
        provenance_id = graph.add_provenance(source_type="fixture", observation_type="unknown")
        case_id = graph.create_case("unresolved_report", provenance_id)
        interaction_id = graph.create_interaction(case_id, provenance_id)
        participant_id = graph.add_participant(interaction_id, "unidentified_sender", provenance_id)
        row = db.connection.execute("SELECT person_id, entity_kind FROM interaction_participants WHERE participant_id=?", (participant_id,)).fetchone()
        assert row["person_id"] is None
        assert row["entity_kind"] == "unidentified_sender"
        assert db.connection.execute("SELECT COUNT(*) FROM people").fetchone()[0] == 0
