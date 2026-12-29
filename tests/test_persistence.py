import pytest
import sqlite3

from concurrent.futures import ThreadPoolExecutor

from src.persistence.database import Database

from src.persistence.investigation_store import (
    InvestigationStore
)


@pytest.fixture
def store(tmp_path):

    return InvestigationStore(
        Database(tmp_path / "test.db")
    )


def create(store, incident_id="AEGIS-TEST"):

    return store.create(
        incident_id=incident_id,
        run_id="test-run",
        machine="machine-1-8",
        payload={
            "anomaly_score": 0.99,
            "time_step": 2113
        }
    )


def test_database_initialization(store):

    health = store.database.health()

    assert health["healthy"]

    assert health["journal_mode"] == "wal"

    assert health["schema_version"] == 2


def test_create_investigation(store):

    assert create(store)

    record = store.get("AEGIS-TEST")

    assert record["status"] == "queued"

    assert record["attempts"] == 0


def test_duplicate_investigation(store):

    assert create(store)

    assert not create(store)

    assert store.summary()["total"] == 1

    assert len(store.events("AEGIS-TEST")) == 1


def test_conflicting_duplicate(store):

    create(store)

    with pytest.raises(ValueError):

        store.create(
            "AEGIS-TEST",
            "different-run",
            "machine-1-8",
            {}
        )


def test_missing_investigation(store):

    assert store.get("MISSING") is None


def test_start_investigation(store):

    create(store)

    record = store.transition(
        "AEGIS-TEST",
        "investigating"
    )

    assert record["status"] == "investigating"

    assert record["attempts"] == 1


def test_complete_investigation(store):

    create(store)

    store.transition(
        "AEGIS-TEST",
        "investigating"
    )

    record = store.transition(
        "AEGIS-TEST",
        "awaiting_human_review",
        result={
            "final_report": "Test report"
        }
    )

    assert record["result"]["final_report"] == (
        "Test report"
    )


def test_cancel_queued_investigation(store):

    create(store)

    record = store.transition(
        "AEGIS-TEST",
        "cancelled"
    )

    assert record["status"] == "cancelled"


def test_timeout_investigation(store):

    create(store)

    store.transition(
        "AEGIS-TEST",
        "investigating"
    )

    record = store.transition(
        "AEGIS-TEST",
        "timed_out",
        error="Deadline exceeded"
    )

    assert record["status"] == "timed_out"

    assert record["error"] == "Deadline exceeded"


def test_invalid_transition(store):

    create(store)

    with pytest.raises(ValueError):

        store.transition(
            "AEGIS-TEST",
            "awaiting_human_review"
        )


def test_terminal_state_protection(store):

    create(store)

    store.transition(
        "AEGIS-TEST",
        "cancelled"
    )

    with pytest.raises(ValueError):

        store.transition(
            "AEGIS-TEST",
            "investigating"
        )


def test_audit_history(store):

    create(store)

    store.transition(
        "AEGIS-TEST",
        "investigating"
    )

    store.transition(
        "AEGIS-TEST",
        "failed",
        error="Test failure"
    )

    events = store.events("AEGIS-TEST")

    assert len(events) == 3

    assert events[0]["event_type"] == "created"

    assert events[-1]["details"]["new_status"] == (
        "failed"
    )


def test_persistence_after_reopen(store):

    create(store)

    reopened = InvestigationStore(
        Database(store.database.path)
    )

    assert reopened.get("AEGIS-TEST")["status"] == (
        "queued"
    )


def test_status_filter(store):

    create(store, "AEGIS-ONE")

    create(store, "AEGIS-TWO")

    store.transition(
        "AEGIS-ONE",
        "cancelled"
    )

    records = store.list(status="queued")

    assert len(records) == 1

    assert records[0]["incident_id"] == "AEGIS-TWO"


def test_run_filter(store):

    create(store)

    assert len(store.list(run_id="test-run")) == 1

    assert store.list(run_id="unknown") == []


def test_summary(store):

    create(store, "AEGIS-ONE")

    create(store, "AEGIS-TWO")

    store.transition(
        "AEGIS-ONE",
        "cancelled"
    )

    summary = store.summary()

    assert summary["total"] == 2

    assert summary["by_status"]["queued"] == 1

    assert summary["by_status"]["cancelled"] == 1


def test_safety_flags(store):

    create(store)

    store.transition(
        "AEGIS-TEST",
        "investigating"
    )

    record = store.transition(
        "AEGIS-TEST",
        "awaiting_human_review",
        result={
            "automatic_remediation_allowed": True,
            "deployment_approved": True
        }
    )

    assert record["human_approval_required"]

    assert not record["automatic_remediation_allowed"]

    assert not record["deployment_approved"]

    assert not record["result"]["deployment_approved"]


def test_concurrent_duplicate_submission(store):

    with ThreadPoolExecutor(max_workers=4) as executor:

        results = list(
            executor.map(
                lambda _: create(store),
                range(8)
            )
        )

    assert sum(results) == 1

    assert store.summary()["total"] == 1


def test_transaction_rollback(store):

    with pytest.raises(RuntimeError):

        with store.database.connection() as connection:

            connection.execute(
                """
                INSERT INTO investigations (
                    incident_id,
                    run_id,
                    machine,
                    status,
                    payload_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "AEGIS-ROLLBACK",
                    "run",
                    "machine",
                    "queued",
                    "{}",
                    "now",
                    "now"
                )
            )

            raise RuntimeError("Simulated failure")

    assert store.get("AEGIS-ROLLBACK") is None


def test_database_safety_constraint(store):

    create(store)

    with pytest.raises(sqlite3.IntegrityError):

        with store.database.connection() as connection:

            connection.execute(
                """
                UPDATE investigations

                SET deployment_approved = 1

                WHERE incident_id = ?
                """,
                ("AEGIS-TEST",)
            )


def test_invalid_incident_id(store):

    with pytest.raises(ValueError):

        create(store, "../invalid")


def test_invalid_json_payload(store):

    with pytest.raises(ValueError):

        store.create(
            "AEGIS-NAN",
            "run",
            "machine",
            {"score": float("nan")}
        )

    assert store.summary()["total"] == 0