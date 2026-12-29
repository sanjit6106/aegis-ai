"""Opt in with AEGIS_TEST_PG_BIN. Never opens the configured application database."""
from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.persistence.investigation_store import InvestigationStore, QueueFull, LeaseError
from src.persistence.postgres import PostgresDatabase


def test_postgres_concurrency(dsn):
    store = InvestigationStore(PostgresDatabase(dsn))
    def submit(i):
        try:
            return store.create(f"job{i}", "queue", "m", {}, max_queued=3)
        except QueueFull:
            return False
    with ThreadPoolExecutor(6) as pool:
        assert sum(pool.map(submit, range(8))) == 3
        claims = list(pool.map(lambda n: store.claim_next(str(n), 30, run_id="queue"), range(8)))
    winners = [c for c in claims if c]
    assert len(winners) == len({r["incident_id"] for r in winners}) == 3
    for claim in winners:
        args = claim["incident_id"], claim["worker_id"], claim["lease_token"]
        store.renew_lease(*args, 60)
        store.complete_owned(*args, {"final_report": "review"})
    assert store.pending("queue") == store.active_count("queue") == 0
    assert len(store.incident_ids("queue")) == 3


def test_postgres_recovery(dsn, monkeypatch):
    store = InvestigationStore(PostgresDatabase(dsn))
    store.create("recover", "r", "m", {})
    old = store.claim_by_id("recover", "old", 10)
    monkeypatch.setattr(store, "_now", lambda: old["lease_expires_at"])
    assert store.recover_expired("r") == {"recover": "queued"}
    new = store.claim_next("new", 30, run_id="r")
    with pytest.raises(LeaseError):
        store.fail_owned("recover", "old", old["lease_token"], "stale")
    store.cancel_owned("recover", "new", new["lease_token"])
    assert store.get("recover")["attempts"] == 2


def test_postgres_api(dsn, monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_DATABASE_URL", dsn)
    store = InvestigationStore()
    store.create("api", "12345678", "m", {})
    claim = store.claim_by_id("api", "worker", 60)
    store.complete_owned("api", "worker", claim["lease_token"], {"final_report": "ok"})
    from src.api.replays import Replays
    runs = Replays(tmp_path)
    folder = runs.directory / "12345678"
    folder.mkdir(parents=True)
    (folder / "incidents.jsonl").write_text('{"incident":{"incident_id":"api"}}\n')
    registry = type("Registry", (), {"metadata": lambda self: {"config_id": 3365}})
    with TestClient(create_app(replays=runs, registry_factory=registry),
                    base_url="http://localhost") as client:
        assert client.get("/health/ready").json()["database"] == "postgresql"
        assert client.get("/api/v1/status").status_code == 200
        assert client.get("/api/v1/investigations/api/report").text == "ok"
        assert len(client.get("/api/v1/investigations/api/events").json()) == 3
        assert client.post("/api/v1/incidents/api/acknowledge?run_id=12345678",
                           json={"operator": "tester"}).json()["operator"] == "tester"


def test_postgres_rollback_and_safety(dsn, monkeypatch):
    store = InvestigationStore(PostgresDatabase(dsn))
    store.create("guard", "safety", "m", {})
    with pytest.raises(psycopg.errors.CheckViolation), store.database.connection() as db:
        db.execute("UPDATE investigations SET deployment_approved=1 WHERE incident_id=?", ("guard",))
    def fail(*args):
        raise RuntimeError("audit")
    monkeypatch.setattr(store, "_add_event", fail)
    with pytest.raises(RuntimeError):
        store.claim_by_id("guard", "w", 20)
    assert store.get("guard")["status"] == "queued"


def test_import_snapshot(dsn, tmp_path):
    from src.persistence.database import Database
    from src.persistence.import_sqlite import copy_snapshot
    from src.api.records import Acknowledgements
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute("CREATE DATABASE snapshot_test")
    target = PostgresDatabase(dsn.replace("/postgres?", "/snapshot_test?"))
    source = InvestigationStore(Database(tmp_path / "source.db"))
    source.create("copy", "r", "m", {"step": 4})
    Acknowledgements(source.database).record("r", "copy", "reviewer")
    assert copy_snapshot(source.database.path, target)["investigations"] == 1
    restored = InvestigationStore(target)
    assert restored.get("copy") == source.get("copy")
    assert Acknowledgements(target).for_run("r")["copy"]["operator"] == "reviewer"
    restored.transition("copy", "cancelled")
    assert [e["event_id"] for e in restored.events("copy")] == [1, 2]
    with pytest.raises(ValueError, match="empty"):
        copy_snapshot(source.database.path, target)
