import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, LeaseError


@pytest.fixture
def store(tmp_path):
    store = InvestigationStore(Database(tmp_path / "lease.db"))
    store.create("a", "run", "machine", {"step": 12})
    return store


@pytest.mark.parametrize("specific", [True, False])
def test_concurrent_claim(store, specific):
    barrier = Barrier(6)

    def claim(number):
        worker = f"worker-{number}"
        barrier.wait(timeout=5)
        if specific:
            return store.claim_by_id("a", worker, 30)
        return store.claim_next(worker, 30)

    with ThreadPoolExecutor(max_workers=6) as pool:
        winners = [r for r in pool.map(claim, range(6)) if r]
    assert len(winners) == 1
    winner = winners[0]
    assert winner["attempts"] == 1
    assert store.verify_ownership("a", winner["worker_id"], winner["lease_token"])
    assert store.claim_next("another", 30) is None
    assert [e["event_type"] for e in store.events("a")] == ["created", "claimed"]
    assert winner["lease_token"] not in repr([store.get("a"), store.list(), store.events("a")])


def test_queue_order_and_specific_claim(store):
    for name in ("b", "c"):
        store.create(name, "run", "machine", {})
    assert store.claim_by_id("missing", "w", 10) is None
    claims = [store.claim_by_id("c", "w", 10), store.claim_next("w", 10),
              store.claim_next("w", 10)]
    assert [r["incident_id"] for r in claims] == ["c", "a", "b"]
    assert len({r["lease_token"] for r in claims}) == 3


@pytest.mark.parametrize("worker,seconds", [
    (" ", 30), (None, 30), ("w", True), ("w", 0), ("w", -1),
    ("w", float("inf")), ("w", float("nan")), ("w", 1e-10),
])
def test_invalid_claim(store, worker, seconds):
    with pytest.raises(ValueError):
        store.claim_next(worker, seconds)
    assert store.get("a")["attempts"] == 0


@pytest.mark.parametrize("reason", ["worker", "token", "expired"])
def test_reject_stale_mutations(store, monkeypatch, reason):
    claim = store.claim_next("w", 10)
    if reason == "expired":
        monkeypatch.setattr(store, "_now", lambda: claim["lease_expires_at"])
    args = ("a", "other" if reason == "worker" else "w",
            "bad" if reason == "token" else claim["lease_token"])
    assert not store.verify_ownership(*args)
    for action in (
        lambda: store.transition("a", "failed"),
        lambda: store.renew_lease(*args, 30),
        lambda: store.complete_owned(*args, {}),
        lambda: store.fail_owned(*args, "failure"),
        lambda: store.cancel_owned(*args),
    ):
        with pytest.raises(LeaseError):
            action()
    assert store.get("a")["status"] == "investigating"
    assert len(store.events("a")) == 2
    assert store.claim_next("new", 30) is None


def test_renew_reopen_and_finish(store, monkeypatch):
    claim = store.claim_next("w", 10)
    args = ("a", "w", claim["lease_token"])
    reopened = InvestigationStore(Database(store.database.path))
    renewed = reopened.renew_lease(*args, 60)
    assert renewed["lease_expires_at"] > claim["lease_expires_at"]
    assert renewed["attempts"] == 1
    monkeypatch.setattr(store, "_now", lambda: claim["lease_expires_at"])
    assert store.verify_ownership(*args)
    flags = dict(human_approval_required=True, early_prediction_enabled=False,
                 deployment_approved=False, automatic_remediation_allowed=False)
    record = store.complete_owned(*args, {k: not v for k, v in flags.items()})
    assert record["result"] == flags
    assert all(record[k] is v for k, v in flags.items())
    assert record["worker_id"] is record["lease_expires_at"] is None
    assert not store.verify_ownership(*args)
    with pytest.raises(LeaseError):
        store.cancel_owned(*args)
    assert [e["event_type"] for e in store.events("a")] == [
        "created", "claimed", "lease_renewed", "status_changed"]


@pytest.mark.parametrize("status", ["cancelled", "timed_out", "failed", "unresolved_requires_review"])
def test_owned_terminal_states(store, status):
    args = ("a", "w", store.claim_next("w", 30)["lease_token"])
    if status == "cancelled":
        store.cancel_owned(*args)
    elif status == "unresolved_requires_review":
        store.complete_owned(*args, {}, status=status)
    else:
        store.fail_owned(*args, "error", timed_out=status == "timed_out")
    assert store.get("a")["status"] == status
    assert store.claim_next("w", 30) is None


def test_claim_event_rollback(store, monkeypatch):
    def fail(*args):
        raise RuntimeError("event failure")

    monkeypatch.setattr(store, "_add_event", fail)
    with pytest.raises(RuntimeError):
        store.claim_next("w", 10)
    assert store.get("a")["status"] == "queued"
    assert store.get("a")["attempts"] == 0


def test_upgrade_v1(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    with db:
        Database._create_v1(db)
        db.execute("PRAGMA user_version = 1")
        db.execute("""INSERT INTO investigations
            (incident_id, run_id, machine, status, payload_json, created_at, updated_at)
            VALUES ('a','run','machine','queued','{"sample":1}','then','then')""")
        db.execute("INSERT INTO investigation_events VALUES (1,'a','created','{}','then')")
    db.close()
    store = InvestigationStore(Database(path))
    assert Database(path).health()["schema_version"] == 2
    assert store.events("a")[0]["event_type"] == "created"
    assert store.claim_next("w", 30)["payload"] == {"sample": 1}
    with pytest.raises(sqlite3.IntegrityError), store.database.connection() as db:
        db.execute("UPDATE investigations SET early_prediction_enabled = 1")


def test_reject_future_version(store):
    with store.database.connection() as db:
        db.execute("PRAGMA user_version = 3")
    with pytest.raises(RuntimeError, match="Unsupported"):
        Database(store.database.path)
    assert store.database.health()["schema_version"] == 3
