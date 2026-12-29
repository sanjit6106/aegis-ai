import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

import pandas as pd
import pytest

from src.investigation.task_payload import encode_task
from src.investigation.worker_v2 import InvestigationWorkerV2
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, LeaseError


@pytest.fixture
def store(tmp_path):
    return InvestigationStore(Database(tmp_path / "recovery.db"))


def enqueue(store, name="a", run="run"):
    payload = encode_task({"incident_id": name}, {}, pd.DataFrame({"m": [1.0]}))
    store.create(name, run, "machine", payload)


def expired(store, monkeypatch):
    enqueue(store)
    claim = store.claim_next("old", 30)
    monkeypatch.setattr(store, "_now", lambda: claim["lease_expires_at"])
    return claim


def worker(store, tmp_path, workflow=None, **kwargs):
    if workflow is None:
        workflow = Mock()
        workflow.invoke.return_value = {
            "status": "awaiting_human_review", "final_report": "ok"
        }
    return InvestigationWorkerV2(
        Mock(build=Mock(return_value={})), workflow, tmp_path,
        store=store, run_id="run", **kwargs,
    )


def test_recovery_is_run_scoped_and_preserves_live_and_unleased(store, monkeypatch):
    for name in ("legacy", "active", "dead", "foreign", "done"):
        enqueue(store, name, "other" if name == "foreign" else "run")
    store.transition("legacy", "investigating")
    store.transition("done", "cancelled")
    store.claim_by_id("foreign", "other", 1)
    store.claim_by_id("active", "healthy", 100)
    dead = store.claim_by_id("dead", "gone", 30)
    monkeypatch.setattr(store, "_now", lambda: dead["lease_expires_at"])
    assert store.recover_expired("run") == {"dead": "queued"}
    assert store.active_count("run") == 2
    assert store.active_count("other") == 1
    assert store.get("done")["status"] == "cancelled"
    assert store.get("dead")["heartbeat_at"] is None
    assert store.get("dead")["attempts"] == 1


def test_concurrent_recovery_and_old_owner_fencing(store, monkeypatch):
    old = expired(store, monkeypatch)
    barrier = Barrier(4)

    def recover(_):
        barrier.wait(timeout=5)
        return store.recover_expired("run")

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(recover, range(4)))
    assert outcomes.count({"a": "queued"}) == 1
    assert outcomes.count({}) == 3
    new = store.claim_next("old", 30)
    assert new["attempts"] == 2
    args = ("a", "old", old["lease_token"])
    with pytest.raises(LeaseError):
        store.complete_owned(*args, {})
    with pytest.raises(LeaseError), store.owned_export(*args):
        pytest.fail("superseded claim was allowed to export")
    assert store.verify_ownership("a", "old", new["lease_token"])
    assert old["lease_token"] not in str(store.events("a"))


def test_recovery_rolls_back_with_audit_failure(store, monkeypatch):
    expired(store, monkeypatch)
    monkeypatch.setattr(store, "_add_event", Mock(side_effect=RuntimeError("disk")))
    with pytest.raises(RuntimeError):
        store.recover_expired("run")
    assert store.active_count("run") == 1
    assert store.pending("run") == 0


@pytest.mark.parametrize("limit,expected", [(1, "failed"), (3, "awaiting_human_review")])
def test_startup_recovery_and_retry_limit(store, tmp_path, monkeypatch, limit, expected):
    expired(store, monkeypatch)
    instance = worker(store, tmp_path, max_claims=limit)
    assert instance.shutdown()
    record = store.get("a")
    assert record["status"] == expected
    assert record["attempts"] == (1 if limit == 1 else 2)
    assert instance.summary()["recovery_exhausted" if limit == 1 else "requeued"] == 1
    assert json.loads((tmp_path / "a/status.json").read_text())["status"] == expected
    assert store.recover_expired("run") == {}


def test_renewal_keeps_claim_beyond_original_deadline(store, tmp_path, monkeypatch):
    enqueue(store)
    renewed = Event()
    finish = Event()
    original = store.renew_lease

    def renew(*args):
        row = original(*args)
        renewed.set()
        return row

    monkeypatch.setattr(store, "renew_lease", renew)
    workflow = Mock()

    def invoke(*args, **kwargs):
        assert finish.wait(5)
        return {"status": "awaiting_human_review", "final_report": "review"}

    workflow.invoke.side_effect = invoke
    instance = worker(store, tmp_path, workflow, lease_seconds=1.5)
    try:
        assert renewed.wait(4)
        deadline = store.events("a")[1]["details"]["lease_expires_at"]
        monkeypatch.setattr(store, "_now", lambda: deadline)
        assert store.recover_expired("run") == {}
    finally:
        finish.set()
        assert instance.shutdown()
    assert instance.summary()["lease_renewals"] >= 1
    assert store.get("a")["status"] == "awaiting_human_review"


def test_heartbeat_failure_abandons_claim(store, tmp_path, monkeypatch):
    enqueue(store)
    monkeypatch.setattr(store, "renew_lease", Mock(side_effect=OSError("busy")))
    workflow = Mock()
    cancelled = Event()

    def invoke(*args, cancellation_token, **kwargs):
        if cancellation_token.wait(3):
            cancelled.set()
        cancellation_token.raise_if_cancelled()

    workflow.invoke.side_effect = invoke
    instance = worker(store, tmp_path, workflow, lease_seconds=0.9)
    assert not instance.shutdown(timeout=5)
    assert cancelled.is_set()
    assert store.active_count("run") == 1
    assert not (tmp_path / "a/incident_report.md").exists()


def test_idle_worker_discovers_expired_claim(store, tmp_path):
    enqueue(store)
    store.claim_next("old", 0.2)
    workflow = Mock()
    started = Event()

    def invoke(*args, **kwargs):
        started.set()
        return {"status": "awaiting_human_review", "final_report": "ok"}

    workflow.invoke.side_effect = invoke
    instance = worker(store, tmp_path, workflow, lease_seconds=0.9)
    try:
        assert started.wait(4)
    finally:
        assert instance.shutdown()
    assert store.get("a")["attempts"] == 2


@pytest.mark.parametrize("options", [
    {"lease_seconds": 0}, {"lease_seconds": float("nan")},
    {"max_claims": 0}, {"max_claims": True},
])
def test_invalid_configuration(store, tmp_path, options):
    with pytest.raises(ValueError):
        worker(store, tmp_path, **options)
