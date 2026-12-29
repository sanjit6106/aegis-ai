"""Kill only a dedicated child at a known durable boundary."""
import json
import multiprocessing
import time
from datetime import datetime, timezone
from threading import Event
from unittest.mock import Mock

import pandas as pd
import pytest

from src.investigation.worker_v2 import InvestigationWorkerV2
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore


def _child(folder, boundary, ready):
    submitted = Event()
    def pause():
        assert submitted.wait(5)
        ready.send(True)
        Event().wait(30)
        raise RuntimeError("Parent did not stop child")

    class Workflow:
        def invoke(self, *args, **kwargs):
            if boundary == "active":
                pause()
            return {"status": "awaiting_human_review", "final_report": "committed"}

    class Worker(InvestigationWorkerV2):
        def _export(self, record):
            if boundary == "committed" and record["status"] == "awaiting_human_review":
                pause()
            super()._export(record)

    instance = Worker(Mock(build=Mock(return_value={})), Workflow(), folder,
                      run_id="restart", lease_seconds=0.6)
    instance.submit({"incident_id": "first"}, {}, pd.DataFrame({"x": [1.0]}))
    instance.submit({"incident_id": "second"}, {}, pd.DataFrame({"x": [2.0]}))
    submitted.set()
    instance.shutdown(timeout=35)


@pytest.mark.parametrize("boundary", ["active", "committed"])
def test_forced_process_exit_and_restart(tmp_path, boundary):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_child, args=(tmp_path, boundary, writer))
    child.start()
    writer.close()
    try:
        assert reader.poll(15) and reader.recv()
    finally:
        child.kill()
        child.join(5)
        reader.close()
    assert child.exitcode < 0
    store = InvestigationStore(Database(tmp_path / "investigations.db"))
    assert store.database.health()["healthy"]
    assert store.get("second")["status"] == "queued"
    first = store.get("first")
    if boundary == "active":
        expiry = datetime.fromisoformat(first["lease_expires_at"])
        time.sleep(max(0, (expiry - datetime.now(timezone.utc)).total_seconds()) + 0.02)
    else:
        assert first["result"]["final_report"] == "committed"
        assert not (tmp_path / "first/incident_report.md").exists()
    workflow = Mock()
    workflow.invoke.return_value = {"status": "awaiting_human_review", "final_report": "new"}
    worker = InvestigationWorkerV2(Mock(build=Mock(return_value={})), workflow,
                                   tmp_path, run_id="restart", store=store)
    assert worker.shutdown(timeout=5)
    assert workflow.invoke.call_count == (2 if boundary == "active" else 1)
    assert store.get("first")["attempts"] == (2 if boundary == "active" else 1)
    for name in ("first", "second"):
        record = store.get(name)
        assert record["status"] == "awaiting_human_review"
        assert json.loads((tmp_path / name / "investigation_result.json").read_text()) == record["result"]
        assert sum(e["event_type"] == "status_changed" for e in store.events(name)) == 1
