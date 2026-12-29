import json
import sqlite3
from unittest.mock import Mock

import pandas as pd
import pytest

from src.investigation.worker_v2 import InvestigationWorkerV2
from src.reliability.events import LifecycleLog


def start(tmp_path):
    workflow = Mock()
    workflow.invoke.return_value = {"status": "awaiting_human_review", "final_report": "review"}
    return InvestigationWorkerV2(Mock(build=Mock(return_value={})), workflow,
                                 tmp_path, run_id="fault-test")


def submit(worker, name="one"):
    return worker.submit({"incident_id": name}, {"private": "telemetry-secret"},
                         pd.DataFrame({"x": [1.]}))


def events(worker):
    text = worker.log.path.read_text()
    assert "telemetry-secret" not in text and "lease_token" not in text
    return [json.loads(line) for line in text.splitlines()]


def test_log_order_and_context(tmp_path):
    worker = start(tmp_path)
    submit(worker)
    assert worker.shutdown()
    rows = events(worker)
    assert all(r["run_id"] == "fault-test" and r["worker_id"] == worker.worker_id for r in rows)
    assert [r["event"] for r in rows if r["incident_id"]] == [
        "queued", "claimed", "terminal_committed", "report_exported"]
    assert rows[-1]["event"] == "worker_exit"


def test_log_redaction(tmp_path):
    log = LifecycleLog(tmp_path / "events.jsonl", "run")
    log.emit("error", error=ValueError("secret"))
    assert "secret" not in log.path.read_text()
    assert json.loads(log.path.read_text())["error_type"] == "ValueError"


def test_unwritable_logs_do_not_lose_task(tmp_path):
    worker = start(tmp_path)
    worker.log.path = tmp_path  # writing to a directory raises OSError
    submit(worker)
    assert worker.shutdown()
    assert worker.summary()["log_write_failures"] > 0
    assert worker.store.get("one")["status"] == "awaiting_human_review"


def test_submission_disk_error_is_not_acknowledged(tmp_path, monkeypatch):
    worker = start(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(worker.store, "_add_event", Mock(side_effect=sqlite3.OperationalError("full")))
        with pytest.raises(sqlite3.OperationalError):
            submit(worker)
        assert worker.store.get("one") is None
    assert submit(worker) == "queued"
    assert worker.shutdown()
    assert worker.summary()["submitted"] == 1
    assert any(e["event"] == "submission_failed" for e in events(worker))


@pytest.mark.parametrize("fault", ["empty_report", "nonfinite", "evidence"])
def test_bad_task_does_not_block_following_task(tmp_path, fault):
    worker = start(tmp_path)
    good = worker.workflow.invoke.return_value
    if fault == "evidence":
        worker.pipeline.build.side_effect = [ValueError("malformed data"), {}]
    else:
        bad = dict(good, final_report=" ") if fault == "empty_report" else dict(good, score=float("nan"))
        worker.workflow.invoke.side_effect = [bad, good]
    submit(worker)
    submit(worker, "two")
    assert worker.shutdown()
    assert worker.store.get("one")["status"] == "failed"
    assert not (tmp_path / "one/incident_report.md").exists()
    assert worker.store.get("two")["status"] == "awaiting_human_review"
    assert any(e["event"] == "execution_interrupted" for e in events(worker))


def test_preview_error_preserves_acknowledgement(tmp_path, monkeypatch):
    worker = start(tmp_path)
    monkeypatch.setattr(worker, "_publish_preview", Mock(side_effect=OSError("read-only")))
    assert submit(worker) == "queued"
    assert worker.shutdown()
    assert worker.store.get("one")["status"] == "awaiting_human_review"
    assert any(e["event"] == "preview_failed" for e in events(worker))
