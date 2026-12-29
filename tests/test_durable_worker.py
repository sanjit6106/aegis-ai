import json
import sys
from unittest.mock import Mock

import pandas as pd
import pytest

from src.investigation.task_payload import encode_task
from src.investigation.worker_v2 import InvestigationWorkerV2
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, QueueFull
from src.reliability.retry import InvestigationTimeout


@pytest.fixture
def store(tmp_path):
    return InvestigationStore(Database(tmp_path / "state.db"))


def inputs(name="one"):
    return (
        {"incident_id": name, "machine": "machine-1-8"},
        {"time_step": 43, "machine": "machine-1-8"},
        pd.DataFrame({"z": [1.25, 2.5], "a": [0.5, 4.0]}, index=[42, 43]),
    )


def enqueue(store, name="one", run="abcde123", **kwargs):
    store.create(name, run, "machine-1-8", encode_task(*inputs(name)), **kwargs)


class Workflow:
    def invoke(self, state, **kwargs):
        return {"status": "awaiting_human_review", "final_report": "review",
                "early_prediction_enabled": True, "workflow_attempts": 2}


def start(store, directory, workflow=None, pipeline=None):
    return InvestigationWorkerV2(
        pipeline or Mock(build=Mock(return_value={})), workflow or Workflow(),
        directory, store=store, run_id="abcde123",
    )


def test_resume_scoped_queue_and_repair_exports(store, tmp_path):
    enqueue(store, "other", "other")
    enqueue(store)
    pipeline = Mock(build=Mock(return_value={}))
    reopened = InvestigationStore(Database(store.database.path))
    worker = start(reopened, tmp_path, pipeline=pipeline)
    assert worker.shutdown()
    pd.testing.assert_frame_equal(pipeline.build.call_args.args[2], inputs()[2])
    assert store.get("other")["status"] == "queued"
    record = store.get("one")
    assert record["attempts"] == 1
    assert record["result"]["early_prediction_enabled"] is False
    directory = tmp_path / "one"
    status = json.loads((directory / "status.json").read_text())
    assert status["attempt"] == 1 and status["workflow_attempts"] == 2
    (directory / "status.json").write_text("{}")
    (directory / "investigation_result.json").write_text("{}")
    restarted = start(store, tmp_path, pipeline=pipeline)
    assert restarted.submit(*inputs()) == "duplicate"
    assert restarted.shutdown()
    assert pipeline.build.call_count == 1
    assert json.loads((directory / "status.json").read_text())["status"] == record["status"]
    assert json.loads((directory / "investigation_result.json").read_text()) == record["result"]


@pytest.mark.parametrize("error,status", [
    (InvestigationTimeout("slow"), "timed_out"), (ValueError("bad"), "failed")
])
def test_durable_failure(store, tmp_path, error, status):
    workflow = Workflow()
    workflow.invoke = Mock(side_effect=error)
    worker = start(store, tmp_path, workflow)
    assert worker.submit(*inputs()) == "queued"
    assert worker.shutdown()
    record = store.get("one")
    assert record["status"] == status and record["error"] == str(error)
    exported = json.loads((tmp_path / "one/status.json").read_text())
    assert exported["status"] == status
    assert exported["error_type"] == type(error).__name__
    assert exported["updated_at"] == record["updated_at"]


def test_capacity_is_scoped_and_rejection_does_not_persist(store):
    enqueue(store, max_queued=1)
    enqueue(store, "other", "other", max_queued=1)
    with pytest.raises(QueueFull):
        enqueue(store, "extra", max_queued=1)
    assert store.get("extra") is None


def test_invalid_snapshot_fails_without_execution(store, tmp_path):
    store.create("one", "abcde123", "machine-1-8", {"version": 42})
    pipeline = Mock()
    assert start(store, tmp_path, pipeline=pipeline).shutdown()
    assert store.get("one")["status"] == "failed"
    pipeline.build.assert_not_called()


def test_lost_lease_does_not_publish_success(store, tmp_path, monkeypatch):
    def expire(*args, **kwargs):
        monkeypatch.setattr(store, "_now", lambda: "2099-01-01T00:00:00+00:00")
        return Workflow().invoke(*args, **kwargs)

    workflow = Workflow()
    workflow.invoke = expire
    worker = start(store, tmp_path, workflow)
    worker.submit(*inputs())
    assert not worker.shutdown()
    assert store.get("one")["status"] == "investigating"
    assert not (tmp_path / "one/incident_report.md").exists()


def test_resume_cli_preserves_run_summary(store, tmp_path, monkeypatch):
    import src.run_live_v2 as runner

    enqueue(store)
    runtime = tmp_path / "reports/runtime_v2/abcde123"
    runtime.mkdir(parents=True)
    original = runtime / "live_summary.json"
    original.write_text("{}")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "InvestigationStore", lambda: store)
    registry = Mock(supported_machines=["machine-1-8"])
    registry.metadata.return_value = {"config_id": 3365}
    monkeypatch.setattr(runner, "ModelRegistryV2", lambda: registry)
    loader = Mock()
    loader.load.return_value = (None, [1], None)
    monkeypatch.setattr(runner, "SMDLoader", lambda machine: loader)
    engine = Mock()
    monkeypatch.setattr(runner, "InferenceEngineV2", Mock(return_value=engine))
    monkeypatch.setattr(runner, "IncidentEvidencePipelineV2",
                        Mock(return_value=Mock(build=Mock(return_value={}))))
    monkeypatch.setattr(runner, "CancellableWorkflowExecutor", Workflow)
    monkeypatch.setattr(sys, "argv", ["runner", "--resume-investigations", "abcde123"])
    runner.main()
    engine.process.assert_not_called()
    assert original.read_text() == "{}"
    assert store.get("one")["status"] == "awaiting_human_review"
    assert json.loads(next(runtime.glob("resume_*.json")).read_text())["unresolved_claims"] == 0


def test_cancel_active_and_queued_in_store(store, tmp_path):
    from threading import Event
    started = Event()

    class Blocking:
        def invoke(self, state, cancellation_token, **kwargs):
            started.set()
            cancellation_token.wait(5)
            cancellation_token.raise_if_cancelled()

    worker = start(store, tmp_path, Blocking())
    try:
        worker.submit(*inputs())
        assert started.wait(2)
        worker.submit(*inputs("two"))
        assert store.get("two")["status"] == "queued"
    finally:
        assert worker.shutdown(drain=False)
    for name in ("one", "two"):
        assert store.get(name)["status"] == "cancelled"
        assert json.loads((tmp_path / name / "status.json").read_text())["status"] == "cancelled"


def test_export_failure_keeps_committed_result(store, tmp_path, monkeypatch):
    worker = start(store, tmp_path)
    export = worker._export

    def fail_terminal(record):
        if record["status"] == "awaiting_human_review":
            raise OSError("interrupted write")
        export(record)

    monkeypatch.setattr(worker, "_export", fail_terminal)
    worker.submit(*inputs())
    assert not worker.shutdown()
    assert store.get("one")["status"] == "awaiting_human_review"
    assert start(store, tmp_path).shutdown()
    assert (tmp_path / "one/incident_report.md").exists()
    assert store.get("one")["attempts"] == 1
