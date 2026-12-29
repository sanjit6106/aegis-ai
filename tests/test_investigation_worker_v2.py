import json
import time
import threading

import pandas as pd
import pytest

from src.investigation.worker_v2 import (
    InvestigationWorkerV2
)

from src.reliability.retry import (
    InvestigationTimeout
)


class MockPipeline:

    def build(
        self,
        incident,
        prediction,
        history
    ):

        return {
            "incident_id": incident["incident_id"]
        }


class MockWorkflow:

    def invoke(
        self,
        state,
        config=None,
        cancellation_token=None
    ):

        cancellation_token.raise_if_cancelled()

        return {
            "status": "awaiting_human_review",
            "evidence_accepted": True,
            "final_report": "Test investigation"
        }


class BlockingWorkflow:

    def __init__(self):

        self.started = threading.Event()

    def invoke(
        self,
        state,
        config=None,
        cancellation_token=None
    ):

        self.started.set()

        while True:

            cancellation_token.raise_if_cancelled()

            cancellation_token.wait(0.02)


class TimeoutWorkflow:

    def invoke(self, *args, **kwargs):

        raise InvestigationTimeout(
            "Test execution deadline"
        )


class FailedWorkflow:

    def invoke(self, *args, **kwargs):

        raise RuntimeError(
            "Test workflow failure"
        )


class InvalidWorkflow:

    def invoke(self, *args, **kwargs):

        return {
            "status": "invalid_status"
        }


def make_worker(
    tmp_path,
    workflow=None,
    queue_size=5
):

    return InvestigationWorkerV2(
        pipeline=MockPipeline(),
        workflow=workflow or MockWorkflow(),
        output_dir=tmp_path,
        max_queue_size=queue_size,
        shutdown_timeout=2
    )


def submit(worker, incident_id="AEGIS-TEST"):

    return worker.submit(
        incident={
            "incident_id": incident_id
        },
        prediction={
            "anomaly_score": 0.99
        },
        history=pd.DataFrame({
            "metric_1": [1.0, 2.0, 3.0]
        })
    )


def read_status(
    tmp_path,
    incident_id="AEGIS-TEST"
):

    path = (
        tmp_path
        / incident_id
        / "status.json"
    )

    return json.loads(path.read_text())


def test_successful_investigation(tmp_path):

    worker = make_worker(tmp_path)

    assert submit(worker) == "queued"

    assert worker.shutdown(
        drain=True,
        timeout=5
    )

    summary = worker.summary()

    assert summary["completed"] == 1

    assert summary["failed"] == 0

    assert read_status(tmp_path)["status"] == (
        "awaiting_human_review"
    )


def test_duplicate_submission(tmp_path):

    worker = make_worker(tmp_path)

    assert submit(worker) == "queued"

    assert submit(worker) == "duplicate"

    assert worker.shutdown(timeout=5)

    assert worker.summary()["duplicates"] == 1


def test_reject_after_shutdown(tmp_path):

    worker = make_worker(tmp_path)

    assert worker.shutdown(timeout=5)

    assert submit(worker) == "worker_closed"


def test_active_cancellation(tmp_path):

    workflow = BlockingWorkflow()

    worker = make_worker(
        tmp_path,
        workflow
    )

    try:

        submit(worker)

        assert workflow.started.wait(2)

        assert worker.cancel_active()

        assert worker.shutdown(
            drain=False,
            timeout=5
        )

        assert read_status(tmp_path)["status"] == (
            "cancelled"
        )

        assert worker.summary()["cancelled"] == 1

    finally:

        worker.shutdown(
            drain=False,
            timeout=5
        )


def test_cancel_pending_tasks(tmp_path):

    workflow = BlockingWorkflow()

    worker = make_worker(
        tmp_path,
        workflow
    )

    try:

        submit(worker, "AEGIS-ONE")

        assert workflow.started.wait(2)

        submit(worker, "AEGIS-TWO")

        submit(worker, "AEGIS-THREE")

        assert worker.shutdown(
            drain=False,
            timeout=5
        )

        assert worker.summary()["cancelled"] == 3

        for incident_id in [
            "AEGIS-ONE",
            "AEGIS-TWO",
            "AEGIS-THREE"
        ]:

            assert read_status(
                tmp_path,
                incident_id
            )["status"] == "cancelled"

    finally:

        worker.shutdown(
            drain=False,
            timeout=5
        )


def test_timeout_status(tmp_path):

    worker = make_worker(
        tmp_path,
        TimeoutWorkflow()
    )

    submit(worker)

    assert worker.shutdown(timeout=5)

    assert read_status(tmp_path)["status"] == (
        "timed_out"
    )

    assert worker.summary()["timed_out"] == 1


def test_failure_status(tmp_path):

    worker = make_worker(
        tmp_path,
        FailedWorkflow()
    )

    submit(worker)

    assert worker.shutdown(timeout=5)

    assert read_status(tmp_path)["status"] == (
        "failed"
    )

    assert worker.summary()["failed"] == 1


def test_invalid_result_status(tmp_path):

    worker = make_worker(
        tmp_path,
        InvalidWorkflow()
    )

    submit(worker)

    assert worker.shutdown(timeout=5)

    assert worker.summary()["failed"] == 1


def test_queue_full(tmp_path):

    workflow = BlockingWorkflow()

    worker = make_worker(
        tmp_path,
        workflow,
        queue_size=1
    )

    try:

        submit(worker, "AEGIS-ONE")

        assert workflow.started.wait(2)

        assert submit(
            worker,
            "AEGIS-TWO"
        ) == "queued"

        assert submit(
            worker,
            "AEGIS-THREE"
        ) == "queue_full"

        assert worker.summary()["queue_full"] == 1

    finally:

        worker.shutdown(
            drain=False,
            timeout=5
        )


def test_shutdown_deadline(tmp_path):

    workflow = BlockingWorkflow()

    worker = make_worker(
        tmp_path,
        workflow
    )

    try:

        submit(worker)

        assert workflow.started.wait(2)

        start = time.monotonic()

        result = worker.shutdown(
            drain=True,
            timeout=0.2
        )

        elapsed = time.monotonic() - start

        assert result is False

        assert elapsed < 2

        assert worker.shutdown(
            drain=False,
            timeout=5
        )

        assert worker.summary()["cancelled"] == 1

    finally:

        worker.shutdown(
            drain=False,
            timeout=5
        )


def test_repeated_shutdown(tmp_path):

    worker = make_worker(tmp_path)

    assert worker.shutdown(timeout=5)

    assert worker.shutdown(timeout=5)

    assert worker.summary()["worker_state"] == (
        "stopped"
    )


def test_safety_flags(tmp_path):

    worker = make_worker(tmp_path)

    submit(worker)

    assert worker.shutdown(timeout=5)

    status = read_status(tmp_path)

    assert status["human_approval_required"]

    assert not status[
        "automatic_remediation_allowed"
    ]

    assert not status["deployment_approved"]


def test_invalid_incident_id(tmp_path):

    worker = make_worker(tmp_path)

    try:

        with pytest.raises(ValueError):

            submit(worker, "../invalid")

    finally:

        worker.shutdown(timeout=5)


def test_final_statistics(tmp_path):

    worker = make_worker(tmp_path)

    submit(worker, "AEGIS-ONE")

    submit(worker, "AEGIS-TWO")

    assert worker.shutdown(timeout=5)

    summary = worker.summary()

    terminal_count = sum(
        summary[key]
        for key in [
            "completed",
            "failed",
            "cancelled",
            "timed_out"
        ]
    )

    assert terminal_count == summary["submitted"]

    assert summary["pending_investigations"] == 0

    assert summary["active_incident_id"] is None

    assert summary["thread_alive"] is False