import json
import pandas as pd

from src.investigation.worker import (
    InvestigationWorker
)


class MockPipeline:

    def build(
        self,
        incident,
        prediction,
        history
    ):

        return {
            "incident_id": incident[
                "incident_id"
            ]
        }


class MockWorkflow:

    def invoke(self, state, config=None):

        return {
            **state,
            "status": "awaiting_human_review",
            "evidence_accepted": True,
            "final_report": "Mock incident report"
        }


class FailingPipeline:

    def build(self, *args):

        raise RuntimeError(
            "Simulated investigation failure"
        )


def sample_task():

    return (
        {
            "incident_id": "AEGIS-TEST",
            "machine": "machine-1-1"
        },
        {
            "time_step": 0,
            "risk_score": 0.9
        },
        pd.DataFrame({
            "metric_1": [0.5]
        })
    )


def test_successful_investigation(tmp_path):

    worker = InvestigationWorker(
        MockPipeline(),
        MockWorkflow(),
        tmp_path
    )

    try:

        assert worker.submit(
            *sample_task()
        ) == "queued"

    finally:

        worker.shutdown()

    assert worker.summary()["completed"] == 1

    assert (
        tmp_path
        / "AEGIS-TEST"
        / "incident_report.md"
    ).exists()


def test_duplicate_investigation(tmp_path):

    worker = InvestigationWorker(
        MockPipeline(),
        MockWorkflow(),
        tmp_path
    )

    try:

        worker.submit(*sample_task())

        assert worker.submit(
            *sample_task()
        ) == "duplicate"

    finally:

        worker.shutdown()

    assert worker.summary()["submitted"] == 1

    assert worker.summary()["duplicates"] == 1


def test_failed_investigation(tmp_path):

    worker = InvestigationWorker(
        FailingPipeline(),
        MockWorkflow(),
        tmp_path,
        max_attempts=1
    )

    try:

        worker.submit(*sample_task())

    finally:

        worker.shutdown()

    assert worker.summary()["failed"] == 1

    path = (
        tmp_path
        / "AEGIS-TEST"
        / "status.json"
    )

    status = json.loads(
        path.read_text()
    )

    assert status["status"] == "failed"

    assert (
        status["automatic_remediation_allowed"]
        is False
    )


def test_submission_after_shutdown(tmp_path):

    worker = InvestigationWorker(
        MockPipeline(),
        MockWorkflow(),
        tmp_path
    )

    worker.shutdown()

    assert worker.submit(
        *sample_task()
    ) == "worker_closed"
