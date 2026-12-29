import json
import sys
import time
import subprocess
import threading

from unittest.mock import Mock

import pytest

from src.reliability.config import (
    ReliabilityConfig
)

from src.reliability.cancellation import (
    CancellationToken,
    InvestigationCancelled
)

from src.reliability.retry import (
    InvestigationTimeout,
    PermanentExecutionError,
    TransientExecutionError
)

from src.reliability.process_runner import (
    CancellableProcessRunner
)

from src.reliability.cancellable_executor import (
    CancellableWorkflowExecutor
)


def make_runner():

    return CancellableProcessRunner(
        poll_interval=0.05,
        termination_grace=1.0
    )


def make_response(result):

    return subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(result)
    )


def test_process_success():

    runner = make_runner()

    result = runner.run(
        command=[
            sys.executable,
            "-c",
            "print('success')"
        ],
        payload="",
        timeout=5
    )

    assert result.returncode == 0
    assert result.stdout.strip() == "success"


def test_process_input():

    runner = make_runner()

    result = runner.run(
        command=[
            sys.executable,
            "-c",
            "import sys; print(sys.stdin.read())"
        ],
        payload="AEGIS",
        timeout=5
    )

    assert result.stdout.strip() == "AEGIS"


def test_process_timeout():

    runner = make_runner()

    start = time.monotonic()

    with pytest.raises(InvestigationTimeout):

        runner.run(
            command=[
                sys.executable,
                "-c",
                "import time; time.sleep(30)"
            ],
            payload="",
            timeout=0.3
        )

    assert time.monotonic() - start < 5


def test_cancel_before_execution():

    token = CancellationToken()
    token.cancel()

    runner = make_runner()

    with pytest.raises(InvestigationCancelled):

        runner.run(
            command=[
                sys.executable,
                "-c",
                "print('unexpected')"
            ],
            payload="",
            timeout=5,
            cancellation_token=token
        )


def test_cancel_running_process():

    token = CancellationToken()

    timer = threading.Timer(
        0.3,
        token.cancel
    )

    runner = make_runner()

    start = time.monotonic()

    timer.start()

    try:

        with pytest.raises(
            InvestigationCancelled
        ):

            runner.run(
                command=[
                    sys.executable,
                    "-c",
                    "import time; time.sleep(30)"
                ],
                payload="",
                timeout=60,
                cancellation_token=token
            )

    finally:

        timer.cancel()
        timer.join()

    assert time.monotonic() - start < 5


def test_process_nonzero_exit():

    runner = make_runner()

    result = runner.run(
        command=[
            sys.executable,
            "-c",
            "import sys; sys.exit(3)"
        ],
        payload="",
        timeout=5
    )

    assert result.returncode == 3


def test_executor_success():

    runner = Mock()

    runner.run.return_value = make_response({
        "success": True,
        "result": {
            "status": "awaiting_human_review"
        }
    })

    executor = CancellableWorkflowExecutor(
        process_runner=runner
    )

    result = executor.invoke({})

    assert result["status"] == (
        "awaiting_human_review"
    )

    assert result["human_approval_required"]

    assert not result[
        "automatic_remediation_allowed"
    ]

    assert not result["deployment_approved"]


def test_executor_transient_retry():

    runner = Mock()

    runner.run.side_effect = [

        make_response({
            "success": False,
            "error": "Temporary failure",
            "retryable": True
        }),

        make_response({
            "success": True,
            "result": {
                "status": "awaiting_human_review"
            }
        })
    ]

    executor = CancellableWorkflowExecutor(
        reliability_config=ReliabilityConfig(
            max_attempts=2,
            initial_retry_delay=0
        ),
        process_runner=runner
    )

    result = executor.invoke({})

    assert runner.run.call_count == 2
    assert result["workflow_attempts"] == 2

    assert result["status"] == (
        "awaiting_human_review"
    )


def test_executor_permanent_failure():

    runner = Mock()

    runner.run.return_value = make_response({
        "success": False,
        "error": "Invalid configuration",
        "retryable": False
    })

    executor = CancellableWorkflowExecutor(
        process_runner=runner
    )

    with pytest.raises(
        PermanentExecutionError
    ):

        executor.invoke({})

    assert runner.run.call_count == 1


def test_executor_retry_exhaustion():

    runner = Mock()

    runner.run.return_value = make_response({
        "success": False,
        "error": "Server unavailable",
        "retryable": True
    })

    executor = CancellableWorkflowExecutor(
        reliability_config=ReliabilityConfig(
            max_attempts=2,
            initial_retry_delay=0
        ),
        process_runner=runner
    )

    with pytest.raises(
        TransientExecutionError
    ):

        executor.invoke({})

    assert runner.run.call_count == 2


def test_executor_cancelled():

    token = CancellationToken()
    token.cancel()

    runner = Mock()

    executor = CancellableWorkflowExecutor(
        process_runner=runner
    )

    with pytest.raises(
        InvestigationCancelled
    ):

        executor.invoke(
            {},
            cancellation_token=token
        )

    runner.run.assert_not_called()


def test_executor_timeout_not_retried():

    runner = Mock()

    runner.run.side_effect = (
        InvestigationTimeout("Deadline exceeded")
    )

    executor = CancellableWorkflowExecutor(
        process_runner=runner
    )

    with pytest.raises(
        InvestigationTimeout
    ):

        executor.invoke({})

    assert runner.run.call_count == 1


def test_cancel_during_retry_backoff():

    token = CancellationToken()

    runner = Mock()

    runner.run.return_value = make_response({
        "success": False,
        "error": "Temporary failure",
        "retryable": True
    })

    executor = CancellableWorkflowExecutor(
        reliability_config=ReliabilityConfig(
            max_attempts=2,
            initial_retry_delay=10
        ),
        process_runner=runner
    )

    timer = threading.Timer(
        0.2,
        token.cancel
    )

    start = time.monotonic()

    timer.start()

    try:

        with pytest.raises(
            InvestigationCancelled
        ):

            executor.invoke(
                {},
                cancellation_token=token
            )

    finally:

        timer.cancel()
        timer.join()

    assert runner.run.call_count == 1

    assert time.monotonic() - start < 5


def test_invalid_response_structure():

    runner = Mock()

    runner.run.return_value = make_response([])

    executor = CancellableWorkflowExecutor(
        process_runner=runner
    )

    with pytest.raises(
        PermanentExecutionError
    ):

        executor.invoke({})