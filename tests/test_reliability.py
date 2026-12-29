import json
import subprocess

from unittest.mock import Mock, patch

import pytest

from src.reliability.config import (
    ReliabilityConfig
)

from src.reliability.retry import (
    RetryController,
    InvestigationTimeout,
    TransientExecutionError,
    PermanentExecutionError
)

from src.reliability.workflow_executor import (
    ReliableWorkflowExecutor
)


def test_default_configuration():

    config = ReliabilityConfig()

    assert config.request_timeout == 90

    assert config.investigation_timeout == 600

    assert config.max_attempts == 2


def test_invalid_timeout():

    with pytest.raises(ValueError):

        ReliabilityConfig(
            investigation_timeout=0
        )


def test_invalid_attempts():

    with pytest.raises(ValueError):

        ReliabilityConfig(
            max_attempts=0
        )


def test_success_without_retry():

    operation = Mock(
        return_value="success"
    )

    controller = RetryController(
        ReliabilityConfig()
    )

    assert controller.execute(
        operation
    ) == "success"

    assert operation.call_count == 1


def test_transient_retry():

    operation = Mock(
        side_effect=[
            TransientExecutionError(
                "Temporary failure"
            ),
            "success"
        ]
    )

    sleeper = Mock()

    controller = RetryController(
        ReliabilityConfig(),
        sleeper=sleeper
    )

    assert controller.execute(
        operation
    ) == "success"

    assert operation.call_count == 2

    sleeper.assert_called_once_with(2.0)


def test_retry_limit():

    operation = Mock(
        side_effect=TransientExecutionError(
            "Unavailable"
        )
    )

    controller = RetryController(
        ReliabilityConfig(
            max_attempts=2
        ),
        sleeper=Mock()
    )

    with pytest.raises(
        TransientExecutionError
    ):

        controller.execute(operation)

    assert operation.call_count == 2


def test_permanent_failure_not_retried():

    operation = Mock(
        side_effect=PermanentExecutionError(
            "Invalid configuration"
        )
    )

    controller = RetryController(
        ReliabilityConfig(),
        sleeper=Mock()
    )

    with pytest.raises(
        PermanentExecutionError
    ):

        controller.execute(operation)

    assert operation.call_count == 1


def test_deadline_exhausted():

    clock = Mock(
        side_effect=[0.0, 11.0]
    )

    operation = Mock()

    controller = RetryController(
        ReliabilityConfig(
            investigation_timeout=10
        ),
        clock=clock
    )

    with pytest.raises(
        InvestigationTimeout
    ):

        controller.execute(operation)

    operation.assert_not_called()


def test_insufficient_retry_budget():

    clock = Mock(
        side_effect=[0.0, 0.0, 9.0]
    )

    operation = Mock(
        side_effect=TransientExecutionError(
            "Temporary failure"
        )
    )

    controller = RetryController(
        ReliabilityConfig(
            investigation_timeout=10,
            initial_retry_delay=2
        ),
        clock=clock,
        sleeper=Mock()
    )

    with pytest.raises(
        InvestigationTimeout
    ):

        controller.execute(operation)


def test_executor_success():

    response = {
        "success": True,
        "result": {
            "status": "awaiting_human_review"
        }
    }

    process = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(response)
    )

    executor = ReliableWorkflowExecutor()

    with patch(
        "src.reliability.workflow_executor.subprocess.run",
        return_value=process
    ):

        result = executor.invoke({})

    assert result["status"] == (
        "awaiting_human_review"
    )

    assert result[
        "human_approval_required"
    ] is True

    assert result[
        "automatic_remediation_allowed"
    ] is False

    assert result[
        "deployment_approved"
    ] is False


def test_executor_timeout():

    executor = ReliableWorkflowExecutor()

    with patch(
        "src.reliability.workflow_executor.subprocess.run",
        side_effect=subprocess.TimeoutExpired(
            cmd="agent_process",
            timeout=1
        )
    ) as runner:

        with pytest.raises(
            InvestigationTimeout
        ):

            executor.invoke({})

    assert runner.call_count == 1


def test_invalid_subprocess_response():

    process = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout="invalid json"
    )

    executor = ReliableWorkflowExecutor()

    with patch(
        "src.reliability.workflow_executor.subprocess.run",
        return_value=process
    ):

        with pytest.raises(
            PermanentExecutionError
        ):

            executor.invoke({})


def test_subprocess_failure():

    process = subprocess.CompletedProcess(
        args=[],
        returncode=1,
        stdout=""
    )

    executor = ReliableWorkflowExecutor()

    with patch(
        "src.reliability.workflow_executor.subprocess.run",
        return_value=process
    ):

        with pytest.raises(
            PermanentExecutionError
        ):

            executor.invoke({})