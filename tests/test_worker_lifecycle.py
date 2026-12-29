import pytest

from src.reliability.lifecycle import (
    WorkerState,
    InvestigationState,
    TERMINAL_INVESTIGATION_STATES
)

from src.reliability.cancellation import (
    CancellationToken,
    InvestigationCancelled
)


def test_worker_state():

    assert WorkerState.RUNNING.value == "running"


def test_terminal_investigation_states():

    assert InvestigationState.CANCELLED in (
        TERMINAL_INVESTIGATION_STATES
    )

    assert InvestigationState.FAILED in (
        TERMINAL_INVESTIGATION_STATES
    )


def test_non_terminal_investigation_states():

    assert InvestigationState.QUEUED not in (
        TERMINAL_INVESTIGATION_STATES
    )

    assert InvestigationState.INVESTIGATING not in (
        TERMINAL_INVESTIGATION_STATES
    )


def test_cancellation_initial_state():

    token = CancellationToken()

    assert token.cancelled is False


def test_cancellation():

    token = CancellationToken()

    token.cancel()

    assert token.cancelled is True


def test_cancellation_exception():

    token = CancellationToken()

    token.cancel()

    with pytest.raises(InvestigationCancelled):

        token.raise_if_cancelled()


def test_active_token():

    token = CancellationToken()

    token.raise_if_cancelled()


def test_cancellation_wait():

    token = CancellationToken()

    token.cancel()

    assert token.wait(timeout=0.1) is True


def test_cancellation_wait_timeout():

    token = CancellationToken()

    assert token.wait(timeout=0.01) is False