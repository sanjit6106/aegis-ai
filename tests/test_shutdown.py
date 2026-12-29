from unittest.mock import Mock

import pytest

from src.reliability.shutdown import (
    ShutdownConfig,
    ShutdownController
)


def make_controller():

    return ShutdownController(
        ShutdownConfig(
            drain_timeout=10,
            cancellation_timeout=2
        )
    )


def test_invalid_drain_timeout():

    with pytest.raises(ValueError):

        ShutdownConfig(drain_timeout=0)


def test_invalid_cancellation_timeout():

    with pytest.raises(ValueError):

        ShutdownConfig(
            cancellation_timeout=-1
        )


def test_no_worker():

    result = make_controller().shutdown(
        None,
        "completed"
    )

    assert result["shutdown_successful"]

    assert not result["recovery_required"]


def test_normal_completion():

    worker = Mock()

    worker.shutdown.return_value = True

    result = make_controller().shutdown(
        worker,
        "completed"
    )

    worker.shutdown.assert_called_once_with(
        drain=True,
        timeout=10
    )

    assert result["shutdown_mode"] == "drain"


def test_interrupted_execution():

    worker = Mock()

    worker.shutdown.return_value = True

    result = make_controller().shutdown(
        worker,
        "interrupted"
    )

    worker.shutdown.assert_called_once_with(
        drain=False,
        timeout=2
    )

    assert result["shutdown_mode"] == "cancel"


def test_failed_execution():

    worker = Mock()

    worker.shutdown.return_value = True

    result = make_controller().shutdown(
        worker,
        "failed"
    )

    assert result["shutdown_mode"] == "cancel"


def test_drain_timeout():

    worker = Mock()

    worker.shutdown.side_effect = [
        False,
        True
    ]

    result = make_controller().shutdown(
        worker,
        "completed"
    )

    assert worker.shutdown.call_count == 2

    assert result["shutdown_successful"]

    assert result["shutdown_mode"] == (
        "forced_cancellation"
    )


def test_shutdown_failure():

    worker = Mock()

    worker.shutdown.return_value = False

    result = make_controller().shutdown(
        worker,
        "completed"
    )

    assert not result["shutdown_successful"]

    assert result["recovery_required"]


def test_keyboard_interrupt_during_drain():

    worker = Mock()

    worker.shutdown.side_effect = [
        KeyboardInterrupt(),
        True
    ]

    result = make_controller().shutdown(
        worker,
        "completed"
    )

    assert result["shutdown_successful"]

    assert result["interrupted"]

    assert result["shutdown_mode"] == (
        "forced_cancellation"
    )


def test_repeated_keyboard_interrupt():

    worker = Mock()

    worker.shutdown.side_effect = (
        KeyboardInterrupt()
    )

    result = make_controller().shutdown(
        worker,
        "completed"
    )

    assert not result["shutdown_successful"]

    assert result["interrupted"]

    assert result["recovery_required"]


def test_environment_configuration(monkeypatch):

    monkeypatch.setenv(
        "AEGIS_DRAIN_TIMEOUT",
        "300"
    )

    monkeypatch.setenv(
        "AEGIS_CANCELLATION_TIMEOUT",
        "20"
    )

    config = ShutdownConfig.from_env()

    assert config.drain_timeout == 300

    assert config.cancellation_timeout == 20