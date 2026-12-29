import pytest

from src.inference.buffer import TelemetryBuffer

from src.inference.incident_manager import (
    IncidentManager
)


def make_result(step, alert=True):

    return {
        "machine": "machine-1-1",
        "time_step": step,
        "is_anomaly": alert,
        "incident_warning": False,
        "risk_score": 0.7 if alert else 0.1,
        "anomaly_score": 0.8 if alert else 0.2
    }


def test_buffer_capacity():

    buffer = TelemetryBuffer(
        ["metric_1", "metric_2"],
        max_size=3
    )

    for step in range(5):

        buffer.append(step, [1, 2])

    assert len(buffer) == 3

    assert list(
        buffer.dataframe().index
    ) == [2, 3, 4]


def test_invalid_features():

    buffer = TelemetryBuffer(
        ["metric_1", "metric_2"]
    )

    with pytest.raises(ValueError):

        buffer.append(0, [1])


def test_missing_time_step():

    buffer = TelemetryBuffer(
        ["metric_1"]
    )

    buffer.append(0, [1])

    with pytest.raises(ValueError):

        buffer.append(2, [1])


def test_incident_persistence():

    manager = IncidentManager(
        persistence=3
    )

    assert manager.process(
        make_result(0)
    ) == []

    assert manager.process(
        make_result(1)
    ) == []

    events = manager.process(
        make_result(2)
    )

    assert len(events) == 1

    assert events[0]["event_type"] == (
        "incident_opened"
    )


def test_incident_deduplication():

    manager = IncidentManager(
        persistence=1
    )

    manager.process(make_result(0))

    for step in range(1, 10):

        manager.process(
            make_result(step)
        )

    assert manager.incidents_created == 1


def test_incident_recovery():

    manager = IncidentManager(
        persistence=1,
        recovery_steps=2
    )

    manager.process(make_result(0))

    manager.process(
        make_result(1, False)
    )

    events = manager.process(
        make_result(2, False)
    )

    assert events[0]["event_type"] == (
        "incident_closed"
    )

    assert manager.active_incident is None


def test_incident_cooldown():

    manager = IncidentManager(
        persistence=1,
        recovery_steps=1,
        cooldown_steps=5
    )

    manager.process(make_result(0))

    manager.process(
        make_result(1, False)
    )

    assert manager.process(
        make_result(2)
    ) == []

    events = manager.process(
        make_result(6)
    )

    assert events[0]["event_type"] == (
        "incident_opened"
    )


def test_automatic_remediation_disabled():

    manager = IncidentManager(
        persistence=1
    )

    events = manager.process(
        make_result(0)
    )

    incident = events[0]["incident"]

    assert incident[
        "automatic_remediation_allowed"
    ] is False

    assert incident[
        "human_approval_required"
    ] is True
