import numpy as np
import pandas as pd
import pytest

from src.inference.incident_manager_v2 import (
    IncidentManagerV2
)

from src.explainability.ensemble_explainer import (
    EnsembleExplainer
)

from src.rca.ranker_v2 import RootCauseRankerV2


def observation(
    step,
    anomaly=False,
    warning=False,
    score=0.5
):

    return {
        "machine": "machine-1-8",
        "time_step": step,
        "is_anomaly": anomaly,
        "incident_warning": warning,
        "anomaly_score": score
    }


def test_prediction_warning_ignored():

    manager = IncidentManagerV2()

    events = manager.process(
        observation(0, warning=True)
    )

    assert events == []

    assert manager.incidents_created == 0


def test_immediate_incident_opening():

    manager = IncidentManagerV2()

    events = manager.process(
        observation(
            0,
            anomaly=True,
            score=0.999
        )
    )

    assert len(events) == 1

    assert events[0]["event"] == "incident_opened"

    assert manager.incidents_created == 1


def test_no_duplicate_incident():

    manager = IncidentManagerV2()

    first = manager.process(
        observation(0, anomaly=True)
    )

    second = manager.process(
        observation(1, anomaly=True)
    )

    assert manager.incidents_created == 1

    assert second[0]["event"] == "incident_updated"

    assert (
        first[0]["incident"]["incident_id"]
        == second[0]["incident"]["incident_id"]
    )


def test_incident_recovery():

    manager = IncidentManagerV2(
        recovery_steps=5
    )

    manager.process(
        observation(0, anomaly=True)
    )

    for step in range(1, 5):

        assert manager.process(
            observation(step)
        ) == []

    events = manager.process(
        observation(5)
    )

    assert events[0]["event"] == "incident_closed"

    assert manager.active_incident is None

    assert manager.incidents_closed == 1


def test_recovery_reset():

    manager = IncidentManagerV2(
        recovery_steps=2
    )

    manager.process(
        observation(0, anomaly=True)
    )

    manager.process(
        observation(1)
    )

    manager.process(
        observation(2, anomaly=True)
    )

    assert manager.process(
        observation(3)
    ) == []

    events = manager.process(
        observation(4)
    )

    assert events[0]["event"] == "incident_closed"


def test_new_incident_after_recovery():

    manager = IncidentManagerV2(
        recovery_steps=1
    )

    first = manager.process(
        observation(0, anomaly=True)
    )

    manager.process(
        observation(1)
    )

    second = manager.process(
        observation(2, anomaly=True)
    )

    assert manager.incidents_created == 2

    assert (
        first[0]["incident"]["incident_id"]
        != second[0]["incident"]["incident_id"]
    )


def test_non_consecutive_steps():

    manager = IncidentManagerV2()

    manager.process(observation(0))

    with pytest.raises(ValueError):

        manager.process(observation(2))


def test_safety_flags():

    manager = IncidentManagerV2()

    events = manager.process(
        observation(0, anomaly=True)
    )

    incident = events[0]["incident"]

    assert incident["human_approval_required"] is True

    assert incident["deployment_approved"] is False

    assert incident["automatic_remediation_allowed"] is False


def test_residual_contributions():

    rows = EnsembleExplainer.residual_rows(
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0]),
        ["metric_1", "metric_2"]
    )

    assert rows[0]["metric"] == "metric_2"

    assert rows[0][
        "contribution_percent"
    ] == pytest.approx(80.0)

    assert sum(
        row["contribution_percent"]
        for row in rows
    ) == pytest.approx(100.0)


def test_zero_residual():

    rows = EnsembleExplainer.residual_rows(
        np.array([1.0]),
        np.array([1.0]),
        ["metric_1"]
    )

    assert rows[0]["contribution_percent"] == 0.0


def test_ranker_normalization():

    result = RootCauseRankerV2.normalize({
        "metric_1": 2.0,
        "metric_2": 4.0
    })

    assert result["metric_1"] == 0.5

    assert result["metric_2"] == 1.0


def test_ranker_zero_evidence():

    result = RootCauseRankerV2.normalize({
        "metric_1": 0.0
    })

    assert result["metric_1"] == 0.0


def test_ranker_v2():

    deviations = pd.DataFrame([
        {
            "metric": "metric_1",
            "deviation_score": 10.0
        },
        {
            "metric": "metric_2",
            "deviation_score": 1.0
        }
    ])

    temporal = [
        {
            "metric": "metric_1",
            "abnormal_observations": 10,
            "persistent_deviation": True
        }
    ]

    explanation = {
        "reconstruction_residuals": [
            {
                "metric": "metric_1",
                "squared_error": 5.0
            },
            {
                "metric": "metric_2",
                "squared_error": 1.0
            }
        ],
        "forecasting_residuals": [
            {
                "metric": "metric_1",
                "squared_error": 4.0
            },
            {
                "metric": "metric_2",
                "squared_error": 1.0
            }
        ]
    }

    ranking = RootCauseRankerV2().rank(
        deviations,
        temporal,
        explanation
    )

    assert ranking[0]["metric"] == "metric_1"

    assert ranking[0]["rank"] == 1

    assert ranking[0][
        "hypothesis_score"
    ] == pytest.approx(100.0)

    assert ranking[0][
        "diagnostic_status"
    ] == "unverified_hypothesis"
