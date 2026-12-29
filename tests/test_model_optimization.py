import numpy as np
import pandas as pd
import pytest

from src.optimization.threshold import (
    optimize_threshold
)

from src.optimization.event_metrics import (
    evaluate_events
)


def test_perfect_threshold():

    y = np.array([0, 0, 1, 1])

    scores = np.array([
        0.1, 0.2, 0.8, 0.9
    ])

    result = optimize_threshold(
        y,
        scores
    )

    assert result["f1_score"] == 1.0

    assert result[
        "false_alerts_per_1000"
    ] == 0.0


def test_false_alert_constraint():

    y = np.array([0, 1, 0, 1])

    scores = np.array([
        0.9, 0.8, 0.7, 0.6
    ])

    result = optimize_threshold(
        y,
        scores,
        max_false_alerts=0
    )

    assert result[
        "useful_threshold_found"
    ] is False

    assert not (
        scores >= result["threshold"]
    ).any()


def test_threshold_length_mismatch():

    with pytest.raises(ValueError):

        optimize_threshold(
            [0, 1],
            [0.1]
        )


def test_single_class_rejected():

    with pytest.raises(ValueError):

        optimize_threshold(
            [0, 0],
            [0.1, 0.2]
        )


def test_event_recall():

    metadata = pd.DataFrame({

        "machine": ["machine-1-1"] * 40,

        "time_step": np.arange(40),

        "target": np.zeros(40)
    })

    predictions = np.zeros(40)

    predictions[15] = 1

    result = evaluate_events(

        metadata,

        predictions,

        {"machine-1-1": [20, 35]},

        horizon=10
    )

    assert result["eligible_incidents"] == 2

    assert result["predicted_incidents"] == 1

    assert result["event_recall"] == 0.5

    assert result["mean_lead_time"] == 5


def test_alert_episode_deduplication():

    metadata = pd.DataFrame({

        "machine": ["machine-1-1"] * 30,

        "time_step": np.arange(30),

        "target": np.zeros(30)
    })

    predictions = np.zeros(30)

    predictions[2:5] = 1
    predictions[15:18] = 1

    result = evaluate_events(

        metadata,

        predictions,

        {"machine-1-1": [20]},

        horizon=10
    )

    assert result["alert_episodes"] == 2

    assert result["matched_alert_episodes"] == 1

    assert result["false_alert_episodes"] == 1

    assert result["episode_precision"] == 0.5


def test_no_alerts():

    metadata = pd.DataFrame({

        "machine": ["machine-1-1"] * 30,

        "time_step": np.arange(30),

        "target": np.zeros(30)
    })

    result = evaluate_events(

        metadata,

        np.zeros(30),

        {"machine-1-1": [20]},

        horizon=10
    )

    assert result["event_recall"] == 0

    assert result["alert_episodes"] == 0

    assert result["mean_lead_time"] is None
