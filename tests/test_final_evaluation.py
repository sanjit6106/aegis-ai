import numpy as np
import pandas as pd

from src.optimization.acceptance import (
    evaluate_acceptance
)

from src.optimization.evaluate_final import (
    calculate_metrics,
    file_hash
)


def valid_metrics():

    return {
        "precision": 0.30,
        "recall": 0.50,
        "roc_auc": 0.80,
        "event_recall": 0.60,
        "mean_lead_time": 5,
        "false_alerts_per_1000": 8
    }


def test_acceptance_pass():

    result = evaluate_acceptance(
        valid_metrics()
    )

    assert result["criteria_passed"] == 6

    assert result["benchmark_accepted"]

    assert not result["deployment_approved"]


def test_acceptance_reject():

    metrics = valid_metrics()

    metrics["recall"] = 0.05

    result = evaluate_acceptance(metrics)

    assert not result["benchmark_accepted"]

    assert result["criteria_passed"] == 5


def test_missing_lead_time():

    metrics = valid_metrics()

    metrics["mean_lead_time"] = None

    result = evaluate_acceptance(metrics)

    assert not result["checks"][
        "mean_lead_time"
    ]["passed"]


def test_false_alert_budget():

    metrics = valid_metrics()

    metrics["false_alerts_per_1000"] = 11

    result = evaluate_acceptance(metrics)

    assert not result["benchmark_accepted"]


def test_file_integrity(tmp_path):

    path = tmp_path / "model.bin"

    path.write_bytes(b"model-version-one")

    original = file_hash(path)

    assert original == file_hash(path)

    path.write_bytes(b"model-version-two")

    assert original != file_hash(path)


def test_single_class_machine():

    frame = pd.DataFrame({

        "machine": ["machine-test"] * 10,

        "time_step": np.arange(10),

        "target": np.zeros(10, dtype=int),

        "score": np.zeros(10),

        "prediction": np.zeros(
            10,
            dtype=int
        )
    })

    result = calculate_metrics(
        frame,
        {},
        horizon=10
    )

    assert result["roc_auc"] is None

    assert result["false_positives"] == 0

    assert result["accuracy"] == 1.0


def test_false_alert_rate():

    frame = pd.DataFrame({

        "machine": ["machine-test"] * 4,

        "time_step": [0, 1, 2, 3],

        "target": [0, 0, 1, 1],

        "score": [0.8, 0.1, 0.9, 0.2],

        "prediction": [1, 0, 1, 0]
    })

    result = calculate_metrics(
        frame,
        {"machine-test": [4]},
        horizon=2
    )

    assert result["false_positives"] == 1

    assert result["false_alerts_per_1000"] == 250
