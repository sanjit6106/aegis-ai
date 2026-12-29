import hashlib

import numpy as np
import pytest

from src.anomaly_v2.frozen_config import sha256_file

from src.anomaly_v2.heldout_metrics import (
    macro_metrics,
    micro_metrics
)

from src.anomaly_v2.deployment_gate import (
    evaluate_deployment
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)

from src.anomaly_v2.alert_policy import AlertPolicy


def test_file_hash(tmp_path):

    path = tmp_path / "config.json"

    path.write_bytes(b"test")

    expected = hashlib.sha256(b"test").hexdigest()

    assert sha256_file(path) == expected


def test_modified_file_hash(tmp_path):

    path = tmp_path / "config.json"

    path.write_text("original")

    original = sha256_file(path)

    path.write_text("modified")

    assert sha256_file(path) != original


def test_macro_metrics():

    rows = [

        {"machine": "a", "recall": 0.2},

        {"machine": "b", "recall": 0.8}
    ]

    result = macro_metrics(rows)

    assert result["recall"] == pytest.approx(0.5)


def test_macro_missing_values():

    rows = [

        {"machine": "a", "roc_auc": None},

        {"machine": "b", "roc_auc": 0.9}
    ]

    result = macro_metrics(rows)

    assert result["roc_auc"] == pytest.approx(0.9)


def test_micro_metrics():

    labels = np.array([0, 1, 1, 0, 1, 0])

    predictions = np.array([0, 1, 0, 1, 1, 0])

    scores = np.array([0.1, 0.9, 0.4, 0.8, 0.9, 0.1])

    rows = [

        evaluate_anomalies(

            labels[:3],

            predictions[:3],

            scores[:3]
        ),

        evaluate_anomalies(

            labels[3:],

            predictions[3:],

            scores[3:]
        )
    ]

    result = micro_metrics(

        rows,

        labels,

        scores
    )

    assert result["true_positives"] == 2

    assert result["false_positives"] == 1

    assert result["false_negatives"] == 1

    assert result["true_negatives"] == 2

    assert result["observations"] == 6

    assert result["precision"] == pytest.approx(2 / 3)

    assert result["recall"] == pytest.approx(2 / 3)


def test_machine_event_boundaries():

    rows = [

        evaluate_anomalies(

            np.array([0, 1]),

            np.array([0, 1]),

            np.array([0.1, 0.9])
        ),

        evaluate_anomalies(

            np.array([1, 0]),

            np.array([1, 0]),

            np.array([0.9, 0.1])
        )
    ]

    result = micro_metrics(

        rows,

        [0, 1, 1, 0],

        [0.1, 0.9, 0.9, 0.1]
    )

    assert result["actual_events"] == 2

    assert result["detected_events"] == 2


def good_metrics():

    return {

        "precision": 0.90,

        "recall": 0.85,

        "f1_score": 0.87,

        "roc_auc": 0.92,

        "event_recall": 0.90,

        "false_positive_rate": 0.01
    }


def test_acceptance_pass():

    result = evaluate_deployment(

        good_metrics(),

        good_metrics(),

        {"p95_ms": 20}
    )

    assert result["criteria_passed"] == 10

    assert result["benchmark_accepted"] is True

    assert result["deployment_approved"] is False


def test_acceptance_fail():

    metrics = good_metrics()

    metrics["recall"] = 0.1

    result = evaluate_deployment(

        metrics,

        metrics,

        {"p95_ms": 20}
    )

    assert result["benchmark_accepted"] is False

    assert result["recommendation"] == "experimental_only"


def test_latency_gate():

    result = evaluate_deployment(

        good_metrics(),

        good_metrics(),

        {"p95_ms": 150}
    )

    assert result["checks"]["p95_latency_ms"]["passed"] is False


def test_missing_roc_auc():

    metrics = good_metrics()

    metrics["roc_auc"] = None

    result = evaluate_deployment(

        metrics,

        good_metrics(),

        {"p95_ms": 20}
    )

    assert result["checks"]["macro_roc_auc"]["passed"] is False


def test_frozen_policy_batch_stream_parity():

    scores = np.array([

        0.90, 0.99, 0.99, 0.99,

        0.80, 1.0, 0.80
    ])

    batch_policy = AlertPolicy(

        threshold=0.99,

        persistence=3,

        severe_threshold=1.0
    )

    stream_policy = AlertPolicy(

        threshold=0.99,

        persistence=3,

        severe_threshold=1.0
    )

    batch = batch_policy.apply(scores)

    stream = [

        stream_policy.update(score)

        for score in scores
    ]

    np.testing.assert_array_equal(

        batch,

        stream
    )
