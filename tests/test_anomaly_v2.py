import numpy as np
import pytest

from src.anomaly_v2.preprocessing import (
    RobustPreprocessor
)

from src.anomaly_v2.detectors import (
    RobustZScoreDetector,
    IsolationForestV2
)

from src.anomaly_v2.calibration import (
    ScoreCalibrator,
    persistence_filter
)

from src.anomaly_v2.metrics import (
    find_events,
    evaluate_anomalies
)


def test_constant_metrics():

    X = np.zeros((100, 38))

    preprocessor = RobustPreprocessor()

    result = preprocessor.fit_transform(X)

    assert np.isfinite(result).all()

    assert np.all(result == 0)


def test_preprocessor_feature_mismatch():

    preprocessor = RobustPreprocessor()

    preprocessor.fit(
        np.zeros((100, 38))
    )

    with pytest.raises(ValueError):

        preprocessor.transform(
            np.zeros((10, 20))
        )


def test_robust_zscore():

    detector = RobustZScoreDetector(
        top_k=2
    )

    X = np.array([

        [0, 0, 0],

        [0, 5, 10]
    ])

    scores = detector.score(X)

    assert scores[0] == 0

    assert scores[1] == 7.5


def test_isolation_forest():

    rng = np.random.default_rng(42)

    normal = rng.normal(
        size=(500, 4)
    )

    detector = IsolationForestV2(
        n_estimators=30
    )

    detector.fit(normal)

    abnormal = np.full(
        (10, 4),
        20.0
    )

    assert (
        detector.score(abnormal).mean()
        > detector.score(normal).mean()
    )


def test_score_calibration():

    calibrator = ScoreCalibrator()

    calibrator.fit(
        [1, 2, 3, 4, 5]
    )

    scores = calibrator.transform(
        [0, 3, 10]
    )

    np.testing.assert_allclose(

        scores,

        [0, 0.4, 1]
    )


def test_constant_score_calibration():

    calibrator = ScoreCalibrator()

    calibrator.fit(
        np.ones(100)
    )

    scores = calibrator.transform(
        [1, 2]
    )

    np.testing.assert_array_equal(

        scores,

        [0, 1]
    )


def test_persistence_filter():

    predictions = [
        0, 1, 0, 1, 1, 1, 1, 0
    ]

    result = persistence_filter(
        predictions,
        minimum=3
    )

    np.testing.assert_array_equal(

        result,

        [0, 0, 0, 0, 0, 1, 1, 0]
    )


def test_persistence_no_future_leakage():

    original = [
        0, 1, 1, 1, 0, 0
    ]

    modified = [
        0, 1, 1, 1, 1, 1
    ]

    first = persistence_filter(original)

    second = persistence_filter(modified)

    np.testing.assert_array_equal(

        first[:4],

        second[:4]
    )


def test_find_events():

    events = find_events(
        [1, 1, 0, 1, 0, 1, 1]
    )

    assert events == [
        (0, 1),
        (3, 3),
        (5, 6)
    ]


def test_detection_delay():

    labels = np.array([
        0, 1, 1, 1, 0
    ])

    predictions = np.array([
        0, 0, 1, 1, 0
    ])

    result = evaluate_anomalies(

        labels,

        predictions,

        predictions.astype(float)
    )

    assert result["event_recall"] == 1.0

    assert result["mean_detection_delay"] == 1


def test_single_class_evaluation():

    labels = np.zeros(
        10,
        dtype=int
    )

    result = evaluate_anomalies(

        labels,

        labels,

        labels.astype(float)
    )

    assert result["roc_auc"] is None

    assert result["event_recall"] is None

    assert result["false_positive_rate"] == 0
