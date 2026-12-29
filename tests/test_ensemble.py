import numpy as np
import pytest

from src.anomaly_v2.ensemble import (

    WeightedEnsemble,

    generate_candidates
)

from src.anomaly_v2.alert_policy import AlertPolicy

from src.anomaly_v2.optimize_ensemble import (

    fast_metrics,

    macro_average,

    unpack_configuration
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)


def test_weighted_fusion():

    ensemble = WeightedEnsemble({

        "isolation_forest": 0.6,

        "lstm": 0.4
    })

    scores = ensemble.score({

        "isolation_forest": [0.8, 1.0],

        "lstm": [0.3, 0.5]
    })

    np.testing.assert_allclose(

        scores,

        [0.6, 0.8]
    )


def test_weight_normalization():

    ensemble = WeightedEnsemble({

        "isolation_forest": 6,

        "lstm": 4
    })

    assert ensemble.weights[
        "isolation_forest"
    ] == pytest.approx(0.6)


def test_invalid_weights():

    with pytest.raises(ValueError):

        WeightedEnsemble({

            "isolation_forest": -1,

            "lstm": 2
        })


def test_missing_detector():

    ensemble = WeightedEnsemble({

        "isolation_forest": 1
    })

    with pytest.raises(ValueError):

        ensemble.score({})


def test_invalid_score_range():

    ensemble = WeightedEnsemble({

        "isolation_forest": 1
    })

    with pytest.raises(ValueError):

        ensemble.score({

            "isolation_forest": [0.5, 1.5]
        })


def test_candidate_generation():

    candidates = generate_candidates()

    assert len(candidates) == 43

    for weights in candidates.values():

        assert sum(

            weights.values()

        ) == pytest.approx(1.0)


def test_persistent_alert():

    policy = AlertPolicy(

        threshold=0.9,

        persistence=3
    )

    predictions = policy.apply([

        0.1, 0.95, 0.95, 0.95, 0.1
    ])

    np.testing.assert_array_equal(

        predictions,

        [0, 0, 0, 1, 0]
    )


def test_severe_alert():

    policy = AlertPolicy(

        threshold=0.9,

        persistence=3,

        severe_threshold=0.99
    )

    predictions = policy.apply([

        0.1, 0.995, 0.1
    ])

    np.testing.assert_array_equal(

        predictions,

        [0, 1, 0]
    )


def test_streaming_batch_parity():

    scores = np.random.default_rng(42).uniform(

        0.8,

        1.0,

        size=1000
    )

    batch_policy = AlertPolicy(

        threshold=0.9,

        persistence=3,

        severe_threshold=0.99
    )

    stream_policy = AlertPolicy(

        threshold=0.9,

        persistence=3,

        severe_threshold=0.99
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


def test_no_future_leakage():

    policy = AlertPolicy(

        threshold=0.9,

        persistence=3
    )

    original = policy.apply([

        0.1, 0.95, 0.95, 0.95, 0.1
    ])

    modified = policy.apply([

        0.1, 0.95, 0.95, 0.95, 1.0
    ])

    np.testing.assert_array_equal(

        original[:4],

        modified[:4]
    )


def test_fast_metrics_parity():

    labels = np.array([

        0, 0, 1, 1, 0, 1
    ])

    predictions = np.array([

        0, 1, 1, 0, 0, 1
    ])

    fast = fast_metrics(

        labels,

        predictions
    )

    detailed = evaluate_anomalies(

        labels,

        predictions,

        predictions.astype(float)
    )

    for key in fast:

        assert fast[key] == pytest.approx(

            detailed[key]
        )


def test_macro_average():

    result = macro_average([

        {"f1_score": 0.2},

        {"f1_score": 0.8}
    ])

    assert result["f1_score"] == pytest.approx(

        0.5
    )


def test_unpack_disabled_severity():

    row = {

        "weights": '{"isolation_forest": 1}',

        "threshold": 0.99,

        "persistence": 3,

        "severe_threshold": np.nan
    }

    config = unpack_configuration(row)

    assert config["severe_threshold"] is None


def test_policy_reset():

    policy = AlertPolicy(

        threshold=0.9,

        persistence=2
    )

    assert policy.update(0.95) == 0

    assert policy.update(0.95) == 1

    policy.reset()

    assert policy.update(0.95) == 0
