import numpy as np
import pandas as pd

from src.optimization.features import (
    MachineIndependentFeatures
)

from src.optimization.build_dataset import (
    build_target
)

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES,
    TEST_MACHINES
)


def sample_data():

    rng = np.random.default_rng(42)

    reference = pd.DataFrame(
        rng.normal(size=(200, 38))
    )

    observations = pd.DataFrame(
        rng.normal(size=(150, 38))
    )

    return reference, observations


def test_machine_splits():

    train = set(TRAIN_MACHINES)
    validation = set(VALIDATION_MACHINES)
    test = set(TEST_MACHINES)

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)

    assert len(
        train | validation | test
    ) == 28


def test_feature_count():

    reference, observations = sample_data()

    extractor = MachineIndependentFeatures()

    features = extractor.transform(
        reference,
        observations
    )

    assert features.shape[1] == 255

    assert not features.isna().any().any()

    assert np.isfinite(
        features.to_numpy()
    ).all()


def test_no_future_leakage():

    reference, observations = sample_data()

    extractor = MachineIndependentFeatures()

    original = extractor.transform(
        reference,
        observations
    )

    modified = observations.copy()

    modified.iloc[100:] = 999

    changed = extractor.transform(
        reference,
        modified
    )

    pd.testing.assert_frame_equal(
        original.loc[:99],
        changed.loc[:99]
    )


def test_streaming_feature_parity():

    reference, observations = sample_data()

    extractor = MachineIndependentFeatures()

    full = extractor.transform(
        reference,
        observations
    )

    recent = extractor.transform(
        reference,
        observations.iloc[-120:]
    )

    np.testing.assert_allclose(
        full.iloc[-1].to_numpy(),
        recent.iloc[-1].to_numpy(),
        rtol=1e-5,
        atol=1e-6
    )


def test_incident_target():

    labels = np.zeros(
        100,
        dtype=int
    )

    labels[50:60] = 1

    target, onsets = build_target(
        labels,
        horizon=10
    )

    assert onsets.tolist() == [50]

    assert target[40:50].sum() == 10

    assert target[:40].sum() == 0

    assert target[50:].sum() == 0


def test_constant_metrics():

    reference = pd.DataFrame(
        np.zeros((200, 38))
    )

    observations = pd.DataFrame(
        np.zeros((150, 38))
    )

    extractor = MachineIndependentFeatures()

    features = extractor.transform(
        reference,
        observations
    )

    assert np.isfinite(
        features.to_numpy()
    ).all()


def test_machine_independent_features():

    reference, observations = sample_data()

    extractor = MachineIndependentFeatures()

    original = extractor.transform(
        reference,
        observations
    )

    reordered = extractor.transform(
        reference.iloc[:, ::-1],
        observations.iloc[:, ::-1]
    )

    np.testing.assert_allclose(
        original.to_numpy(),
        reordered.to_numpy(),
        rtol=1e-5,
        atol=1e-6
    )
