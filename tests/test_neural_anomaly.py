import numpy as np
import pytest
import torch

from src.anomaly_v2.neural_models import (
    AutoencoderV2,
    LSTMDetectorV2
)

from src.anomaly_v2.datasets import (
    ReconstructionDataset,
    ForecastDataset
)

from src.anomaly_v2.trainer import (
    NeuralTrainer
)


def test_autoencoder_output_shape():

    model = AutoencoderV2(
        input_dim=38
    )

    X = torch.randn(16, 38)

    assert model(X).shape == (16, 38)


def test_lstm_output_shape():

    model = LSTMDetectorV2(
        input_dim=38
    )

    X = torch.randn(16, 30, 38)

    assert model(X).shape == (16, 38)


def test_reconstruction_dataset():

    data = np.random.randn(
        100, 38
    ).astype(np.float32)

    dataset = ReconstructionDataset(data)

    inputs, targets = dataset[0]

    assert len(dataset) == 100

    assert torch.equal(inputs, targets)


def test_forecast_dataset():

    data = np.arange(

        100 * 4,

        dtype=np.float32

    ).reshape(100, 4)

    dataset = ForecastDataset(

        data,

        sequence_length=30
    )

    sequence, target = dataset[0]

    assert len(dataset) == 70

    assert sequence.shape == (30, 4)

    assert target.shape == (4,)

    np.testing.assert_array_equal(

        sequence.numpy(),

        data[:30]
    )

    np.testing.assert_array_equal(

        target.numpy(),

        data[30]
    )


def test_insufficient_sequence_data():

    with pytest.raises(ValueError):

        ForecastDataset(

            np.zeros((10, 38)),

            sequence_length=30
        )


def test_forecast_no_future_leakage():

    data = np.zeros((100, 4))

    modified = data.copy()

    modified[31:] = 100

    first = ForecastDataset(data)

    second = ForecastDataset(modified)

    first_input, first_target = first[0]

    second_input, second_target = second[0]

    assert torch.equal(

        first_input,

        second_input
    )

    assert torch.equal(

        first_target,

        second_target
    )


def test_autoencoder_training():

    rng = np.random.default_rng(42)

    data = rng.normal(

        size=(128, 4)

    ).astype(np.float32)

    trainer = NeuralTrainer(

        model=AutoencoderV2(input_dim=4),

        device=torch.device("cpu"),

        epochs=2,

        batch_size=32
    )

    dataset = ReconstructionDataset(data)

    result = trainer.fit(

        dataset,

        dataset
    )

    assert result["best_epoch"] >= 1

    assert np.isfinite(

        result["best_validation_loss"]
    )

    scores = trainer.score(dataset)

    assert len(scores) == 128

    assert np.isfinite(scores).all()

    assert (scores >= 0).all()


def test_lstm_training():

    data = np.random.default_rng(42).normal(

        size=(80, 4)

    ).astype(np.float32)

    dataset = ForecastDataset(

        data,

        sequence_length=5
    )

    trainer = NeuralTrainer(

        model=LSTMDetectorV2(

            input_dim=4,

            hidden_dim=8
        ),

        device=torch.device("cpu"),

        epochs=1,

        batch_size=16
    )

    trainer.fit(

        dataset,

        dataset
    )

    scores = trainer.score(dataset)

    assert len(scores) == 75

    assert np.isfinite(scores).all()


def test_checkpoint_roundtrip(tmp_path):

    model = AutoencoderV2(

        input_dim=4
    )

    trainer = NeuralTrainer(

        model=model,

        device=torch.device("cpu")
    )

    path = tmp_path / "model.pt"

    trainer.save(

        path,

        {"model_type": "autoencoder"}
    )

    checkpoint = torch.load(

        path,

        map_location="cpu",

        weights_only=True
    )

    restored = AutoencoderV2(

        input_dim=4
    )

    restored.load_state_dict(

        checkpoint["model_state_dict"]
    )

    X = torch.randn(5, 4)

    torch.testing.assert_close(

        model(X),

        restored(X)
    )
