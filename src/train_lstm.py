import copy
import json
import time
import joblib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from src.ingestion.smd_loader import SMDLoader
from src.preprocessing.pipeline import TelemetryPreprocessor
from src.features.sequences import SequenceDataset
from src.detection.lstm import (
    LSTMForecaster,
    forecast_scores
)
from src.evaluation.metrics import evaluate_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/lstm"
REPORT_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
SEQUENCE_LENGTH = 30
BATCH_SIZE = 128
EPOCHS = 30
PATIENCE = 5


def make_loader(data, shuffle=False):

    dataset = SequenceDataset(
        data,
        sequence_length=SEQUENCE_LENGTH
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


def main():

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("\nAEGIS AI - LSTM FORECASTING")
    print("Device:", device)

    train, test, labels = SMDLoader().load()

    fit_end = int(len(train) * 0.72)
    val_end = int(len(train) * 0.80)

    preprocessor = TelemetryPreprocessor()

    X_fit = preprocessor.fit_transform(
        train.iloc[:fit_end]
    ).astype(np.float32)

    X_val = preprocessor.transform(
        train.iloc[
            fit_end - SEQUENCE_LENGTH:val_end
        ]
    ).astype(np.float32)

    X_calibration = preprocessor.transform(
        train.iloc[
            val_end - SEQUENCE_LENGTH:
        ]
    ).astype(np.float32)

    X_test = preprocessor.transform(
        test
    ).astype(np.float32)

    train_loader = make_loader(
        X_fit, shuffle=True
    )

    val_loader = make_loader(X_val)

    calibration_loader = make_loader(
        X_calibration
    )

    test_loader = make_loader(X_test)

    print("\n========== DATA SUMMARY ==========")

    print("Training sequences:", len(train_loader.dataset))
    print("Validation sequences:", len(val_loader.dataset))
    print("Calibration sequences:", len(calibration_loader.dataset))
    print("Testing sequences:", len(test_loader.dataset))
    print("Input features:", X_fit.shape[1])

    model = LSTMForecaster(
        input_dim=X_fit.shape[1]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    start = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for sequences, targets in train_loader:

            sequences = sequences.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(sequences)

            loss = criterion(
                predictions,
                targets
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += (
                loss.item() * len(sequences)
            )

        train_loss = (
            total_loss / len(train_loader.dataset)
        )

        validation_loss = float(
            forecast_scores(
                model,
                val_loader,
                device
            ).mean()
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss
        })

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Validation: {validation_loss:.6f}"
        )

        if validation_loss < best_loss - 1e-6:

            best_loss = validation_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:

                print("Early stopping activated.")
                break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint")

    model.load_state_dict(best_state)

    calibration_scores = forecast_scores(
        model,
        calibration_loader,
        device
    )

    threshold = float(
        np.quantile(calibration_scores, 0.99)
    )

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    test_scores = forecast_scores(
        model,
        test_loader,
        device
    )

    inference_time = time.perf_counter() - start

    aligned_labels = labels[SEQUENCE_LENGTH:]

    predictions = (
        test_scores > threshold
    ).astype(int)

    metrics = evaluate_model(
        aligned_labels,
        predictions,
        test_scores
    )

    metrics["threshold"] = threshold
    metrics["epochs_trained"] = len(history)

    metrics["training_time_seconds"] = round(
        training_time, 4
    )

    metrics["inference_time_seconds"] = round(
        inference_time, 4
    )

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "input_dim": X_fit.shape[1],
        "hidden_dim": 64,
        "num_layers": 2,
        "sequence_length": SEQUENCE_LENGTH,
        "threshold": threshold
    }, MODEL_DIR / "lstm_forecaster.pt")

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "lstm_history.csv",
        index=False
    )

    pd.DataFrame({
        "time_step": np.arange(
            SEQUENCE_LENGTH,
            len(test)
        ),
        "actual_anomaly": aligned_labels,
        "lstm_score": test_scores,
        "lstm_prediction": predictions
    }).to_csv(
        REPORT_DIR / "lstm_predictions.csv",
        index=False
    )

    with open(
        REPORT_DIR / "lstm_results.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\n========== LSTM RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nLSTM training completed successfully.")


if __name__ == "__main__":
    main()
