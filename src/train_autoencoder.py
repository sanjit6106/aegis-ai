import copy
import json
import time
import joblib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

from src.ingestion.smd_loader import SMDLoader
from src.detection.autoencoder import (
    Autoencoder,
    reconstruction_scores
)
from src.evaluation.metrics import evaluate_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/smd"
REPORT_DIR = ROOT / "reports/metrics"

SEED = 42
EPOCHS = 50
BATCH_SIZE = 256
PATIENCE = 7


def main():

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print("\nAEGIS AI - AUTOENCODER TRAINING")
    print("Device:", device)

    train, test, labels = SMDLoader().load()

    split = int(len(train) * 0.8)

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.joblib"
    )

    X_train = preprocessor.transform(
        train.iloc[:split]
    ).astype(np.float32)

    X_calibration = preprocessor.transform(
        train.iloc[split:]
    ).astype(np.float32)

    X_test = preprocessor.transform(
        test
    ).astype(np.float32)

    # Separate validation subset for early stopping
    validation_split = int(len(X_train) * 0.9)

    X_fit = X_train[:validation_split]
    X_val = X_train[validation_split:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_fit)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    model = Autoencoder(
        input_dim=X_train.shape[1],
        latent_dim=8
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

    start_time = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for (batch,) in train_loader:

            batch = batch.to(device)

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch)

        train_loss = total_loss / len(X_fit)

        validation_loss = float(
            reconstruction_scores(
                model, X_val, device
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

    model.load_state_dict(best_state)

    calibration_scores = reconstruction_scores(
        model,
        X_calibration,
        device
    )

    threshold = float(
        np.quantile(calibration_scores, 0.99)
    )

    training_time = time.perf_counter() - start_time

    start_time = time.perf_counter()

    test_scores = reconstruction_scores(
        model,
        X_test,
        device
    )

    inference_time = time.perf_counter() - start_time

    predictions = (
        test_scores > threshold
    ).astype(int)

    metrics = evaluate_model(
        labels,
        predictions,
        test_scores
    )

    metrics["threshold"] = threshold

    metrics["training_time_seconds"] = round(
        training_time, 4
    )

    metrics["inference_time_seconds"] = round(
        inference_time, 4
    )

    metrics["epochs_trained"] = len(history)

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "input_dim": X_train.shape[1],
        "latent_dim": 8,
        "threshold": threshold
    }, MODEL_DIR / "autoencoder.pt")

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "autoencoder_history.csv",
        index=False
    )

    pd.DataFrame({
        "time_step": np.arange(len(test)),
        "actual_anomaly": labels,
        "autoencoder_score": test_scores,
        "autoencoder_prediction": predictions
    }).to_csv(
        REPORT_DIR / "autoencoder_predictions.csv",
        index=False
    )

    with open(
        REPORT_DIR / "autoencoder_results.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\n========== AUTOENCODER RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nAutoencoder training completed.")


if __name__ == "__main__":
    main()
