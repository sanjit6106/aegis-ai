import json
import time
import joblib

import numpy as np
import pandas as pd

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader
from src.features.temporal import TemporalFeatureExtractor
from src.preprocessing.pipeline import TelemetryPreprocessor
from src.detection.isolation_forest import IsolationForestDetector
from src.evaluation.metrics import evaluate_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/temporal"
REPORT_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\nAEGIS AI - TEMPORAL ANOMALY DETECTION")

    train, test, labels = SMDLoader().load()

    split = int(len(train) * 0.8)

    extractor = TemporalFeatureExtractor()

    print("\nExtracting temporal features...")

    train_features = extractor.transform(train)

    test_features = extractor.transform(test)

    fit_data = train_features.loc[
        train_features.index < split
    ]

    calibration_data = train_features.loc[
        train_features.index >= split
    ]

    aligned_labels = labels[
        test_features.index.to_numpy()
    ]

    print("\n========== FEATURE SUMMARY ==========")

    print("Original features:", train.shape[1])

    print(
        "Engineered features:",
        train_features.shape[1]
    )

    print("Training samples:", len(fit_data))

    print(
        "Calibration samples:",
        len(calibration_data)
    )

    print("Testing samples:", len(test_features))

    preprocessor = TelemetryPreprocessor()

    X_train = preprocessor.fit_transform(
        fit_data
    ).astype(np.float32)

    X_calibration = preprocessor.transform(
        calibration_data
    ).astype(np.float32)

    X_test = preprocessor.transform(
        test_features
    ).astype(np.float32)

    selected_features = (
        preprocessor.get_selected_features(
            fit_data.columns
        )
    )

    print(
        "Selected features:",
        len(selected_features)
    )

    model = IsolationForestDetector(
        n_estimators=300,
        quantile=0.99,
        random_state=42
    )

    print("\nTraining temporal Isolation Forest...")

    start = time.perf_counter()

    model.fit(X_train)
    model.calibrate(X_calibration)

    training_time = time.perf_counter() - start

    start = time.perf_counter()

    scores = model.score(X_test)

    inference_time = time.perf_counter() - start

    predictions = (
        scores > model.threshold
    ).astype(int)

    metrics = evaluate_model(
        aligned_labels,
        predictions,
        scores
    )

    metrics["threshold"] = float(
        model.threshold
    )

    metrics["selected_features"] = len(
        selected_features
    )

    metrics["training_time_seconds"] = round(
        training_time, 4
    )

    metrics["inference_time_seconds"] = round(
        inference_time, 4
    )

    print("\n========== TEMPORAL MODEL RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    joblib.dump(
        extractor,
        MODEL_DIR / "feature_extractor.joblib"
    )

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        model,
        MODEL_DIR / "temporal_isolation_forest.joblib"
    )

    with open(
        MODEL_DIR / "selected_features.json", "w"
    ) as file:

        json.dump(
            selected_features,
            file,
            indent=4
        )

    with open(
        REPORT_DIR / "temporal_results.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    pd.DataFrame({
        "time_step": test_features.index,
        "actual_anomaly": aligned_labels,
        "temporal_score": scores,
        "temporal_prediction": predictions
    }).to_csv(
        REPORT_DIR / "temporal_predictions.csv",
        index=False
    )

    print("\nTemporal model training completed.")


if __name__ == "__main__":
    main()
