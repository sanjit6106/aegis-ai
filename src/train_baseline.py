import json
import time
import joblib

import pandas as pd

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader
from src.preprocessing.pipeline import TelemetryPreprocessor
from src.detection.zscore import ZScoreDetector
from src.detection.isolation_forest import IsolationForestDetector
from src.evaluation.metrics import evaluate_model


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/smd"
REPORT_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\nAEGIS AI - BASELINE TRAINING")

    loader = SMDLoader("machine-1-1")

    train, test, labels = loader.load()

    # Chronological training/calibration split
    split = int(len(train) * 0.8)

    fit_data = train.iloc[:split]
    calibration_data = train.iloc[split:]

    print("\n========== DATA SPLIT ==========")

    print("Training samples:", len(fit_data))
    print("Calibration samples:", len(calibration_data))
    print("Testing samples:", len(test))

    preprocessor = TelemetryPreprocessor()

    X_train = preprocessor.fit_transform(fit_data)

    X_calibration = preprocessor.transform(
        calibration_data
    )

    X_test = preprocessor.transform(test)

    features = preprocessor.get_selected_features(
        train.columns
    )

    print("\nOriginal features:", train.shape[1])
    print("Selected features:", len(features))

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    models = {
        "zscore": ZScoreDetector(quantile=0.99),

        "isolation_forest": IsolationForestDetector(
            n_estimators=200,
            quantile=0.99
        )
    }

    results = {}

    predictions = pd.DataFrame({
        "time_step": range(len(test)),
        "actual_anomaly": labels
    })

    for name, model in models.items():

        print(f"\n========== {name.upper()} ==========")

        start = time.perf_counter()

        model.fit(X_train)
        model.calibrate(X_calibration)

        training_time = time.perf_counter() - start

        start = time.perf_counter()

        scores = model.score(X_test)

        inference_time = time.perf_counter() - start

        y_pred = (
            scores > model.threshold
        ).astype(int)

        metrics = evaluate_model(
            labels,
            y_pred,
            scores
        )

        metrics["training_time_seconds"] = round(
            training_time, 4
        )

        metrics["inference_time_seconds"] = round(
            inference_time, 4
        )

        metrics["threshold"] = float(
            model.threshold
        )

        results[name] = metrics

        for key, value in metrics.items():

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

        predictions[f"{name}_score"] = scores

        predictions[f"{name}_prediction"] = y_pred

        joblib.dump(
            model,
            MODEL_DIR / f"{name}.joblib"
        )

    with open(
        REPORT_DIR / "baseline_results.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    predictions.to_csv(
        REPORT_DIR / "baseline_predictions.csv",
        index=False
    )

    comparison = pd.DataFrame(results).T

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv"
    )

    print("\n========== MODEL COMPARISON ==========")

    print(comparison[[
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]].round(4))

    print("\nTraining completed successfully.")
    print("Models saved to:", MODEL_DIR)
    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":

    main()
