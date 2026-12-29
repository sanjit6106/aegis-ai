import json
import time
import joblib

import numpy as np
import pandas as pd

from pathlib import Path

from xgboost import XGBClassifier

from sklearn.metrics import (
    precision_recall_curve
)

from src.prediction.dataset import (
    IncidentPredictionDataset
)

from src.prediction.lead_time import (
    evaluate_lead_time
)

from src.evaluation.metrics import (
    evaluate_model
)

from src.preprocessing.pipeline import (
    TelemetryPreprocessor
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/prediction"
REPORT_DIR = ROOT / "reports/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 10

TRAIN_MACHINES = [
    "machine-1-1",
    "machine-1-2"
]

VALIDATION_MACHINE = "machine-1-3"
TEST_MACHINE = "machine-1-4"


def select_threshold(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            labels,
            scores
        )
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-10
        )
    )

    index = np.argmax(f1)

    return float(thresholds[index])


def check_classes(labels, name):

    if len(np.unique(labels)) < 2:

        raise ValueError(
            f"{name} requires both target classes."
        )


def main():

    print("\nAEGIS AI - INCIDENT PREDICTION")

    builder = IncidentPredictionDataset(
        horizon=HORIZON
    )

    train_features = []
    train_labels = []

    for machine in TRAIN_MACHINES:

        X, y, _, _ = builder.build(machine)

        train_features.append(X)
        train_labels.append(y)

        print(
            machine,
            "| Samples:", len(y),
            "| Positive:", int(y.sum())
        )

    X_train = pd.concat(
        train_features,
        ignore_index=True
    )

    y_train = np.concatenate(
        train_labels
    )

    X_val, y_val, _, _ = builder.build(
        VALIDATION_MACHINE
    )

    X_test, y_test, metadata, onsets = (
        builder.build(TEST_MACHINE)
    )

    check_classes(y_train, "Training")
    check_classes(y_val, "Validation")
    check_classes(y_test, "Testing")

    print("\n========== DATA SPLIT ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    print(
        "Training positive samples:",
        int(y_train.sum())
    )

    print(
        "Validation positive samples:",
        int(y_val.sum())
    )

    print(
        "Testing positive samples:",
        int(y_test.sum())
    )

    preprocessor = TelemetryPreprocessor()

    X_train_processed = (
        preprocessor.fit_transform(X_train)
        .astype(np.float32)
    )

    X_val_processed = (
        preprocessor.transform(X_val)
        .astype(np.float32)
    )

    X_test_processed = (
        preprocessor.transform(X_test)
        .astype(np.float32)
    )

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())

    class_weight = (
        negative / max(positive, 1)
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=class_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )

    print("\nTraining incident predictor...")

    start = time.perf_counter()

    model.fit(
        X_train_processed,
        y_train,
        verbose=False
    )

    training_time = (
        time.perf_counter() - start
    )

    validation_scores = model.predict_proba(
        X_val_processed
    )[:, 1]

    threshold = select_threshold(
        y_val,
        validation_scores
    )

    start = time.perf_counter()

    test_scores = model.predict_proba(
        X_test_processed
    )[:, 1]

    inference_time = (
        time.perf_counter() - start
    )

    predictions = (
        test_scores >= threshold
    ).astype(int)

    metrics = evaluate_model(
        y_test,
        predictions,
        test_scores
    )

    lead_time = evaluate_lead_time(
        metadata,
        predictions,
        onsets,
        horizon=HORIZON
    )

    metrics.update(lead_time)

    metrics["threshold"] = threshold
    metrics["horizon"] = HORIZON

    metrics["training_time_seconds"] = round(
        training_time, 4
    )

    metrics["inference_time_seconds"] = round(
        inference_time, 4
    )

    metrics["test_machine"] = TEST_MACHINE

    print("\n========== PREDICTION RESULTS ==========")

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    model.save_model(
        MODEL_DIR / "incident_predictor.json"
    )

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        builder,
        MODEL_DIR / "dataset_builder.joblib"
    )

    with open(
        MODEL_DIR / "config.json",
        "w"
    ) as file:

        json.dump({
            "threshold": threshold,
            "horizon": HORIZON,
            "training_machines": TRAIN_MACHINES,
            "validation_machine": VALIDATION_MACHINE,
            "test_machine": TEST_MACHINE
        }, file, indent=4)

    metadata["risk_score"] = test_scores

    metadata["predicted_warning"] = (
        predictions
    )

    metadata.to_csv(
        REPORT_DIR / "incident_predictions.csv",
        index=False
    )

    with open(
        REPORT_DIR / "incident_prediction_results.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nIncident prediction training completed.")


if __name__ == "__main__":
    main()
