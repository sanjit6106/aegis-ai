import json
import time
import hashlib
import joblib

import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from src.ingestion.smd_loader import SMDLoader

from src.evaluation.metrics import evaluate_model

from src.optimization.features import (
    MachineIndependentFeatures
)

from src.optimization.build_dataset import (
    build_target
)

from src.optimization.event_metrics import (
    evaluate_events
)

from src.optimization.acceptance import (
    evaluate_acceptance
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/prediction_v2"

REPORT_DIR = ROOT / "reports/optimization/final"


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def save_json(path, data):

    with open(path, "w") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def calculate_metrics(
    frame,
    onset_registry,
    horizon
):

    y_true = frame["target"].to_numpy()

    predictions = frame[
        "prediction"
    ].to_numpy()

    scores = frame["score"].to_numpy()

    if len(np.unique(y_true)) == 2:

        metrics = evaluate_model(
            y_true,
            predictions,
            scores
        )

    else:

        from sklearn.metrics import (
            confusion_matrix,
            precision_score,
            recall_score,
            f1_score,
            accuracy_score
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        metrics = {
            "accuracy": float(
                accuracy_score(
                    y_true,
                    predictions
                )
            ),
            "precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),
            "roc_auc": None,
            "average_precision": None,
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "false_positive_rate": (
                float(fp / (fp + tn))
                if fp + tn else None
            )
        }

    events = evaluate_events(
        frame,
        predictions,
        onset_registry,
        horizon=horizon
    )

    metrics.update(events)

    metrics["observations"] = len(frame)

    metrics["positive_samples"] = int(
        y_true.sum()
    )

    metrics["positive_prevalence"] = float(
        y_true.mean()
    )

    metrics["false_alerts_per_1000"] = float(
        metrics["false_positives"]
        / len(frame)
        * 1000
    )

    metrics["false_episodes_per_1000"] = float(
        events["false_alert_episodes"]
        / len(frame)
        * 1000
    )

    return metrics


def evaluate_machine(
    machine,
    model,
    extractor,
    config
):

    reference, observations, labels = (
        SMDLoader(machine).load()
    )

    horizon = config["prediction_horizon"]

    start = time.perf_counter()

    features = extractor.transform(
        reference,
        observations
    )

    features = features.loc[
        features.index
        < len(labels) - horizon
    ]

    features = features[
        config["feature_columns"]
    ]

    X = features.to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():

        raise ValueError(
            f"Invalid features: {machine}"
        )

    feature_time = (
        time.perf_counter() - start
    )

    # Scores are generated without filtering
    # observations using ground-truth labels.

    start = time.perf_counter()

    scores = model.predict_proba(
        X
    )[:, 1].astype(np.float64)

    inference_time = (
        time.perf_counter() - start
    )

    predictions = (
        scores >= config["threshold"]
    ).astype(np.int8)

    # Labels are used only for evaluation.

    target, onsets = build_target(
        labels,
        horizon
    )

    indices = features.index.to_numpy()

    operational_target = (
        (target[indices] == 1)
        & (labels[indices] == 0)
    ).astype(np.int8)

    operational = pd.DataFrame({

        "machine": machine,

        "time_step": indices,

        "current_anomaly": labels[indices],

        "target": operational_target,

        "score": scores,

        "prediction": predictions
    })

    offline = operational.loc[
        operational["current_anomaly"] == 0
    ].copy()

    timing = {
        "machine": machine,
        "feature_time_seconds": feature_time,
        "inference_time_seconds": inference_time,
        "mean_model_latency_ms": (
            inference_time / len(X) * 1000
        )
    }

    return (
        offline,
        operational,
        onsets.tolist(),
        timing
    )


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result_path = (
        REPORT_DIR / "final_results.json"
    )

    if result_path.exists():

        raise RuntimeError(
            "Final evaluation already completed. "
            "Preserve the existing results."
        )

    config_path = (
        MODEL_DIR / "champion_config.json"
    )

    with open(config_path) as file:

        config = json.load(file)

    champion = config.get("champion")

    if not champion:

        raise RuntimeError(
            "No champion model available"
        )

    allowed_models = {
        "random_forest",
        "logistic_regression",
        "xgboost"
    }

    if champion not in allowed_models:

        raise ValueError(
            "Invalid champion model"
        )

    model_path = (
        MODEL_DIR / f"{champion}.joblib"
    )

    model_hash = file_hash(model_path)

    config_hash = file_hash(config_path)

    model = joblib.load(model_path)

    extractor = MachineIndependentFeatures(
        windows=tuple(
            config["rolling_windows"]
        )
    )

    train = set(
        config["training_machines"]
    )

    validation = set(
        config["validation_machines"]
    )

    test = set(
        config["reserved_test_machines"]
    )

    if (
        train & test
        or validation & test
        or train & validation
    ):

        raise ValueError(
            "Machine split leakage detected"
        )

    horizon = config["prediction_horizon"]

    offline_frames = []
    operational_frames = []

    per_machine = []

    onset_registry = {}

    timings = []

    print("\n========== FROZEN MODEL ==========")

    print("Champion:", champion)

    print("Threshold:", config["threshold"])

    print("Model SHA256:", model_hash)

    for machine in config[
        "reserved_test_machines"
    ]:

        print(f"\n========== {machine} ==========")

        (
            offline,
            operational,
            onsets,
            timing
        ) = evaluate_machine(
            machine,
            model,
            extractor,
            config
        )

        onset_registry[machine] = onsets

        offline_frames.append(offline)

        operational_frames.append(
            operational
        )

        timings.append(timing)

        for mode, frame in [

            ("offline", offline),

            ("operational", operational)

        ]:

            metrics = calculate_metrics(
                frame,
                onset_registry,
                horizon
            )

            per_machine.append({
                "machine": machine,
                "evaluation_mode": mode,
                **metrics
            })

            print(
                f"{mode} | "
                f"F1: {metrics['f1_score']:.4f} | "
                f"Event recall: "
                f"{metrics['event_recall']:.4f} | "
                f"False alerts/1000: "
                f"{metrics['false_alerts_per_1000']:.4f}"
            )

    offline_all = pd.concat(
        offline_frames,
        ignore_index=True
    )

    operational_all = pd.concat(
        operational_frames,
        ignore_index=True
    )

    offline_metrics = calculate_metrics(
        offline_all,
        onset_registry,
        horizon
    )

    operational_metrics = calculate_metrics(
        operational_all,
        onset_registry,
        horizon
    )

    # Active anomaly alerts are tracked separately.

    active_anomaly_alerts = int(
        (
            (operational_all["current_anomaly"] == 1)
            & (operational_all["prediction"] == 1)
        ).sum()
    )

    operational_metrics[
        "alerts_during_active_anomalies"
    ] = active_anomaly_alerts

    offline_acceptance = evaluate_acceptance(
        offline_metrics
    )

    operational_acceptance = evaluate_acceptance(
        operational_metrics
    )

    # Verify model and configuration were not modified.

    if file_hash(model_path) != model_hash:

        raise RuntimeError(
            "Frozen model was modified"
        )

    if file_hash(config_path) != config_hash:

        raise RuntimeError(
            "Frozen configuration was modified"
        )

    results = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": champion,

        "threshold": config["threshold"],

        "prediction_horizon": horizon,

        "model_sha256": model_hash,

        "config_sha256": config_hash,

        "test_machines": config[
            "reserved_test_machines"
        ],

        "offline_evaluation": offline_metrics,

        "operational_evaluation": (
            operational_metrics
        ),

        "offline_acceptance": (
            offline_acceptance
        ),

        "operational_acceptance": (
            operational_acceptance
        ),

        "final_test_completed": True,

        "deployment_approved": False,

        "limitations": [
            "SMD anomaly onsets are incident proxies.",
            "Offline evaluation excludes active anomalies.",
            "Operational evaluation scores active anomalies.",
            "Operational alerts during active anomalies "
            "are not successful early warnings.",
            "Model scores are not calibrated probabilities.",
            "Batch inference timing is not end-to-end latency."
        ]
    }

    pd.DataFrame(per_machine).to_csv(
        REPORT_DIR / "per_machine_results.csv",
        index=False
    )

    pd.DataFrame(timings).to_csv(
        REPORT_DIR / "inference_timings.csv",
        index=False
    )

    offline_all.to_parquet(
        REPORT_DIR / "offline_predictions.parquet",
        index=False
    )

    operational_all.to_parquet(
        REPORT_DIR / "operational_predictions.parquet",
        index=False
    )

    save_json(
        REPORT_DIR / "test_incident_onsets.json",
        onset_registry
    )

    save_json(
        REPORT_DIR / "deployment_acceptance.json",
        {
            "offline": offline_acceptance,
            "operational": operational_acceptance,
            "deployment_approved": False
        }
    )

    save_json(
        result_path,
        results
    )

    print("\n========== FINAL BENCHMARK ==========")

    comparison = pd.DataFrame([
        {
            "mode": "offline",
            **offline_metrics
        },
        {
            "mode": "operational",
            **operational_metrics
        }
    ])

    columns = [
        "mode",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "event_recall",
        "false_alerts_per_1000"
    ]

    print(
        comparison[columns].to_string(
            index=False
        )
    )

    comparison.to_csv(
        REPORT_DIR / "final_comparison.csv",
        index=False
    )

    print("\n========== ACCEPTANCE ==========")

    print(
        "Offline criteria passed:",
        offline_acceptance["criteria_passed"],
        "/",
        offline_acceptance["criteria_total"]
    )

    print(
        "Operational criteria passed:",
        operational_acceptance["criteria_passed"],
        "/",
        operational_acceptance["criteria_total"]
    )

    print("Deployment approved: False")

    print("Reports:", REPORT_DIR)


if __name__ == "__main__":

    main()
