import gc
import json
import time
import joblib

import numpy as np
import pandas as pd

from pathlib import Path

from src.evaluation.metrics import evaluate_model

from src.optimization.data_loader import (
    OptimizationDataLoader
)

from src.optimization.model_factory import (
    create_models
)

from src.optimization.threshold import (
    optimize_threshold
)

from src.optimization.event_metrics import (
    evaluate_events
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/prediction_v2"

REPORT_DIR = ROOT / "reports/optimization"

DATA_DIR = ROOT / "data/processed/prediction_v2"

MAX_FALSE_ALERTS = 10


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    loader = OptimizationDataLoader(
        negative_ratio=20
    )

    X_train, y_train, _ = loader.load(
        "train",
        sample=True
    )

    X_val, y_val, metadata = loader.load(
        "validation",
        sample=False
    )

    with open(
        DATA_DIR / "incident_onsets.json"
    ) as file:

        onset_registry = json.load(file)

    horizon = loader.config[
        "prediction_horizon"
    ]

    models = create_models(y_train)

    results = []

    prediction_table = metadata.copy()

    for name, model in models.items():

        print(f"\n========== {name.upper()} ==========")

        start = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        training_time = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        scores = model.predict_proba(
            X_val
        )[:, 1].astype(np.float64)

        inference_time = (
            time.perf_counter() - start
        )

        threshold_result = optimize_threshold(
            y_val,
            scores,
            max_false_alerts=MAX_FALSE_ALERTS
        )

        threshold = threshold_result["threshold"]

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = evaluate_model(
            y_val,
            predictions,
            scores
        )

        events = evaluate_events(
            metadata,
            predictions,
            onset_registry,
            horizon=horizon
        )

        result = {

            "model": name,

            **metrics,

            **events,

            "threshold": threshold,

            "false_alerts_per_1000": (
                threshold_result[
                    "false_alerts_per_1000"
                ]
            ),

            "useful_threshold_found": (
                threshold_result[
                    "useful_threshold_found"
                ]
            ),

            "training_time_seconds": round(
                training_time, 4
            ),

            "inference_time_seconds": round(
                inference_time, 4
            )
        }

        results.append(result)

        prediction_table[
            f"{name}_score"
        ] = scores

        prediction_table[
            f"{name}_prediction"
        ] = predictions

        joblib.dump(
            model,
            MODEL_DIR / f"{name}.joblib"
        )

        if name == "xgboost":

            model.save_model(
                MODEL_DIR / "xgboost.json"
            )

        print(
            json.dumps(
                result,
                indent=4
            )
        )

        gc.collect()

    baseline_scores = np.zeros(
        len(y_val)
    )

    baseline_predictions = np.zeros(
        len(y_val),
        dtype=int
    )

    baseline = {

        "model": "always_normal",

        **evaluate_model(
            y_val,
            baseline_predictions,
            baseline_scores
        ),

        **evaluate_events(
            metadata,
            baseline_predictions,
            onset_registry,
            horizon=horizon
        ),

        "threshold": None,

        "false_alerts_per_1000": 0.0,

        "useful_threshold_found": False,

        "training_time_seconds": 0.0,

        "inference_time_seconds": 0.0
    }

    results.append(baseline)

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        ["f1_score", "average_precision"],
        ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / "validation_comparison.csv",
        index=False
    )

    prediction_table.to_parquet(
        REPORT_DIR / "validation_predictions.parquet",
        index=False
    )

    with open(
        REPORT_DIR / "validation_results.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    eligible_models = [
        result
        for result in results
        if result["model"] != "always_normal"
        and result["useful_threshold_found"]
        and result["false_alerts_per_1000"]
        <= MAX_FALSE_ALERTS
    ]

    champion = max(

        eligible_models,

        key=lambda result: (
            result["f1_score"],
            result["average_precision"]
        ),

        default=None
    )

    config = {

        "version": "2.0",

        "champion": (
            champion["model"]
            if champion else None
        ),

        "threshold": (
            champion["threshold"]
            if champion else None
        ),

        "selection_metric": "validation_f1",

        "false_alert_budget_per_1000": (
            MAX_FALSE_ALERTS
        ),

        "prediction_horizon": horizon,

        "feature_columns": loader.features,

        "rolling_windows": loader.config[
            "rolling_windows"
        ],

        "training_machines": loader.config[
            "training_machines"
        ],

        "validation_machines": loader.config[
            "validation_machines"
        ],

        "reserved_test_machines": loader.config[
            "reserved_test_machines"
        ],

        "deployment_approved": False,

        "final_test_completed": False
    }

    with open(
        MODEL_DIR / "champion_config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    columns = [

        "model",
        "precision",
        "recall",
        "f1_score",
        "average_precision",
        "roc_auc",
        "event_recall",
        "false_alerts_per_1000"
    ]

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison[columns].to_string(
            index=False
        )
    )

    print("\n========== CHAMPION MODEL ==========")

    if champion:

        print("Model:", champion["model"])

        print(
            "Validation F1:",
            champion["f1_score"]
        )

        print(
            "Threshold:",
            champion["threshold"]
        )

        print(
            "Event recall:",
            champion["event_recall"]
        )

        print(
            "False alerts per 1000:",
            champion["false_alerts_per_1000"]
        )

    else:

        print(
            "No useful model satisfies "
            "the false-alert constraint."
        )

    print("\nFinal test machines remain untouched.")

    print("Models:", MODEL_DIR)
    print("Reports:", REPORT_DIR)


if __name__ == "__main__":

    main()
