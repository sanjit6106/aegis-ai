import json
import time
import joblib

import numpy as np
import pandas as pd

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES
)

from src.anomaly_v2.preprocessing import (
    RobustPreprocessor
)

from src.anomaly_v2.detectors import (
    RobustZScoreDetector,
    IsolationForestV2
)

from src.anomaly_v2.calibration import (
    ScoreCalibrator,
    persistence_filter
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/anomaly_v2"

REPORT_DIR = ROOT / "reports/anomaly_v2"

THRESHOLD = 0.99

PERSISTENCE = 3


def benchmark_machine(machine, split):

    reference, observations, labels = (
        SMDLoader(machine).load()
    )

    boundary = int(
        len(reference) * 0.8
    )

    preprocessor = RobustPreprocessor()

    X_train = preprocessor.fit_transform(
        reference.iloc[:boundary]
    )

    X_calibration = preprocessor.transform(
        reference.iloc[boundary:]
    )

    X_test = preprocessor.transform(
        observations
    )

    detectors = {

        "robust_zscore": RobustZScoreDetector(
            top_k=3
        ),

        "isolation_forest": IsolationForestV2(
            n_estimators=200
        )
    }

    machine_dir = MODEL_DIR / machine

    machine_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        preprocessor,
        machine_dir / "preprocessor.joblib"
    )

    results = []

    prediction_frame = pd.DataFrame({

        "machine": machine,

        "split": split,

        "time_step": np.arange(len(labels)),

        "actual_anomaly": labels
    })

    for name, detector in detectors.items():

        start = time.perf_counter()

        detector.fit(X_train)

        training_time = (
            time.perf_counter() - start
        )

        calibrator = ScoreCalibrator()

        calibrator.fit(
            detector.score(X_calibration)
        )

        start = time.perf_counter()

        scores = calibrator.transform(
            detector.score(X_test)
        )

        inference_time = (
            time.perf_counter() - start
        )

        raw_predictions = (
            scores >= THRESHOLD
        ).astype(np.int8)

        filtered_predictions = (
            persistence_filter(
                raw_predictions,
                minimum=PERSISTENCE
            )
        )

        for mode, predictions in [

            ("raw", raw_predictions),

            ("persistent", filtered_predictions)
        ]:

            metrics = evaluate_anomalies(
                labels,
                predictions,
                scores
            )

            result = {

                "machine": machine,

                "split": split,

                "model": name,

                "mode": mode,

                "threshold": THRESHOLD,

                "observations": len(labels),

                "anomaly_samples": int(
                    labels.sum()
                ),

                **metrics,

                "training_time_seconds": (
                    training_time
                ),

                "batch_inference_seconds": (
                    inference_time
                )
            }

            results.append(result)

        prediction_frame[
            f"{name}_score"
        ] = scores

        prediction_frame[
            f"{name}_raw"
        ] = raw_predictions

        prediction_frame[
            f"{name}_persistent"
        ] = filtered_predictions

        joblib.dump(
            detector,
            machine_dir / f"{name}.joblib"
        )

        joblib.dump(
            calibrator,
            machine_dir / f"{name}_calibrator.joblib"
        )

    return results, prediction_frame


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_dir = (
        REPORT_DIR / "predictions"
    )

    prediction_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    splits = {

        "development": TRAIN_MACHINES,

        "validation": VALIDATION_MACHINES
    }

    for split, machines in splits.items():

        print(f"\n========== {split.upper()} ==========")

        for machine in machines:

            machine_results, predictions = (
                benchmark_machine(
                    machine,
                    split
                )
            )

            results.extend(machine_results)

            predictions.to_parquet(

                prediction_dir
                / f"{machine}.parquet",

                index=False
            )

            print(f"\n[{machine}]")

            for result in machine_results:

                print(

                    f"{result['model']} | "

                    f"{result['mode']} | "

                    f"F1: {result['f1_score']:.4f} | "

                    f"Event recall: "
                    f"{result['event_recall']} | "

                    f"FPR: "
                    f"{result['false_positive_rate']}"
                )

    frame = pd.DataFrame(results)

    frame.to_csv(
        REPORT_DIR / "per_machine_results.csv",
        index=False
    )

    metric_columns = [

        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "false_positive_rate",
        "event_recall",
        "event_precision",
        "mean_detection_delay"
    ]

    comparison = frame.groupby(

        ["split", "model", "mode"]

    )[metric_columns].mean().reset_index()

    comparison.to_csv(
        REPORT_DIR / "benchmark_comparison.csv",
        index=False
    )

    config = {

        "version": "2.0",

        "threshold": THRESHOLD,

        "persistence": PERSISTENCE,

        "historical_fit_fraction": 0.8,

        "development_machines": TRAIN_MACHINES,

        "validation_machines": VALIDATION_MACHINES,

        "aggregation": "macro_average",

        "deployment_approved": False
    }

    with open(
        MODEL_DIR / "benchmark_config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\n========== BENCHMARK COMPARISON ==========")

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    print("\nMachines evaluated:", 23)

    print("Benchmark configurations:", len(frame))

    print("Models:", MODEL_DIR)

    print("Reports:", REPORT_DIR)

    print("Deployment approved: False")


if __name__ == "__main__":

    main()
