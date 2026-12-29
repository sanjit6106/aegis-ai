import json
import time

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader

from src.ingestion.smd_loader import SMDLoader

from src.anomaly_v2.frozen_config import (
    load_frozen,
    sha256_file,
    FROZEN_CONFIG
)

from src.anomaly_v2.runtime_detector import (
    RuntimeEnsembleDetector
)

from src.anomaly_v2.datasets import (
    ReconstructionDataset,
    ForecastDataset
)

from src.anomaly_v2.metrics import evaluate_anomalies

from src.anomaly_v2.heldout_metrics import (
    macro_metrics,
    micro_metrics
)

from src.anomaly_v2.deployment_gate import (
    evaluate_deployment
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2/heldout"

LATENCY_SAMPLES = 300


@torch.inference_mode()
def neural_scores(model, dataset):

    loader = DataLoader(

        dataset,

        batch_size=256,

        shuffle=False,

        num_workers=0
    )

    scores = []

    model.eval()

    for inputs, targets in loader:

        output = model(inputs)

        errors = (

            (output - targets) ** 2

        ).mean(dim=1)

        scores.append(errors.numpy())

    return np.concatenate(scores)


def batch_predict(detector, observations):

    warmup = detector.sequence_length

    classical = detector.classical_preprocessor.transform(

        observations
    )

    neural = detector.neural_preprocessor.transform(

        observations
    )

    raw = {

        "isolation_forest": detector.forest.score(

            classical[warmup:]
        ),

        "autoencoder": neural_scores(

            detector.autoencoder,

            ReconstructionDataset(neural[warmup:])
        ),

        "lstm": neural_scores(

            detector.lstm,

            ForecastDataset(

                neural,

                sequence_length=warmup
            )
        )
    }

    calibrated = {

        name: detector.calibrators[name].transform(values)

        for name, values in raw.items()
    }

    scores = detector.ensemble.score(calibrated)

    predictions = detector.policy.apply(scores)

    return scores, predictions, calibrated


def benchmark_runtime(
    detector,
    observations,
    batch_scores,
    batch_predictions
):

    detector.reset()

    warmup = detector.sequence_length

    limit = min(

        len(observations),

        warmup + LATENCY_SAMPLES
    )

    latencies = []

    streaming_scores = []

    streaming_predictions = []

    for step in range(limit):

        result = detector.process(

            step,

            observations.iloc[step].to_numpy()
        )

        if result is None:

            continue

        latencies.append(

            result["inference_latency_ms"]
        )

        streaming_scores.append(

            result["anomaly_score"]
        )

        streaming_predictions.append(

            int(result["is_anomaly"])
        )

    count = len(streaming_scores)

    scores = np.asarray(streaming_scores)

    predictions = np.asarray(streaming_predictions)

    score_difference = np.abs(

        scores - batch_scores[:count]
    )

    mismatch = int(np.sum(

        predictions != batch_predictions[:count]
    ))

    return {

        "latencies": latencies,

        "samples": count,

        "maximum_score_difference": float(

            score_difference.max()
        ),

        "prediction_mismatches": mismatch,

        "prediction_parity": mismatch == 0
    }


def save_json(path, data):

    path.write_text(

        json.dumps(

            data,

            indent=4,

            allow_nan=False
        )
    )


def main():

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    final_path = REPORT_DIR / "final_results.json"

    if final_path.exists():

        raise RuntimeError(

            "Held-out evaluation already completed. "

            "Do not retune against these results."
        )

    config = load_frozen()

    config_hash = sha256_file(FROZEN_CONFIG)

    machines = config["reserved_test_machines"]

    rows = []

    frames = []

    runtime_rows = []

    all_latencies = []

    start = time.perf_counter()

    for machine in machines:

        print(f"\nEvaluating {machine}", flush=True)

        detector = RuntimeEnsembleDetector(machine)

        _, observations, labels = SMDLoader(machine).load()

        batch_start = time.perf_counter()

        scores, predictions, calibrated = batch_predict(

            detector,

            observations
        )

        batch_seconds = (

            time.perf_counter() - batch_start
        )

        warmup = detector.sequence_length

        labels = labels[warmup:]

        metrics = evaluate_anomalies(

            labels,

            predictions,

            scores
        )

        rows.append({

            "machine": machine,

            **metrics
        })

        runtime = benchmark_runtime(

            detector,

            observations,

            scores,

            predictions
        )

        all_latencies.extend(runtime["latencies"])

        runtime_rows.append({

            "machine": machine,

            "batch_inference_seconds": batch_seconds,

            "streaming_samples": runtime["samples"],

            "mean_latency_ms": float(

                np.mean(runtime["latencies"])
            ),

            "p95_latency_ms": float(

                np.percentile(runtime["latencies"], 95)
            ),

            "maximum_score_difference": runtime[

                "maximum_score_difference"
            ],

            "prediction_mismatches": runtime[

                "prediction_mismatches"
            ],

            "prediction_parity": runtime[

                "prediction_parity"
            ]
        })

        frame = pd.DataFrame({

            "machine": machine,

            "time_step": np.arange(

                warmup,

                warmup + len(labels)
            ),

            "actual_anomaly": labels,

            "ensemble_score": scores,

            "prediction": predictions,

            **{

                f"{name}_score": values

                for name, values in calibrated.items()
            }
        })

        frames.append(frame)

        print(

            f"Precision: {metrics['precision']:.4f} | "

            f"Recall: {metrics['recall']:.4f} | "

            f"F1: {metrics['f1_score']:.4f} | "

            f"Event recall: {metrics['event_recall']}",

            flush=True
        )

    combined = pd.concat(

        frames,

        ignore_index=True
    )

    macro = macro_metrics(rows)

    micro = micro_metrics(

        rows,

        combined["actual_anomaly"].to_numpy(),

        combined["ensemble_score"].to_numpy()
    )

    latency = {

        "device": "cpu",

        "samples": len(all_latencies),

        "mean_ms": float(np.mean(all_latencies)),

        "median_ms": float(np.median(all_latencies)),

        "p95_ms": float(np.percentile(all_latencies, 95)),

        "p99_ms": float(np.percentile(all_latencies, 99)),

        "maximum_ms": float(np.max(all_latencies)),

        "prediction_mismatches": sum(

            row["prediction_mismatches"]

            for row in runtime_rows
        )
    }

    acceptance = evaluate_deployment(

        macro,

        micro,

        latency
    )

    # Streaming integration also requires decision parity.

    acceptance["streaming_parity_passed"] = (

        latency["prediction_mismatches"] == 0
    )

    if not acceptance["streaming_parity_passed"]:

        acceptance["recommendation"] = "experimental_only"

    results = {

        "config_id": config["config_id"],

        "config_sha256": config_hash,

        "champion": config["champion"],

        "evaluation_type": (

            "task_specific_heldout_machine_adaptation"
        ),

        "machines": machines,

        "macro_metrics": macro,

        "micro_metrics": micro,

        "latency": latency,

        "acceptance": acceptance,

        "evaluation_duration_seconds": (

            time.perf_counter() - start
        ),

        "held_out_evaluation_completed": True,

        "deployment_approved": False
    }

    if sha256_file(FROZEN_CONFIG) != config_hash:

        raise RuntimeError(

            "Frozen configuration changed during evaluation"
        )

    pd.DataFrame(rows).to_csv(

        REPORT_DIR / "per_machine_results.csv",

        index=False
    )

    pd.DataFrame(runtime_rows).to_csv(

        REPORT_DIR / "runtime_benchmark.csv",

        index=False
    )

    combined.to_parquet(

        REPORT_DIR / "heldout_predictions.parquet",

        index=False
    )

    save_json(

        REPORT_DIR / "deployment_acceptance.json",

        acceptance
    )

    comparison = pd.DataFrame([

        {

            "split": "validation",

            "aggregation": "macro",

            **config["validation_metrics"]
        },

        {

            "split": "heldout",

            "aggregation": "macro",

            **macro
        },

        {

            "split": "heldout",

            "aggregation": "micro",

            **micro
        }
    ])

    comparison.to_csv(

        REPORT_DIR / "final_comparison.csv",

        index=False
    )

    save_json(final_path, results)

    print("\n========== HELD-OUT RESULTS ==========")

    print(json.dumps(results, indent=4))

    print("\nDeployment approved: False")


if __name__ == "__main__":

    main()
