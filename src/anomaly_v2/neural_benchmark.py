import argparse
import json
import time
import joblib
import torch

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

from src.anomaly_v2.calibration import (
    ScoreCalibrator,
    persistence_filter
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)

from src.anomaly_v2.neural_models import (
    AutoencoderV2,
    LSTMDetectorV2,
    get_device
)

from src.anomaly_v2.datasets import (
    ReconstructionDataset,
    ForecastDataset
)

from src.anomaly_v2.trainer import (
    NeuralTrainer
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/anomaly_v2"

REPORT_DIR = ROOT / "reports/anomaly_v2"

SEQUENCE_LENGTH = 30

THRESHOLD = 0.99

PERSISTENCE = 3

SEED = 42


def build_dataset(
    name,
    data
):

    if name == "autoencoder":

        return ReconstructionDataset(data)

    return ForecastDataset(

        data,

        sequence_length=SEQUENCE_LENGTH
    )


def benchmark_machine(
    machine,
    split,
    device,
    epochs,
    output_models,
    output_reports
):

    torch.manual_seed(SEED)

    reference, observations, labels = (

        SMDLoader(machine).load()
    )

    fit_end = int(len(reference) * 0.70)

    validation_end = int(
        len(reference) * 0.80
    )

    preprocessor = RobustPreprocessor()

    X_train = preprocessor.fit_transform(

        reference.iloc[:fit_end]
    )

    X_validation = preprocessor.transform(

        reference.iloc[
            fit_end:validation_end
        ]
    )

    X_calibration = preprocessor.transform(

        reference.iloc[validation_end:]
    )

    X_test = preprocessor.transform(
        observations
    )

    input_dim = X_train.shape[1]

    machine_dir = output_models / machine

    machine_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(

        preprocessor,

        machine_dir / "neural_preprocessor.joblib"
    )

    prediction_frame = pd.DataFrame({

        "machine": machine,

        "split": split,

        "time_step": np.arange(len(labels)),

        "actual_anomaly": labels
    })

    results = []

    for name in ["autoencoder", "lstm"]:

        print(

            f"\n========== {machine}: {name} ==========",

            flush=True
        )

        if name == "autoencoder":

            model = AutoencoderV2(

                input_dim=input_dim,

                latent_dim=8
            )

            architecture = {

                "input_dim": input_dim,

                "latent_dim": 8
            }

            offset = 0

        else:

            model = LSTMDetectorV2(

                input_dim=input_dim,

                hidden_dim=32,

                num_layers=1
            )

            architecture = {

                "input_dim": input_dim,

                "hidden_dim": 32,

                "num_layers": 1
            }

            offset = SEQUENCE_LENGTH

        trainer = NeuralTrainer(

            model=model,

            device=device,

            epochs=epochs,

            batch_size=256,

            patience=3
        )

        train_dataset = build_dataset(

            name,

            X_train
        )

        validation_dataset = build_dataset(

            name,

            X_validation
        )

        calibration_dataset = build_dataset(

            name,

            X_calibration
        )

        test_dataset = build_dataset(

            name,

            X_test
        )

        start = time.perf_counter()

        training = trainer.fit(

            train_dataset,

            validation_dataset
        )

        training_time = (

            time.perf_counter() - start
        )

        calibration_scores = trainer.score(

            calibration_dataset
        )

        calibrator = ScoreCalibrator().fit(

            calibration_scores
        )

        start = time.perf_counter()

        raw_scores = trainer.score(

            test_dataset
        )

        scores = calibrator.transform(

            raw_scores
        )

        inference_time = (

            time.perf_counter() - start
        )

        raw_predictions = (

            scores >= THRESHOLD

        ).astype(np.int8)

        filtered_predictions = persistence_filter(

            raw_predictions,

            minimum=PERSISTENCE
        )

        # Compare neural models on the same
        # chronological evaluation window.

        common_start = SEQUENCE_LENGTH

        local_start = common_start - offset

        aligned_labels = labels[common_start:]

        aligned_scores = scores[local_start:]

        for mode, predictions in [

            ("raw", raw_predictions),

            ("persistent", filtered_predictions)
        ]:

            metrics = evaluate_anomalies(

                aligned_labels,

                predictions[local_start:],

                aligned_scores
            )

            results.append({

                "machine": machine,

                "split": split,

                "model": name,

                "mode": mode,

                "threshold": THRESHOLD,

                "observations": len(aligned_labels),

                "anomaly_samples": int(
                    aligned_labels.sum()
                ),

                **metrics,

                "training_time_seconds": training_time,

                "batch_inference_seconds": inference_time,

                "best_epoch": training["best_epoch"],

                "best_validation_loss": training[
                    "best_validation_loss"
                ]
            })

            print(

                f"{mode} | "

                f"F1: {metrics['f1_score']:.4f} | "

                f"FPR: {metrics['false_positive_rate']} | "

                f"Event recall: {metrics['event_recall']}",

                flush=True
            )

        # Missing LSTM warm-up scores are represented
        # as NaN rather than artificial normal scores.

        prediction_frame[f"{name}_score"] = np.nan

        prediction_frame[f"{name}_raw"] = np.nan

        prediction_frame[f"{name}_persistent"] = np.nan

        prediction_frame.loc[

            offset:,

            f"{name}_score"

        ] = scores

        prediction_frame.loc[

            offset:,

            f"{name}_raw"

        ] = raw_predictions

        prediction_frame.loc[

            offset:,

            f"{name}_persistent"

        ] = filtered_predictions

        trainer.save(

            machine_dir / f"{name}_v2.pt",

            {

                "model_type": name,

                "architecture": architecture,

                "sequence_length": offset,

                "threshold": THRESHOLD,

                "best_epoch": training["best_epoch"]
            }
        )

        joblib.dump(

            calibrator,

            machine_dir / f"{name}_calibrator.joblib"
        )

        history_dir = (

            output_reports / "training_history"
        )

        history_dir.mkdir(

            parents=True,

            exist_ok=True
        )

        pd.DataFrame(

            training["history"]

        ).to_csv(

            history_dir / f"{machine}_{name}.csv",

            index=False
        )

        del trainer, model

        if device.type == "mps":

            torch.mps.empty_cache()

        elif device.type == "cuda":

            torch.cuda.empty_cache()

    return results, prediction_frame


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--machine",

        default=None
    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=15
    )

    parser.add_argument(

        "--device",

        choices=["auto", "cpu", "mps", "cuda"],

        default="auto"
    )

    args = parser.parse_args()

    if args.epochs < 1:

        raise ValueError(
            "Epochs must be positive"
        )

    allowed_machines = (

        TRAIN_MACHINES + VALIDATION_MACHINES
    )

    if (

        args.machine is not None

        and args.machine not in allowed_machines
    ):

        raise ValueError(

            "Only development and validation "

            "machines are permitted"
        )

    device = (

        get_device()

        if args.device == "auto"

        else torch.device(args.device)
    )

    print("Device:", device)

    print("Maximum epochs:", args.epochs)

    # Smoke tests cannot overwrite full benchmark artifacts.

    output_models = (

        MODEL_DIR / "smoke"

        if args.machine

        else MODEL_DIR
    )

    output_reports = (

        REPORT_DIR / "smoke"

        if args.machine

        else REPORT_DIR
    )

    prediction_dir = (

        output_reports / "neural_predictions"
    )

    prediction_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    results = []

    machines = (

        [args.machine]

        if args.machine

        else allowed_machines
    )

    for index, machine in enumerate(machines, 1):

        print(

            f"\nMachine {index}/{len(machines)}: {machine}",

            flush=True
        )

        split = (

            "development"

            if machine in TRAIN_MACHINES

            else "validation"
        )

        machine_results, predictions = (

            benchmark_machine(

                machine,

                split,

                device,

                args.epochs,

                output_models,

                output_reports
            )
        )

        results.extend(machine_results)

        predictions.to_parquet(

            prediction_dir / f"{machine}.parquet",

            index=False
        )

        # Preserve completed results after every machine.

        pd.DataFrame(results).to_csv(

            output_reports / "neural_per_machine_results.csv",

            index=False
        )

    frame = pd.DataFrame(results)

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

        output_reports / "neural_comparison.csv",

        index=False
    )

    config = {

        "version": "2.0",

        "device": str(device),

        "maximum_epochs": args.epochs,

        "batch_size": 256,

        "sequence_length": SEQUENCE_LENGTH,

        "threshold": THRESHOLD,

        "persistence": PERSISTENCE,

        "fit_fraction": 0.70,

        "early_stopping_fraction": 0.10,

        "calibration_fraction": 0.20,

        "machines": machines,

        "deployment_approved": False
    }

    with open(

        output_reports / "neural_config.json",

        "w"

    ) as file:

        json.dump(

            config,

            file,

            indent=4
        )

    print("\n========== NEURAL BENCHMARK ==========")

    print(

        comparison.round(4).to_string(

            index=False
        )
    )

    print("Machines evaluated:", len(machines))

    print("Models trained:", len(machines) * 2)

    print("Deployment approved: False")


if __name__ == "__main__":

    main()
