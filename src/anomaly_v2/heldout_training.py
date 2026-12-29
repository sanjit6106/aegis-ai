import argparse
import json
import time
import joblib
import torch

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader

from src.anomaly_v2.frozen_config import (
    load_frozen,
    sha256_file,
    FROZEN_CONFIG
)

from src.anomaly_v2.preprocessing import (
    RobustPreprocessor
)

from src.anomaly_v2.detectors import (
    IsolationForestV2
)

from src.anomaly_v2.calibration import (
    ScoreCalibrator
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

from src.anomaly_v2.trainer import NeuralTrainer


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/anomaly_v2/heldout"

SEQUENCE_LENGTH = 30

EPOCHS = 15

SEED = 42


def train_machine(machine, device):

    config = load_frozen()

    if machine not in config["reserved_test_machines"]:

        raise ValueError("Machine is not reserved")

    torch.manual_seed(SEED)

    start = time.perf_counter()

    # Only the historical reference is used for fitting.

    reference, _, _ = SMDLoader(machine).load()

    output = MODEL_DIR / machine

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path = output / "training_manifest.json"

    if manifest_path.exists():

        manifest = json.loads(
            manifest_path.read_text()
        )

        if (
            manifest["config_sha256"]
            != sha256_file(FROZEN_CONFIG)
        ):

            raise RuntimeError("Training config mismatch")

        for filename, digest in manifest["artifacts"].items():

            if sha256_file(output / filename) != digest:

                raise RuntimeError(
                    f"Artifact integrity failure: {filename}"
                )

        print(f"{machine}: verified existing models")

        return

    fit_end = int(len(reference) * 0.70)

    calibration_start = int(
        len(reference) * 0.80
    )

    # Isolation Forest: historical 80/20 split.

    classical_preprocessor = RobustPreprocessor()

    classical_train = classical_preprocessor.fit_transform(

        reference.iloc[:calibration_start]
    )

    classical_calibration = classical_preprocessor.transform(

        reference.iloc[calibration_start:]
    )

    forest = IsolationForestV2(

        n_estimators=200,

        random_state=42
    )

    forest.fit(classical_train)

    forest_calibrator = ScoreCalibrator().fit(

        forest.score(classical_calibration)
    )

    joblib.dump(

        classical_preprocessor,

        output / "preprocessor.joblib"
    )

    joblib.dump(

        forest,

        output / "isolation_forest.joblib"
    )

    joblib.dump(

        forest_calibrator,

        output / "isolation_forest_calibrator.joblib"
    )

    # Neural models: historical 70/10/20 split.

    neural_preprocessor = RobustPreprocessor()

    X_train = neural_preprocessor.fit_transform(

        reference.iloc[:fit_end]
    )

    X_validation = neural_preprocessor.transform(

        reference.iloc[fit_end:calibration_start]
    )

    X_calibration = neural_preprocessor.transform(

        reference.iloc[calibration_start:]
    )

    joblib.dump(

        neural_preprocessor,

        output / "neural_preprocessor.joblib"
    )

    input_dim = X_train.shape[1]

    training_summary = {}

    for name in ["autoencoder", "lstm"]:

        print(f"\n{machine}: {name}", flush=True)

        if name == "autoencoder":

            architecture = {

                "input_dim": input_dim,

                "latent_dim": 8
            }

            model = AutoencoderV2(**architecture)

            dataset_factory = ReconstructionDataset

            offset = 0

        else:

            architecture = {

                "input_dim": input_dim,

                "hidden_dim": 32,

                "num_layers": 1
            }

            model = LSTMDetectorV2(**architecture)

            def dataset_factory(data):

                return ForecastDataset(

                    data,

                    sequence_length=SEQUENCE_LENGTH
                )

            offset = SEQUENCE_LENGTH

        trainer = NeuralTrainer(

            model=model,

            device=device,

            epochs=EPOCHS,

            batch_size=256,

            patience=3
        )

        training = trainer.fit(

            dataset_factory(X_train),

            dataset_factory(X_validation)
        )

        calibration_scores = trainer.score(

            dataset_factory(X_calibration)
        )

        calibrator = ScoreCalibrator().fit(

            calibration_scores
        )

        trainer.save(

            output / f"{name}_v2.pt",

            {

                "model_type": name,

                "architecture": architecture,

                "sequence_length": offset,

                "threshold": config["threshold"],

                "best_epoch": training["best_epoch"]
            }
        )

        joblib.dump(

            calibrator,

            output / f"{name}_calibrator.joblib"
        )

        training_summary[name] = training

        del trainer, model

        if device.type == "mps":

            torch.mps.empty_cache()

        elif device.type == "cuda":

            torch.cuda.empty_cache()

    artifacts = {

        path.name: sha256_file(path)

        for path in sorted(output.iterdir())

        if path.suffix in {".pt", ".joblib"}
    }

    manifest = {

        "machine": machine,

        "config_sha256": sha256_file(FROZEN_CONFIG),

        "historical_observations": len(reference),

        "training_device": str(device),

        "maximum_epochs": EPOCHS,

        "training_time_seconds": (
            time.perf_counter() - start
        ),

        "training_summary": training_summary,

        "artifacts": artifacts
    }

    manifest_path.write_text(

        json.dumps(

            manifest,

            indent=4,

            allow_nan=False
        )
    )

    print(f"{machine}: training completed")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--device",

        choices=["auto", "cpu", "mps", "cuda"],

        default="auto"
    )

    args = parser.parse_args()

    config = load_frozen()

    device = (

        get_device()

        if args.device == "auto"

        else torch.device(args.device)
    )

    machines = config["reserved_test_machines"]

    print("Training device:", device)

    for index, machine in enumerate(machines, 1):

        print(

            f"\nMachine {index}/{len(machines)}: {machine}"
        )

        train_machine(machine, device)

    print("\nHeld-out model training completed.")

    print("Machines:", len(machines))

    print("Detectors:", len(machines) * 3)


if __name__ == "__main__":

    main()
