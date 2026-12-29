import json
import time
import joblib
import torch

import numpy as np

from collections import deque
from pathlib import Path

from src.anomaly_v2.frozen_config import (
    load_frozen,
    sha256_file,
    FROZEN_CONFIG
)

from src.anomaly_v2.neural_models import (
    AutoencoderV2,
    LSTMDetectorV2
)

from src.anomaly_v2.ensemble import WeightedEnsemble

from src.anomaly_v2.alert_policy import AlertPolicy


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/anomaly_v2/heldout"


class RuntimeEnsembleDetector:

    def __init__(self, machine):

        self.machine = machine

        self.config = load_frozen()

        directory = MODEL_DIR / machine

        manifest = json.loads(

            (directory / "training_manifest.json").read_text()
        )

        if manifest["config_sha256"] != sha256_file(
            FROZEN_CONFIG
        ):

            raise RuntimeError("Model configuration mismatch")

        for filename, digest in manifest["artifacts"].items():

            if sha256_file(directory / filename) != digest:

                raise RuntimeError(
                    f"Artifact verification failed: {filename}"
                )

        self.classical_preprocessor = joblib.load(

            directory / "preprocessor.joblib"
        )

        self.neural_preprocessor = joblib.load(

            directory / "neural_preprocessor.joblib"
        )

        self.forest = joblib.load(

            directory / "isolation_forest.joblib"
        )

        self.calibrators = {

            name: joblib.load(

                directory / f"{name}_calibrator.joblib"
            )

            for name in self.config["weights"]
        }

        self.autoencoder = self.load_model(

            directory / "autoencoder_v2.pt",

            AutoencoderV2
        )

        self.lstm = self.load_model(

            directory / "lstm_v2.pt",

            LSTMDetectorV2
        )

        self.sequence_length = self.config[
            "warmup_observations"
        ]

        self.ensemble = WeightedEnsemble(

            self.config["weights"]
        )

        self.policy = AlertPolicy(

            threshold=self.config["threshold"],

            persistence=self.config["persistence"],

            severe_threshold=self.config["severe_threshold"]
        )

        self.reset()

    @staticmethod
    def load_model(path, model_class):

        checkpoint = torch.load(

            path,

            map_location="cpu",

            weights_only=True
        )

        model = model_class(

            **checkpoint["architecture"]
        )

        model.load_state_dict(

            checkpoint["model_state_dict"]
        )

        model.eval()

        return model

    def reset(self):

        self.history = deque(

            maxlen=self.sequence_length
        )

        self.last_step = None

        self.policy.reset()

    @torch.inference_mode()
    def process(self, time_step, observation):

        start = time.perf_counter()

        if (

            self.last_step is not None

            and time_step != self.last_step + 1
        ):

            raise ValueError("Non-consecutive time step")

        observation = np.asarray(

            observation,

            dtype=np.float32
        ).reshape(1, -1)

        neural = self.neural_preprocessor.transform(

            observation
        )

        if len(self.history) < self.sequence_length:

            self.history.append(neural[0].copy())

            self.last_step = time_step

            return None

        classical = self.classical_preprocessor.transform(

            observation
        )

        forest_score = float(

            self.forest.score(classical)[0]
        )

        current = torch.from_numpy(neural)

        reconstructed = self.autoencoder(current)

        reconstruction_error = float(

            ((reconstructed - current) ** 2).mean().item()
        )

        sequence = torch.from_numpy(

            np.stack(self.history)[None, :, :]
        )

        forecast = self.lstm(sequence)

        forecast_error = float(

            ((forecast - current) ** 2).mean().item()
        )

        raw_scores = {

            "isolation_forest": forest_score,

            "autoencoder": reconstruction_error,

            "lstm": forecast_error
        }

        calibrated = {

            name: float(

                self.calibrators[name].transform([score])[0]
            )

            for name, score in raw_scores.items()
        }

        fused = float(

            self.ensemble.score({

                name: [score]

                for name, score in calibrated.items()

            })[0]
        )

        prediction = self.policy.update(fused)

        self.history.append(neural[0].copy())

        self.last_step = time_step

        latency = (

            time.perf_counter() - start
        ) * 1000

        return {

            "machine": self.machine,

            "time_step": int(time_step),

            "detector_scores": calibrated,

            "raw_detector_scores": raw_scores,

            "anomaly_score": fused,

            "anomaly_threshold": self.config["threshold"],

            "is_anomaly": bool(prediction),

            "inference_latency_ms": latency,

            "model_version": "2.0",

            "config_id": self.config["config_id"],

            "deployment_approved": False,

            "automatic_remediation_allowed": False
        }
