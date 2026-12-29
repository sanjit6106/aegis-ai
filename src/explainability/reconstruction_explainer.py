import joblib
import torch
import numpy as np

from pathlib import Path

from src.detection.autoencoder import Autoencoder


ROOT = Path(__file__).resolve().parents[2]


class ReconstructionExplainer:

    def __init__(self):

        model_dir = ROOT / "models/smd"

        self.preprocessor = joblib.load(
            model_dir / "preprocessor.joblib"
        )

        checkpoint = torch.load(
            model_dir / "autoencoder.pt",
            map_location="cpu",
            weights_only=True
        )

        self.model = Autoencoder(
            input_dim=checkpoint["input_dim"],
            latent_dim=checkpoint["latent_dim"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.threshold = checkpoint["threshold"]

    @torch.no_grad()
    def explain(self, observation, top_k=10):

        features = (
            self.preprocessor.get_selected_features(
                observation.columns
            )
        )

        processed = self.preprocessor.transform(
            observation
        )

        tensor = torch.as_tensor(
            processed,
            dtype=torch.float32
        )

        reconstructed = self.model(tensor)

        errors = (
            (tensor - reconstructed) ** 2
        ).numpy()[0]

        total_error = float(errors.sum())

        anomaly_score = float(errors.mean())

        indices = np.argsort(
            errors
        )[::-1][:top_k]

        evidence = []

        for index in indices:

            contribution = (
                float(errors[index])
                / max(total_error, 1e-12)
            ) * 100

            evidence.append({
                "metric": features[index],
                "observed_value": float(
                    tensor[0, index]
                ),
                "reconstructed_value": float(
                    reconstructed[0, index]
                ),
                "reconstruction_error": float(
                    errors[index]
                ),
                "contribution_percent": contribution
            })

        return {
            "anomaly_score": anomaly_score,
            "threshold": float(self.threshold),
            "is_anomaly": bool(
                anomaly_score > self.threshold
            ),
            "top_contributors": evidence
        }
