import numpy as np
import torch


class EnsembleExplainer:

    def __init__(self, detector):

        self.detector = detector

    @staticmethod
    def residual_rows(
        observed,
        expected,
        columns
    ):

        errors = (
            observed - expected
        ) ** 2

        total = float(errors.sum())

        rows = []

        for index, metric in enumerate(columns):

            error = float(errors[index])

            rows.append({
                "metric": metric,
                "observed_normalized": float(
                    observed[index]
                ),
                "expected_normalized": float(
                    expected[index]
                ),
                "squared_error": error,
                "contribution_percent": (
                    100 * error / total
                    if total > 0
                    else 0.0
                )
            })

        return sorted(
            rows,
            key=lambda row: row["squared_error"],
            reverse=True
        )

    @torch.inference_mode()
    def explain(self, history, prediction):

        length = self.detector.sequence_length

        if len(history) < length + 1:
            raise ValueError(
                "Insufficient explanation history"
            )

        if int(history.index[-1]) != int(
            prediction["time_step"]
        ):
            raise ValueError(
                "Explanation time-step mismatch"
            )

        window = history.iloc[-(length + 1):]

        normalized = (
            self.detector.neural_preprocessor
            .transform(window)
        )

        current = torch.from_numpy(
            normalized[-1:]
        )

        sequence = torch.from_numpy(
            normalized[:-1][None, :, :]
        )

        reconstructed = (
            self.detector.autoencoder(current)
            .numpy()[0]
        )

        forecast = (
            self.detector.lstm(sequence)
            .numpy()[0]
        )

        observed = normalized[-1]

        columns = list(history.columns)

        reconstruction = self.residual_rows(
            observed,
            reconstructed,
            columns
        )

        forecasting = self.residual_rows(
            observed,
            forecast,
            columns
        )

        contributions = []

        for name, weight in (
            self.detector.ensemble.weights.items()
        ):

            score = prediction[
                "detector_scores"
            ][name]

            contributions.append({
                "detector": name,
                "weight": float(weight),
                "calibrated_score": float(score),
                "weighted_contribution": float(
                    weight * score
                )
            })

        return {
            "method": "ensemble_residual_analysis",
            "machine": prediction["machine"],
            "time_step": prediction["time_step"],
            "ensemble_score": prediction[
                "anomaly_score"
            ],
            "detector_contributions": contributions,
            "reconstruction_residuals": reconstruction,
            "forecasting_residuals": forecasting,
            "limitations": [
                "Residuals are not causal explanations.",
                "Metrics have anonymous identifiers.",
                "Isolation Forest score has no direct "
                "feature attribution in this implementation.",
                "Calibrated scores are not incident "
                "probabilities."
            ]
        }
