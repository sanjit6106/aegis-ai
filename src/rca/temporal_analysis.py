import numpy as np
import pandas as pd


class TemporalAnalyzer:

    def __init__(
        self,
        threshold=3.5,
        persistence=3
    ):

        self.threshold = threshold
        self.persistence = persistence

    def analyze(
        self,
        reference,
        history,
        incident_step
    ):

        median = reference.median()

        mad = (
            reference - median
        ).abs().median()

        scale = 1.4826 * mad

        scale = scale.where(
            scale > 1e-8,
            reference.std(ddof=0)
        )

        scale = scale.where(
            scale > 1e-8,
            1e-8
        )

        deviations = (
            (history - median) / scale
        ).abs()

        results = []

        for metric in history.columns:

            abnormal = (
                deviations[metric]
                >= self.threshold
            ).astype(int)

            persistent = (
                abnormal.rolling(
                    self.persistence,
                    min_periods=self.persistence
                ).sum()
                >= self.persistence
            )

            detected = persistent[
                persistent
            ].index.to_numpy()

            if len(detected) > 0:

                first_step = int(
                    detected[0]
                    - self.persistence + 1
                )

                lead = int(
                    incident_step - first_step
                )

            else:

                first_step = None
                lead = None

            results.append({
                "metric": metric,
                "first_deviation_step": first_step,
                "lead_steps": lead,
                "abnormal_observations": int(
                    abnormal.sum()
                ),
                "maximum_deviation": float(
                    deviations[metric].max()
                ),
                "persistent_deviation": bool(
                    len(detected) > 0
                )
            })

        return results
