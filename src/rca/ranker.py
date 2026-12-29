import numpy as np
import pandas as pd


class RootCauseRanker:

    def __init__(self):

        self.weights = {
            "shap": 0.40,
            "deviation": 0.30,
            "reconstruction": 0.20,
            "temporal": 0.10
        }

    @staticmethod
    def normalize(values):

        values = np.asarray(
            values,
            dtype=float
        )

        maximum = values.max()

        if maximum <= 0:
            return np.zeros_like(values)

        return values / maximum

    def rank(
        self,
        deviations,
        temporal,
        evidence
    ):

        shap_values = {
            item["metric"]: max(
                item["net_contribution"], 0.0
            )
            for item in evidence[
                "feature_attribution"
            ]["top_metrics"]
        }

        reconstruction = evidence.get(
            "current_anomaly_evidence"
        )

        reconstruction_values = {}

        if reconstruction:

            reconstruction_values = {
                item["metric"]:
                    item["reconstruction_error"]
                for item in reconstruction[
                    "top_contributors"
                ]
            }

        temporal_values = {
            item["metric"]: max(
                item["lead_steps"] or 0,
                0
            )
            for item in temporal
        }

        df = deviations.copy()

        df["shap"] = df["metric"].map(
            shap_values
        ).fillna(0.0)

        df["deviation"] = np.log1p(
            df["absolute_deviation"]
        )

        df["reconstruction"] = df[
            "metric"
        ].map(
            reconstruction_values
        ).fillna(0.0)

        df["temporal"] = df["metric"].map(
            temporal_values
        ).fillna(0.0)

        df["hypothesis_score"] = 0.0

        active_weight = 0.0

        for signal, weight in self.weights.items():

            if df[signal].max() <= 0:
                continue

            normalized = self.normalize(
                df[signal]
            )

            df[f"{signal}_normalized"] = normalized

            df["hypothesis_score"] += (
                weight * normalized
            )

            active_weight += weight

        if active_weight > 0:

            df["hypothesis_score"] /= active_weight

        df["hypothesis_score"] *= 100

        df = df.sort_values(
            "hypothesis_score",
            ascending=False
        ).reset_index(drop=True)

        df.insert(
            0,
            "rank",
            np.arange(1, len(df) + 1)
        )

        return df
