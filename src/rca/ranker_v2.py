import numpy as np


class RootCauseRankerV2:

    WEIGHTS = {
        "deviation": 0.35,
        "reconstruction": 0.25,
        "forecasting": 0.25,
        "temporal": 0.15
    }

    @staticmethod
    def normalize(values):

        maximum = max(
            values.values(),
            default=0.0
        )

        if maximum <= 0:

            return {
                key: 0.0
                for key in values
            }

        return {
            key: float(value / maximum)
            for key, value in values.items()
        }

    def rank(
        self,
        deviations,
        temporal,
        explanation
    ):

        deviation_values = {
            row["metric"]: float(
                np.log1p(
                    abs(row["deviation_score"])
                )
            )
            for row in deviations.to_dict(
                orient="records"
            )
        }

        reconstruction_values = {
            row["metric"]: float(
                row["squared_error"]
            )
            for row in explanation[
                "reconstruction_residuals"
            ]
        }

        forecasting_values = {
            row["metric"]: float(
                row["squared_error"]
            )
            for row in explanation[
                "forecasting_residuals"
            ]
        }

        temporal_values = {
            row["metric"]: float(
                np.log1p(
                    row["abnormal_observations"]
                )
            )
            if row["persistent_deviation"]
            else 0.0
            for row in temporal
        }

        sources = {
            "deviation": self.normalize(
                deviation_values
            ),
            "reconstruction": self.normalize(
                reconstruction_values
            ),
            "forecasting": self.normalize(
                forecasting_values
            ),
            "temporal": self.normalize(
                temporal_values
            )
        }

        ranking = []

        for metric in deviation_values:

            components = {
                name: values.get(metric, 0.0)
                for name, values in sources.items()
            }

            score = sum(
                self.WEIGHTS[name] * value
                for name, value in components.items()
            )

            ranking.append({
                "metric": metric,
                "hypothesis_score": float(
                    score * 100
                ),
                "evidence_components": components,
                "diagnostic_status": "unverified_hypothesis"
            })

        ranking.sort(
            key=lambda row: row["hypothesis_score"],
            reverse=True
        )

        for index, row in enumerate(ranking, 1):

            row["rank"] = index

        return ranking
