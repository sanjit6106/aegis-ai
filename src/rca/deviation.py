import numpy as np
import pandas as pd


class DeviationAnalyzer:

    def __init__(self, threshold=3.5):

        self.threshold = threshold

    def analyze(self, reference, observation):

        median = reference.median()

        mad = (
            reference - median
        ).abs().median()

        scale = 1.4826 * mad

        fallback = reference.std(ddof=0)

        scale = scale.where(
            scale > 1e-8,
            fallback
        )

        scale = scale.where(
            scale > 1e-8,
            1e-8
        )

        scores = (
            observation - median
        ) / scale

        results = []

        for metric in observation.index:

            score = float(scores[metric])

            results.append({
                "metric": metric,
                "observed_value": float(
                    observation[metric]
                ),
                "reference_median": float(
                    median[metric]
                ),
                "deviation_score": score,
                "absolute_deviation": abs(score),
                "is_abnormal": bool(
                    abs(score) >= self.threshold
                ),
                "direction": (
                    "above_baseline"
                    if score > 0
                    else "below_baseline"
                    if score < 0
                    else "unchanged"
                )
            })

        return pd.DataFrame(results).sort_values(
            "absolute_deviation",
            ascending=False
        ).reset_index(drop=True)
