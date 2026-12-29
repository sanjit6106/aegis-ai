import numpy as np
import pandas as pd


class MachineIndependentFeatures:

    def __init__(
        self,
        windows=(5, 15, 30, 60)
    ):

        self.windows = windows

        self.minimum_history = max(windows)

    def normalize(self, reference, observations):

        median = reference.median()

        mad = (
            reference - median
        ).abs().median() * 1.4826

        std = reference.std(ddof=0)

        scale = mad.where(
            mad > 1e-6,
            std
        )

        scale = scale.where(
            scale > 1e-6,
            1.0
        )

        normalized = (
            observations - median
        ) / scale

        return normalized.clip(
            lower=-100,
            upper=100
        )

    def transform(
        self,
        reference,
        observations
    ):

        normalized = self.normalize(
            reference,
            observations
        )

        absolute = normalized.abs()

        change = normalized.diff().abs()

        features = pd.DataFrame(
            index=observations.index
        )

        features["mean_deviation"] = (
            absolute.mean(axis=1)
        )

        features["median_deviation"] = (
            absolute.median(axis=1)
        )

        features["max_deviation"] = (
            absolute.max(axis=1)
        )

        features["std_deviation"] = (
            normalized.std(axis=1)
        )

        features["q90_deviation"] = (
            absolute.quantile(0.90, axis=1)
        )

        features["q95_deviation"] = (
            absolute.quantile(0.95, axis=1)
        )

        for threshold in (2, 3, 5, 10):

            features[
                f"abnormal_fraction_{threshold}"
            ] = (
                absolute > threshold
            ).mean(axis=1)

        features["positive_fraction"] = (
            normalized > 0
        ).mean(axis=1)

        features["mean_change"] = (
            change.mean(axis=1)
        )

        features["max_change"] = (
            change.max(axis=1)
        )

        features["std_change"] = (
            change.std(axis=1)
        )

        features["q90_change"] = (
            change.quantile(0.90, axis=1)
        )

        base = features.copy()

        temporal = [base]

        for window in self.windows:

            rolling = base.rolling(
                window=window,
                min_periods=window
            )

            temporal.extend([
                rolling.mean().add_suffix(
                    f"_mean_{window}"
                ),

                rolling.std().add_suffix(
                    f"_std_{window}"
                ),

                rolling.max().add_suffix(
                    f"_max_{window}"
                ),

                base.diff(window).add_suffix(
                    f"_trend_{window}"
                )
            ])

        result = pd.concat(
            temporal,
            axis=1
        )

        result = result.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return result.dropna().astype(
            np.float32
        )
