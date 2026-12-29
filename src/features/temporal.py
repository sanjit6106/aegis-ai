import numpy as np
import pandas as pd


class TemporalFeatureExtractor:

    def __init__(
        self,
        windows=(5, 15, 30),
        lags=(1, 5, 15)
    ):

        self.windows = windows
        self.lags = lags

    def transform(self, df):

        features = [df.copy()]

        for window in self.windows:

            rolling = df.rolling(
                window=window,
                min_periods=window
            )

            features.extend([
                rolling.mean().add_suffix(
                    f"_mean_{window}"
                ),

                rolling.std().add_suffix(
                    f"_std_{window}"
                ),

                rolling.min().add_suffix(
                    f"_min_{window}"
                ),

                rolling.max().add_suffix(
                    f"_max_{window}"
                )
            ])

        for lag in self.lags:

            features.append(
                df.shift(lag).add_suffix(
                    f"_lag_{lag}"
                )
            )

        features.append(
            df.diff().add_suffix("_change")
        )

        result = pd.concat(
            features,
            axis=1
        )

        result = result.replace(
            [np.inf, -np.inf],
            np.nan
        )

        return result.dropna()
