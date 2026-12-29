import numpy as np
import pandas as pd

from src.ingestion.smd_loader import SMDLoader
from src.features.temporal import TemporalFeatureExtractor


class IncidentPredictionDataset:

    def __init__(self, horizon=10):

        self.horizon = horizon

        self.extractor = TemporalFeatureExtractor(
            windows=(5, 15, 30),
            lags=(1, 5, 15)
        )

    def build(self, machine):

        train, test, labels = SMDLoader(
            machine
        ).load()

        # Machine-specific normalization using
        # only its historical training observations.

        median = train.median()

        scale = (
            train.quantile(0.75)
            - train.quantile(0.25)
        )

        scale = scale.where(
            scale > 1e-8,
            1.0
        )

        normalized = (test - median) / scale

        features = self.extractor.transform(
            normalized
        )

        onsets = np.flatnonzero(
            (labels[1:] == 1)
            & (labels[:-1] == 0)
        ) + 1

        target = np.zeros(
            len(labels),
            dtype=int
        )

        for onset in onsets:

            start = max(
                0,
                onset - self.horizon
            )

            target[start:onset] = 1

        indices = features.index.to_numpy()

        # Exclude observations already anomalous.
        # Exclude the final incomplete future horizon.

        valid = (
            (labels[indices] == 0)
            & (
                indices
                < len(labels) - self.horizon
            )
        )

        features = features.iloc[
            np.flatnonzero(valid)
        ]

        indices = features.index.to_numpy()

        metadata = pd.DataFrame({
            "machine": machine,
            "time_step": indices,
            "target": target[indices]
        })

        return (
            features.reset_index(drop=True),
            target[indices],
            metadata,
            onsets
        )
