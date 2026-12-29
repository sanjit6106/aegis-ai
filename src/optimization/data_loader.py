import json
import numpy as np
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/prediction_v2"


class OptimizationDataLoader:

    def __init__(self, negative_ratio=20, seed=42):

        self.negative_ratio = negative_ratio
        self.seed = seed

        with open(
            DATA_DIR / "dataset_config.json"
        ) as file:

            self.config = json.load(file)

        self.features = self.config["feature_columns"]

    def load(self, split, sample=False):

        if split not in ("train", "validation"):
            raise ValueError("Unsupported development split")

        if sample and split != "train":
            raise ValueError("Only training may be sampled")

        key = (
            "training_machines"
            if split == "train"
            else "validation_machines"
        )

        machines = self.config[key]

        rng = np.random.default_rng(self.seed)

        frames = []

        for machine in machines:

            path = (
                DATA_DIR / split / f"{machine}.parquet"
            )

            frame = pd.read_parquet(path)

            if sample:

                positives = frame[
                    frame["target"] == 1
                ]

                negatives = frame[
                    frame["target"] == 0
                ]

                limit = min(
                    len(negatives),
                    self.negative_ratio
                    * max(len(positives), 50)
                )

                selected = rng.choice(
                    len(negatives),
                    size=limit,
                    replace=False
                )

                frame = pd.concat([
                    positives,
                    negatives.iloc[selected]
                ])

            frames.append(frame)

        dataset = pd.concat(
            frames,
            ignore_index=True
        )

        del frames

        dataset = dataset.sort_values(
            ["machine", "time_step"]
        ).reset_index(drop=True)

        X = dataset[self.features].to_numpy(
            dtype=np.float32
        )

        y = dataset["target"].to_numpy(
            dtype=np.int8
        )

        metadata = dataset[
            ["machine", "time_step", "target"]
        ].copy()

        if not np.isfinite(X).all():
            raise ValueError("Invalid feature values")

        if len(np.unique(y)) != 2:
            raise ValueError("Both classes required")

        print(f"\n[{split.upper()}]")

        print("Shape:", X.shape)
        print("Positive:", int(y.sum()))
        print("Negative:", int((y == 0).sum()))
        print("Positive ratio:", round(y.mean(), 6))

        return X, y, metadata
