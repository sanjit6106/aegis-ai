from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/smd"


class SMDLoader:

    def __init__(self, machine="machine-1-1"):
        self.machine = machine

    def load(self):

        train_path = (
            DATA_DIR / "train" / f"{self.machine}.txt"
        )

        test_path = (
            DATA_DIR / "test" / f"{self.machine}.txt"
        )

        label_path = (
            DATA_DIR / "test_label" / f"{self.machine}.txt"
        )

        train = pd.read_csv(train_path, header=None)
        test = pd.read_csv(test_path, header=None)

        labels = np.loadtxt(
            label_path,
            dtype=int
        ).reshape(-1)

        if train.shape[1] != test.shape[1]:
            raise ValueError("Feature count mismatch")

        if len(test) != len(labels):
            raise ValueError("Test and label length mismatch")

        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid anomaly labels")

        columns = [
            f"metric_{i + 1}"
            for i in range(train.shape[1])
        ]

        train.columns = columns
        test.columns = columns

        return train, test, labels

    def summary(self):

        train, test, labels = self.load()

        print("\n========== SMD DATASET ==========")
        print("Machine:", self.machine)
        print("Training shape:", train.shape)
        print("Testing shape:", test.shape)
        print("Labels shape:", labels.shape)

        print("\n========== DATA QUALITY ==========")
        print("Training missing values:", train.isna().sum().sum())
        print("Testing missing values:", test.isna().sum().sum())

        print("\n========== ANOMALY DISTRIBUTION ==========")
        print("Normal samples:", int((labels == 0).sum()))
        print("Anomaly samples:", int((labels == 1).sum()))
        print("Anomaly percentage:", round(labels.mean() * 100, 2))

        print("\nSMD dataset loaded successfully.")

        return train, test, labels


if __name__ == "__main__":

    loader = SMDLoader()
    loader.summary()
