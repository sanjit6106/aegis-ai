import numpy as np
import pandas as pd

from pathlib import Path

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES
)

from src.anomaly_v2.ensemble import DETECTORS


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2"


class EnsembleDataLoader:

    def load_machine(self, machine):

        classical = pd.read_parquet(

            REPORT_DIR
            / "predictions"
            / f"{machine}.parquet"
        )

        neural = pd.read_parquet(

            REPORT_DIR
            / "neural_predictions"
            / f"{machine}.parquet"
        )

        merged = classical.merge(

            neural,

            on=["machine", "time_step"],

            suffixes=("", "_neural"),

            validate="one_to_one"
        )

        merged = merged.sort_values(
            "time_step"
        )

        if not np.array_equal(

            merged["actual_anomaly"],

            merged["actual_anomaly_neural"]
        ):

            raise ValueError(
                "Label alignment mismatch"
            )

        merged = merged.loc[
            merged["time_step"] >= 30
        ].reset_index(drop=True)

        if len(merged) == 0:

            raise ValueError("Empty aligned data")

        steps = merged["time_step"].to_numpy()

        if not np.all(np.diff(steps) == 1):

            raise ValueError(
                "Non-consecutive observations"
            )

        scores = {}

        for detector in DETECTORS:

            values = merged[
                f"{detector}_score"
            ].to_numpy(dtype=np.float64)

            if not np.isfinite(values).all():

                raise ValueError(
                    f"Invalid {detector} scores"
                )

            scores[detector] = values

        labels = merged[
            "actual_anomaly"
        ].to_numpy(dtype=np.int8)

        if not np.isin(labels, [0, 1]).all():

            raise ValueError("Invalid labels")

        return {

            "machine": machine,

            "time_steps": steps,

            "labels": labels,

            "scores": scores
        }

    def load(self, split="validation"):

        if split == "validation":

            machines = VALIDATION_MACHINES

        elif split == "development":

            machines = TRAIN_MACHINES

        else:

            raise ValueError(
                "Reserved test access prohibited"
            )

        return {

            machine: self.load_machine(machine)

            for machine in machines
        }
