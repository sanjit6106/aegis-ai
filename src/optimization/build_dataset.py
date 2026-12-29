import json
import numpy as np
import pandas as pd

from pathlib import Path

from src.ingestion.smd_loader import SMDLoader

from src.optimization.features import (
    MachineIndependentFeatures
)

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES,
    TEST_MACHINES
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data/processed/prediction_v2"

REPORT_DIR = ROOT / "reports/optimization"

HORIZON = 10


def build_target(labels, horizon):

    labels = np.asarray(labels)

    onsets = np.flatnonzero(
        (labels[1:] == 1)
        & (labels[:-1] == 0)
    ) + 1

    target = np.zeros(
        len(labels),
        dtype=np.int8
    )

    for onset in onsets:

        start = max(
            0,
            onset - horizon
        )

        target[start:onset] = 1

    return target, onsets


def build_machine(machine, extractor):

    reference, observations, labels = (
        SMDLoader(machine).load()
    )

    features = extractor.transform(
        reference,
        observations
    )

    target, onsets = build_target(
        labels,
        HORIZON
    )

    indices = features.index.to_numpy()

    valid = (
        (labels[indices] == 0)
        & (
            indices
            < len(labels) - HORIZON
        )
    )

    features = features.loc[
        indices[valid]
    ].copy()

    indices = features.index.to_numpy()

    features.insert(
        0,
        "machine",
        machine
    )

    features.insert(
        1,
        "time_step",
        indices
    )

    features["target"] = target[indices]

    stats = {
        "machine": machine,
        "original_observations": len(labels),
        "usable_observations": len(features),
        "positive_samples": int(
            features["target"].sum()
        ),
        "negative_samples": int(
            (features["target"] == 0).sum()
        ),
        "incident_onsets": len(onsets)
    }

    return features, stats, onsets


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    extractor = MachineIndependentFeatures()

    # Keep final test labels and features untouched
    # until the model and threshold are frozen.

    splits = {
        "train": TRAIN_MACHINES,
        "validation": VALIDATION_MACHINES
    }

    statistics = []

    onset_registry = {}

    feature_columns = None

    for split, machines in splits.items():

        print(f"\n========== {split.upper()} ==========")

        split_dir = OUTPUT_DIR / split

        split_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        total_rows = 0
        total_positive = 0

        for machine in machines:

            frame, stats, onsets = build_machine(
                machine,
                extractor
            )

            frame.to_parquet(
                split_dir / f"{machine}.parquet",
                index=False,
                compression="snappy"
            )

            columns = [
                column
                for column in frame.columns
                if column not in (
                    "machine",
                    "time_step",
                    "target"
                )
            ]

            if feature_columns is None:

                feature_columns = columns

            elif columns != feature_columns:

                raise ValueError(
                    "Feature schema mismatch"
                )

            stats["split"] = split

            statistics.append(stats)

            onset_registry[machine] = (
                onsets.tolist()
            )

            total_rows += len(frame)

            total_positive += stats[
                "positive_samples"
            ]

            print(
                f"{machine} | "
                f"Rows: {len(frame):,} | "
                f"Positive: "
                f"{stats['positive_samples']:,} | "
                f"Incidents: "
                f"{stats['incident_onsets']}"
            )

            del frame

        print(
            f"\n{split} total rows:",
            f"{total_rows:,}"
        )

        print(
            f"{split} positive samples:",
            f"{total_positive:,}"
        )

        if total_rows:

            print(
                "Positive ratio:",
                f"{total_positive / total_rows:.4%}"
            )

        if total_positive == 0:

            raise ValueError(
                f"No positive samples in {split}"
            )

    pd.DataFrame(statistics).to_csv(
        REPORT_DIR / "dataset_statistics.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "incident_onsets.json",
        "w"
    ) as file:

        json.dump(
            onset_registry,
            file,
            indent=4
        )

    config = {
        "version": "2.0",
        "prediction_horizon": HORIZON,
        "rolling_windows": list(
            extractor.windows
        ),
        "feature_count": len(
            feature_columns
        ),
        "feature_columns": feature_columns,
        "training_machines": TRAIN_MACHINES,
        "validation_machines": (
            VALIDATION_MACHINES
        ),
        "reserved_test_machines": TEST_MACHINES
    }

    with open(
        OUTPUT_DIR / "dataset_config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\n========== DATASET COMPLETE ==========")

    print("Training machines:", len(TRAIN_MACHINES))

    print(
        "Validation machines:",
        len(VALIDATION_MACHINES)
    )

    print(
        "Reserved test machines:",
        len(TEST_MACHINES)
    )

    print(
        "Features:",
        len(feature_columns)
    )

    print("Reports:", REPORT_DIR)

    print("Dataset:", OUTPUT_DIR)


if __name__ == "__main__":

    main()
