import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/optimization/final"

FIGURE_DIR = ROOT / "reports/figures"


def main():

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    per_machine = pd.read_csv(
        REPORT_DIR / "per_machine_results.csv"
    )

    offline = per_machine.loc[
        per_machine["evaluation_mode"] == "offline"
    ]

    offline.set_index("machine")[
        [
            "precision",
            "recall",
            "f1_score",
            "event_recall"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Independent Machine Benchmark")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_independent_benchmark.png",
        dpi=200
    )

    plt.close()

    comparison = pd.read_csv(
        REPORT_DIR / "final_comparison.csv"
    )

    comparison.set_index("mode")[
        [
            "precision",
            "recall",
            "f1_score",
            "event_recall",
            "average_precision"
        ]
    ].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Offline vs Operational Evaluation")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_operational_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for mode in ["offline", "operational"]:

        frame = pd.read_parquet(
            REPORT_DIR
            / f"{mode}_predictions.parquet"
        )

        y_true = frame["target"]

        scores = frame["score"]

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                scores
            )
        )

        ap = average_precision_score(
            y_true,
            scores
        )

        plt.plot(
            recall,
            precision,
            label=f"{mode} (AP={ap:.4f})"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Independent Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_final_pr_curve.png",
        dpi=200
    )

    plt.close()

    per_machine.pivot(
        index="machine",
        columns="evaluation_mode",
        values="false_alerts_per_1000"
    ).plot(
        kind="bar",
        figsize=(10, 5)
    )

    plt.axhline(
        10,
        linestyle="--",
        label="False-alert budget"
    )

    plt.title("Independent False-Alert Analysis")
    plt.ylabel("False positives per 1000")
    plt.xticks(rotation=20)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_final_false_alerts.png",
        dpi=200
    )

    plt.close()

    print("Final evaluation plots generated.")


if __name__ == "__main__":

    main()
