import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/optimization"

FIGURE_DIR = ROOT / "reports/figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def main():

    results = pd.read_csv(
        REPORT_DIR / "validation_comparison.csv"
    )

    predictions = pd.read_parquet(
        REPORT_DIR / "validation_predictions.parquet"
    )

    y_true = predictions["target"]

    models = [
        "logistic_regression",
        "random_forest",
        "xgboost"
    ]

    metrics = [
        "precision",
        "recall",
        "f1_score",
        "average_precision",
        "event_recall"
    ]

    results.set_index("model")[metrics].plot(
        kind="bar",
        figsize=(13, 6)
    )

    plt.title("Aegis AI V2 - Validation Benchmark")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_model_comparison.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for model in models:

        scores = predictions[f"{model}_score"]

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
            label=f"{model} (AP={ap:.4f})"
        )

    plt.axhline(
        y_true.mean(),
        linestyle="--",
        label="Random ranking baseline"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("V2 Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_precision_recall.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(9, 6))

    for model in models:

        scores = predictions[f"{model}_score"]

        fpr, tpr, _ = roc_curve(
            y_true,
            scores
        )

        auc = roc_auc_score(
            y_true,
            scores
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{model} (AUC={auc:.4f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("V2 ROC Curves")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_roc_curves.png",
        dpi=200
    )

    plt.close()

    results.set_index("model")[
        "false_alerts_per_1000"
    ].plot(
        kind="bar",
        figsize=(9, 5)
    )

    plt.axhline(
        10,
        linestyle="--",
        label="False-alert budget"
    )

    plt.ylabel("False positives per 1000 observations")
    plt.title("V2 False-Alert Comparison")
    plt.xticks(rotation=15)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "v2_false_alerts.png",
        dpi=200
    )

    plt.close()

    print("V2 visualization reports generated.")


if __name__ == "__main__":

    main()
