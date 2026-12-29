import json

from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    precision_recall_curve,
    roc_curve
)


ROOT = Path(__file__).resolve().parents[2]

METRIC_DIR = ROOT / "reports/metrics"
FIGURE_DIR = ROOT / "reports/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="darkgrid")


def main():

    with open(
        METRIC_DIR / "baseline_results.json"
    ) as file:

        results = json.load(file)

    with open(
        METRIC_DIR / "autoencoder_results.json"
    ) as file:

        results["autoencoder"] = json.load(file)

    comparison = pd.DataFrame(results).T

    comparison.to_csv(
        METRIC_DIR / "final_model_comparison.csv"
    )

    columns = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision"
    ]

    print("\n========== MODEL COMPARISON ==========")
    print(comparison[columns].round(4))

    comparison[columns].plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.title("Aegis AI - Model Performance")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "model_comparison.png",
        dpi=150
    )

    plt.close()

    baseline = pd.read_csv(
        METRIC_DIR / "baseline_predictions.csv"
    )

    autoencoder = pd.read_csv(
        METRIC_DIR / "autoencoder_predictions.csv"
    )

    df = baseline.merge(
        autoencoder,
        on=["time_step", "actual_anomaly"],
        validate="one_to_one"
    )

    if len(df) != len(baseline) or len(df) != len(autoencoder):
        raise ValueError("Prediction alignment mismatch")

    labels = df["actual_anomaly"]

    score_columns = {
        "Z-score": "zscore_score",
        "Isolation Forest": "isolation_forest_score",
        "Autoencoder": "autoencoder_score"
    }

    plt.figure(figsize=(9, 7))

    for name, column in score_columns.items():

        precision, recall, _ = precision_recall_curve(
            labels, df[column]
        )

        plt.plot(recall, precision, label=name)

    plt.axhline(
        labels.mean(),
        linestyle="--",
        label="Random baseline"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "precision_recall_curve.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(9, 7))

    for name, column in score_columns.items():

        fpr, tpr, _ = roc_curve(
            labels, df[column]
        )

        plt.plot(fpr, tpr, label=name)

    plt.plot([0, 1], [0, 1], "--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "roc_curve.png",
        dpi=150
    )

    plt.close()

    history = pd.read_csv(
        METRIC_DIR / "autoencoder_history.csv"
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Training loss"
    )

    plt.plot(
        history["epoch"],
        history["validation_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction loss")
    plt.title("Autoencoder Learning Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "autoencoder_learning_curve.png",
        dpi=150
    )

    plt.close()

    print("\nAll comparison reports generated.")


if __name__ == "__main__":
    main()
