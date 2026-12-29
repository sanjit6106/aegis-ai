from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.evaluation.metrics import evaluate_model


ROOT = Path(__file__).resolve().parents[2]

METRIC_DIR = ROOT / "reports/metrics"
FIGURE_DIR = ROOT / "reports/figures"


def main():

    baseline = pd.read_csv(
        METRIC_DIR / "baseline_predictions.csv"
    )

    autoencoder = pd.read_csv(
        METRIC_DIR / "autoencoder_predictions.csv"
    )

    temporal = pd.read_csv(
        METRIC_DIR / "temporal_predictions.csv"
    )

    df = baseline.merge(
        autoencoder,
        on=["time_step", "actual_anomaly"],
        validate="one_to_one"
    ).merge(
        temporal,
        on=["time_step", "actual_anomaly"],
        validate="one_to_one"
    )

    if len(df) != len(temporal):
        raise ValueError("Prediction alignment mismatch")

    models = {
        "Z-score": (
            "zscore_prediction",
            "zscore_score"
        ),

        "Isolation Forest": (
            "isolation_forest_prediction",
            "isolation_forest_score"
        ),

        "Autoencoder": (
            "autoencoder_prediction",
            "autoencoder_score"
        ),

        "Temporal Isolation Forest": (
            "temporal_prediction",
            "temporal_score"
        )
    }

    results = {}

    for name, (prediction, score) in models.items():

        results[name] = evaluate_model(
            df["actual_anomaly"],
            df[prediction],
            df[score]
        )

    comparison = pd.DataFrame(results).T

    columns = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "false_positive_rate"
    ]

    print("\n========== FAIR MODEL COMPARISON ==========")

    print("Common test samples:", len(df))

    print(comparison[columns].round(4))

    comparison.to_csv(
        METRIC_DIR / "temporal_model_comparison.csv"
    )

    comparison[columns].plot(
        kind="bar",
        figsize=(14, 8)
    )

    plt.title("Aegis AI - Temporal Model Benchmark")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "temporal_model_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nComparison completed.")


if __name__ == "__main__":
    main()
