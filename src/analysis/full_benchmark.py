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

    files = [
        "baseline_predictions.csv",
        "autoencoder_predictions.csv",
        "temporal_predictions.csv",
        "lstm_predictions.csv"
    ]

    df = pd.read_csv(METRIC_DIR / files[0])

    for filename in files[1:]:

        other = pd.read_csv(
            METRIC_DIR / filename
        )

        df = df.merge(
            other,
            on=["time_step", "actual_anomaly"],
            validate="one_to_one"
        )

    models = {
        "Z-score": "zscore",
        "Isolation Forest": "isolation_forest",
        "Autoencoder": "autoencoder",
        "Temporal IF": "temporal",
        "LSTM": "lstm"
    }

    results = {}

    for name, prefix in models.items():

        results[name] = evaluate_model(
            df["actual_anomaly"],
            df[f"{prefix}_prediction"],
            df[f"{prefix}_score"]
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

    print("\n========== FULL MODEL BENCHMARK ==========")

    print("Common test samples:", len(df))

    print(comparison[columns].round(4))

    comparison.to_csv(
        METRIC_DIR / "full_benchmark.csv"
    )

    comparison[columns].plot(
        kind="bar",
        figsize=(15, 8)
    )

    plt.title("Aegis AI - Five Model Benchmark")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "full_benchmark.png",
        dpi=150
    )

    plt.close()

    history = pd.read_csv(
        METRIC_DIR / "lstm_history.csv"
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
    plt.ylabel("Forecast loss")
    plt.title("LSTM Learning Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "lstm_learning_curve.png",
        dpi=150
    )

    plt.close()

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
