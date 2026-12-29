from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.ingestion.smd_loader import SMDLoader


ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "reports/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def visualize_anomalies():

    loader = SMDLoader()

    train, test, labels = loader.load()

    anomaly_indices = np.where(labels == 1)[0]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(16, 12),
        sharex=True
    )

    selected_metrics = [
        "metric_1",
        "metric_2",
        "metric_3",
        "metric_4"
    ]

    for ax, metric in zip(axes, selected_metrics):

        values = test[metric].to_numpy()

        ax.plot(
            values,
            linewidth=0.7,
            color="steelblue",
            label="System metric"
        )

        ax.scatter(
            anomaly_indices,
            values[anomaly_indices],
            color="red",
            s=4,
            label="Labelled anomaly"
        )

        ax.set_title(metric)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Time step")

    fig.suptitle(
        "Aegis AI - Server Machine Anomaly Analysis"
    )

    plt.tight_layout()

    output_path = FIGURE_DIR / "smd_anomalies.png"

    plt.savefig(output_path, dpi=150)
    plt.close()

    print("Anomaly visualization saved:", output_path)


if __name__ == "__main__":
    visualize_anomalies()
