from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/raw/system_metrics.csv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="darkgrid")


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Telemetry dataset not found. Run the collector first."
        )

    df = pd.read_csv(DATA_PATH)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce"
    )

    return df.sort_values("timestamp").reset_index(drop=True)


def inspect_data(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("Dataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATES ==========")
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate timestamps:", df["timestamp"].duplicated().sum())

    print("\n========== STATISTICS ==========")
    print(df.describe().round(2))

    print("\n========== COLLECTION PERIOD ==========")
    print("Start:", df["timestamp"].min())
    print("End:", df["timestamp"].max())

    duration = (
        df["timestamp"].max()
        - df["timestamp"].min()
    )

    print("Duration:", duration)

    print("\nMedian sampling interval:")
    print(df["timestamp"].diff().dt.total_seconds().median())

    df.describe().to_csv(
        REPORT_DIR / "dataset_statistics.csv"
    )

    df.isnull().sum().to_csv(
        REPORT_DIR / "missing_values.csv",
        header=["missing_count"]
    )


def plot_system_metrics(df):

    columns = [
        "cpu_percent",
        "memory_percent",
        "disk_percent",
        "process_count",
        "load_avg_1m"
    ]

    fig, axes = plt.subplots(
        len(columns),
        1,
        figsize=(15, 14),
        sharex=True
    )

    for ax, column in zip(axes, columns):

        ax.plot(
            df["timestamp"],
            df[column],
            linewidth=1
        )

        ax.set_title(column)
        ax.set_ylabel(column)

    fig.suptitle("Aegis AI - System Telemetry")

    fig.autofmt_xdate()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "system_metrics.png",
        dpi=150
    )

    plt.close()


def plot_network_disk(df):

    columns = [
        "disk_read_bps",
        "disk_write_bps",
        "network_sent_bps",
        "network_recv_bps"
    ]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(15, 12),
        sharex=True
    )

    for ax, column in zip(axes, columns):

        ax.plot(
            df["timestamp"],
            df[column] / 1024
        )

        ax.set_title(column)
        ax.set_ylabel("KiB/s")

    fig.autofmt_xdate()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "network_disk.png",
        dpi=150
    )

    plt.close()


def plot_correlation(df):

    numeric_df = df.select_dtypes(include="number")

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title("Telemetry Feature Correlation")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_matrix.png",
        dpi=150
    )

    plt.close()


def plot_distributions(df):

    columns = [
        "cpu_percent",
        "memory_percent",
        "load_avg_1m",
        "process_count"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for ax, column in zip(axes.flatten(), columns):

        sns.histplot(
            df[column],
            kde=True,
            ax=ax
        )

        ax.set_title(column)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "feature_distributions.png",
        dpi=150
    )

    plt.close()


def main():

    print("Aegis AI - Exploratory Data Analysis")

    df = load_data()

    if df.empty:
        raise ValueError("Telemetry dataset is empty.")

    inspect_data(df)

    plot_system_metrics(df)
    plot_network_disk(df)
    plot_correlation(df)
    plot_distributions(df)

    print("\n========== EDA COMPLETED ==========")
    print("Reports saved to:", REPORT_DIR)
    print("Figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    main()
