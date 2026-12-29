import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2/ensemble"

FIGURE_DIR = ROOT / "reports/figures"


def main():

    FIGURE_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    search = pd.read_csv(

        REPORT_DIR / "ensemble_search.csv"
    )

    shortlist = pd.read_csv(

        REPORT_DIR / "ensemble_shortlist.csv"
    )

    with open(

        REPORT_DIR / "ensemble_results.json"

    ) as file:

        results = json.load(file)

    # 1. False-positive rate vs F1.

    feasible = search[
        "constraint_satisfied"
    ].astype(bool)

    plt.figure(figsize=(10, 6))

    plt.scatter(

        search.loc[
            ~feasible,
            "false_positive_rate"
        ] * 100,

        search.loc[
            ~feasible,
            "f1_score"
        ],

        alpha=0.2,

        s=12,

        label="Constraint violated"
    )

    plt.scatter(

        search.loc[
            feasible,
            "false_positive_rate"
        ] * 100,

        search.loc[
            feasible,
            "f1_score"
        ],

        alpha=0.5,

        s=15,

        label="Feasible"
    )

    plt.axvline(

        2,

        linestyle="--",

        label="FPR budget"
    )

    plt.xlabel("Macro false-positive rate (%)")

    plt.ylabel("Macro F1-score")

    plt.title("Ensemble Optimization Search")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "ensemble_search.png",

        dpi=160
    )

    plt.close()

    # 2. Champion weights.

    weights = results["weights"]

    plt.figure(figsize=(8, 5))

    plt.bar(

        list(weights.keys()),

        list(weights.values())
    )

    plt.ylabel("Fusion weight")

    plt.title("Selected Detector Weights")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "ensemble_weights.png",

        dpi=160
    )

    plt.close()

    # 3. Top configurations.

    top = shortlist.head(10).copy()

    names = [

        f"Config {value}"

        for value in top["config_id"]
    ]

    plt.figure(figsize=(10, 6))

    plt.barh(

        names,

        top["f1_score"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Validation macro F1-score")

    plt.title("Top Feasible Configurations")

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "ensemble_top_configs.png",

        dpi=160
    )

    plt.close()

    # 4. Champion performance across machines.

    machines = pd.read_csv(

        REPORT_DIR
        / "champion_validation_per_machine.csv"
    )

    machines.set_index("machine")[

        ["precision", "recall", "f1_score"]

    ].plot(

        kind="bar",

        figsize=(11, 6)
    )

    plt.ylabel("Score")

    plt.title("Champion Per-Machine Performance")

    plt.xticks(rotation=30)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / "ensemble_machine_metrics.png",

        dpi=160
    )

    plt.close()

    print("Generated four ensemble figures.")


if __name__ == "__main__":

    main()
