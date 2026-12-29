import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2/heldout"

FIGURE_DIR = ROOT / "reports/figures"


def save(name):

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / name,

        dpi=160
    )

    plt.close()


def main():

    FIGURE_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    comparison = pd.read_csv(

        REPORT_DIR / "final_comparison.csv"
    )

    machines = pd.read_csv(

        REPORT_DIR / "per_machine_results.csv"
    )

    runtime = pd.read_csv(

        REPORT_DIR / "runtime_benchmark.csv"
    )

    results = json.loads(

        (REPORT_DIR / "final_results.json").read_text()
    )

    # Figure 1: validation versus held-out performance.

    comparison["group"] = (

        comparison["split"]

        + " "

        + comparison["aggregation"]
    )

    comparison.set_index("group")[

        ["precision", "recall", "f1_score", "event_recall"]

    ].plot(

        kind="bar",

        figsize=(11, 6)
    )

    plt.ylabel("Score")

    plt.title("Validation vs Held-out Performance")

    plt.ylim(0, 1)

    plt.xticks(rotation=15)

    save("heldout_comparison.png")

    # Figure 2: per-machine performance.

    machines.set_index("machine")[

        ["precision", "recall", "f1_score"]

    ].plot(

        kind="bar",

        figsize=(11, 6)
    )

    plt.ylabel("Score")

    plt.title("Held-out Machine Performance")

    plt.xticks(rotation=20)

    save("heldout_machine_performance.png")

    # Figure 3: event coverage.

    machines.set_index("machine")[

        ["detected_events", "missed_events"]

    ].plot(

        kind="bar",

        stacked=True,

        figsize=(10, 6)
    )

    plt.ylabel("Anomaly events")

    plt.title("Detected and Missed Events")

    plt.xticks(rotation=20)

    save("heldout_event_coverage.png")

    # Figure 4: inference latency.

    runtime.set_index("machine")[

        ["mean_latency_ms", "p95_latency_ms"]

    ].plot(

        kind="bar",

        figsize=(10, 6)
    )

    plt.axhline(

        100,

        linestyle="--",

        label="Latency target"
    )

    plt.ylabel("Milliseconds")

    plt.title("Single-observation CPU Inference")

    plt.legend()

    plt.xticks(rotation=20)

    save("heldout_latency.png")

    # Figure 5: acceptance criteria.

    checks = results["acceptance"]["checks"]

    names = list(checks)

    passed = [

        int(checks[name]["passed"])

        for name in names
    ]

    plt.figure(figsize=(10, 7))

    plt.barh(

        names,

        [1] * len(names),

        color=[

            "seagreen" if value else "indianred"

            for value in passed
        ]
    )

    plt.xlim(0, 1)

    plt.xticks([])

    plt.title("Held-out Acceptance Criteria")

    for index, value in enumerate(passed):

        plt.text(

            0.5,

            index,

            "PASS" if value else "FAIL",

            ha="center",

            va="center",

            color="white"
        )

    save("heldout_acceptance.png")

    print("Generated five held-out evaluation figures.")


if __name__ == "__main__":

    main()
