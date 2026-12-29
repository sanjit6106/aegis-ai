import pandas as pd

from pathlib import Path

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2"


def main():

    results = []

    machines = (

        TRAIN_MACHINES + VALIDATION_MACHINES
    )

    for machine in machines:

        classical = pd.read_parquet(

            REPORT_DIR

            / "predictions"

            / f"{machine}.parquet"
        )

        neural = pd.read_parquet(

            REPORT_DIR

            / "neural_predictions"

            / f"{machine}.parquet"
        )

        neural = neural.drop(

            columns=["split", "actual_anomaly"]
        )

        merged = classical.merge(

            neural,

            on=["machine", "time_step"],

            validate="one_to_one"
        )

        merged = merged.sort_values(

            "time_step"
        )

        merged = merged.dropna(

            subset=["lstm_score"]
        )

        labels = merged[

            "actual_anomaly"

        ].to_numpy()

        for model in [

            "robust_zscore",

            "isolation_forest",

            "autoencoder",

            "lstm"
        ]:

            scores = merged[

                f"{model}_score"

            ].to_numpy()

            for mode in ["raw", "persistent"]:

                predictions = merged[

                    f"{model}_{mode}"

                ].to_numpy(dtype=int)

                metrics = evaluate_anomalies(

                    labels,

                    predictions,

                    scores
                )

                results.append({

                    "machine": machine,

                    "split": merged["split"].iloc[0],

                    "model": model,

                    "mode": mode,

                    "observations": len(labels),

                    **metrics
                })

    frame = pd.DataFrame(results)

    frame.to_csv(

        REPORT_DIR / "aligned_per_machine_results.csv",

        index=False
    )

    columns = [

        "precision",

        "recall",

        "f1_score",

        "roc_auc",

        "average_precision",

        "false_positive_rate",

        "event_recall",

        "event_precision",

        "mean_detection_delay"
    ]

    comparison = frame.groupby(

        ["split", "model", "mode"]

    )[columns].mean().reset_index()

    comparison = comparison.sort_values(

        ["split", "f1_score"],

        ascending=[True, False]
    )

    comparison.to_csv(

        REPORT_DIR / "all_model_comparison.csv",

        index=False
    )

    print("\n========== VALIDATION RANKING ==========")

    print(

        comparison.loc[

            comparison["split"] == "validation"

        ].round(4).to_string(index=False)
    )

    print("\nAll configurations:", len(frame))

    print("Comparison completed.")


if __name__ == "__main__":

    main()
