import numpy as np
import pandas as pd

from itertools import combinations

from src.anomaly_v2.ensemble import DETECTORS

from src.anomaly_v2.ensemble_loader import (
    EnsembleDataLoader,
    REPORT_DIR
)


def analyze_diversity(dataset):

    results = []

    for machine, data in dataset.items():

        labels = data["labels"]

        scores = data["scores"]

        for first, second in combinations(
            DETECTORS, 2
        ):

            a = scores[first] >= 0.99

            b = scores[second] >= 0.99

            abnormal = labels == 1

            normal = labels == 0

            correlation = pd.Series(

                scores[first]

            ).corr(

                pd.Series(scores[second]),

                method="spearman"
            )

            results.append({

                "machine": machine,

                "detector_a": first,

                "detector_b": second,

                "score_correlation": correlation,

                "disagreement_rate": float(
                    np.mean(a != b)
                ),

                "a_only_true_positives": int(
                    np.sum(a & ~b & abnormal)
                ),

                "b_only_true_positives": int(
                    np.sum(b & ~a & abnormal)
                ),

                "shared_true_positives": int(
                    np.sum(a & b & abnormal)
                ),

                "shared_false_positives": int(
                    np.sum(a & b & normal)
                ),

                "both_missed_anomalies": int(
                    np.sum(~a & ~b & abnormal)
                )
            })

    return pd.DataFrame(results)


def main():

    output = REPORT_DIR / "ensemble"

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = EnsembleDataLoader().load(
        "validation"
    )

    results = analyze_diversity(dataset)

    results.to_csv(

        output / "detector_diversity.csv",

        index=False
    )

    summary = results.groupby(

        ["detector_a", "detector_b"]

    ).agg({

        "score_correlation": "mean",

        "disagreement_rate": "mean",

        "a_only_true_positives": "sum",

        "b_only_true_positives": "sum",

        "shared_true_positives": "sum",

        "shared_false_positives": "sum",

        "both_missed_anomalies": "sum"

    }).reset_index()

    summary.to_csv(

        output / "diversity_summary.csv",

        index=False
    )

    print(
        summary.round(4).to_string(index=False)
    )


if __name__ == "__main__":

    main()
