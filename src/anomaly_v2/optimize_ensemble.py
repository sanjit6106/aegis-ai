import json
import time

import numpy as np
import pandas as pd

from pathlib import Path

from src.optimization.splits import (
    TRAIN_MACHINES,
    VALIDATION_MACHINES,
    TEST_MACHINES
)

from src.anomaly_v2.ensemble import (
    WeightedEnsemble,
    generate_candidates
)

from src.anomaly_v2.alert_policy import AlertPolicy

from src.anomaly_v2.ensemble_loader import (
    EnsembleDataLoader
)

from src.anomaly_v2.metrics import (
    evaluate_anomalies
)


ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = ROOT / "reports/anomaly_v2/ensemble"

MODEL_DIR = ROOT / "models/anomaly_v2/ensemble"

THRESHOLDS = [
    0.90, 0.93, 0.95, 0.97,
    0.98, 0.985, 0.99, 0.995,
    0.999, 1.0
]

PERSISTENCE_VALUES = [1, 2, 3, 5]

SEVERE_THRESHOLDS = [None, 0.999, 1.0]

MAX_FPR = 0.02

TOP_K = 50


def safe_divide(a, b):

    return float(a / b) if b else 0.0


def fast_metrics(labels, predictions):

    positive = labels == 1

    negative = ~positive

    alerts = predictions == 1

    tp = int(np.sum(positive & alerts))

    fp = int(np.sum(negative & alerts))

    fn = int(np.sum(positive & ~alerts))

    tn = int(np.sum(negative & ~alerts))

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return {

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "false_positive_rate": (
            safe_divide(fp, fp + tn)
        )
    }


def macro_average(results):

    output = {}

    for key in results[0]:

        values = [

            row[key]

            for row in results

            if row[key] is not None

            and np.isfinite(row[key])
        ]

        output[key] = (

            float(np.mean(values))

            if values else None
        )

    return output


def build_score_cache(dataset, weights):

    ensemble = WeightedEnsemble(weights)

    return {

        machine: ensemble.score(data["scores"])

        for machine, data in dataset.items()
    }


def evaluate_configuration(
    dataset,
    score_cache,
    threshold,
    persistence,
    severe_threshold,
    detailed=False
):

    results = []

    for machine, data in dataset.items():

        scores = score_cache[machine]

        policy = AlertPolicy(

            threshold=threshold,

            persistence=persistence,

            severe_threshold=severe_threshold
        )

        predictions = policy.apply(scores)

        if detailed:

            metrics = evaluate_anomalies(

                data["labels"],

                predictions,

                scores
            )

        else:

            metrics = fast_metrics(

                data["labels"],

                predictions
            )

        results.append(metrics)

    return macro_average(results)


def search_configurations(dataset):

    candidates = generate_candidates()

    rows = []

    config_id = 0

    start = time.perf_counter()

    for index, (name, weights) in enumerate(

        candidates.items(), 1
    ):

        score_cache = build_score_cache(

            dataset,

            weights
        )

        for threshold in THRESHOLDS:

            for persistence in PERSISTENCE_VALUES:

                for severe in SEVERE_THRESHOLDS:

                    if severe is not None:

                        if severe < threshold:

                            continue

                        # Immediate alerts add no
                        # benefit when persistence=1.

                        if persistence == 1:

                            continue

                    metrics = evaluate_configuration(

                        dataset,

                        score_cache,

                        threshold,

                        persistence,

                        severe
                    )

                    config_id += 1

                    rows.append({

                        "config_id": config_id,

                        "candidate": name,

                        "weights": json.dumps(
                            weights
                        ),

                        "detector_count": len(weights),

                        "threshold": threshold,

                        "persistence": persistence,

                        "severe_threshold": severe,

                        **metrics,

                        "constraint_satisfied": (

                            metrics[
                                "false_positive_rate"
                            ] <= MAX_FPR
                        )
                    })

        print(

            f"[{index}/{len(candidates)}] "

            f"{name} | "

            f"Configurations: {len(rows)}",

            flush=True
        )

    frame = pd.DataFrame(rows)

    frame = frame.sort_values(

        [
            "constraint_satisfied",
            "f1_score",
            "false_positive_rate",
            "detector_count",
            "config_id"
        ],

        ascending=[
            False, False, True, True, True
        ]
    )

    print(

        "Search duration:",

        round(time.perf_counter() - start, 2),

        "seconds"
    )

    return frame


def unpack_configuration(row):

    severe = row["severe_threshold"]

    return {

        "weights": json.loads(row["weights"]),

        "threshold": float(row["threshold"]),

        "persistence": int(row["persistence"]),

        "severe_threshold": (

            None

            if pd.isna(severe)

            else float(severe)
        )
    }


def detailed_evaluation(dataset, search):

    feasible = search.loc[

        search["constraint_satisfied"]

        & (search["f1_score"] > 0)
    ]

    if feasible.empty:

        return pd.DataFrame()

    shortlist = feasible.head(TOP_K)

    # Always retain the strongest eligible
    # individual configuration for comparison.

    individuals = feasible.loc[

        feasible["detector_count"] == 1

    ].drop_duplicates("candidate")

    shortlist = pd.concat(

        [shortlist, individuals],

        ignore_index=True

    ).drop_duplicates("config_id")

    results = []

    for _, row in shortlist.iterrows():

        config = unpack_configuration(row)

        scores = build_score_cache(

            dataset,

            config["weights"]
        )

        metrics = evaluate_configuration(

            dataset,

            scores,

            config["threshold"],

            config["persistence"],

            config["severe_threshold"],

            detailed=True
        )

        results.append({

            "config_id": int(row["config_id"]),

            "candidate": row["candidate"],

            "weights": row["weights"],

            "detector_count": int(
                row["detector_count"]
            ),

            "threshold": config["threshold"],

            "persistence": config["persistence"],

            "severe_threshold": config[
                "severe_threshold"
            ],

            **metrics
        })

    return pd.DataFrame(results).sort_values(

        [
            "f1_score",
            "false_positive_rate",
            "detector_count",
            "config_id"
        ],

        ascending=[False, True, True, True]
    )


def save_json(path, data):

    with open(path, "w") as file:

        json.dump(

            data,

            file,

            indent=4,

            allow_nan=False
        )


def save_champion_predictions(
    dataset,
    config,
    split
):

    ensemble = WeightedEnsemble(

        config["weights"]
    )

    frames = []

    machine_metrics = []

    for machine, data in dataset.items():

        scores = ensemble.score(

            data["scores"]
        )

        policy = AlertPolicy(

            threshold=config["threshold"],

            persistence=config["persistence"],

            severe_threshold=config[
                "severe_threshold"
            ]
        )

        predictions = policy.apply(scores)

        metrics = evaluate_anomalies(

            data["labels"],

            predictions,

            scores
        )

        machine_metrics.append({

            "machine": machine,

            **metrics
        })

        frame = pd.DataFrame({

            "machine": machine,

            "time_step": data["time_steps"],

            "actual_anomaly": data["labels"],

            "ensemble_score": scores,

            "prediction": predictions
        })

        frames.append(frame)

    pd.concat(

        frames,

        ignore_index=True

    ).to_parquet(

        REPORT_DIR
        / f"champion_{split}_predictions.parquet",

        index=False
    )

    pd.DataFrame(machine_metrics).to_csv(

        REPORT_DIR
        / f"champion_{split}_per_machine.csv",

        index=False
    )

    metrics = macro_average([

        {

            key: value

            for key, value in row.items()

            if key != "machine"
        }

        for row in machine_metrics
    ])

    return metrics


def main():

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    MODEL_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    loader = EnsembleDataLoader()

    validation = loader.load("validation")

    print("Validation machines:", len(validation))

    print(

        "Candidate weight configurations:",

        len(generate_candidates())
    )

    search = search_configurations(validation)

    search.to_csv(

        REPORT_DIR / "ensemble_search.csv",

        index=False
    )

    detailed = detailed_evaluation(

        validation,

        search
    )

    detailed.to_csv(

        REPORT_DIR / "ensemble_shortlist.csv",

        index=False
    )

    if detailed.empty:

        save_json(

            MODEL_DIR / "champion_config.json",

            {

                "champion": None,

                "reason": "No useful feasible model",

                "deployment_approved": False
            }
        )

        print("No eligible champion found.")

        return

    champion = detailed.iloc[0]

    config = unpack_configuration(champion)

    validation_metrics = save_champion_predictions(

        validation,

        config,

        "validation"
    )

    # Development results are diagnostic only.
    # They cannot change the selected champion.

    development = loader.load("development")

    development_metrics = save_champion_predictions(

        development,

        config,

        "development"
    )

    best_individual = detailed.loc[

        detailed["detector_count"] == 1

    ]

    individual_f1 = (

        float(best_individual.iloc[0]["f1_score"])

        if not best_individual.empty

        else None
    )

    checks = {

        "precision": (
            validation_metrics["precision"] >= 0.60
        ),

        "recall": (
            validation_metrics["recall"] >= 0.70
        ),

        "f1_score": (
            validation_metrics["f1_score"] >= 0.65
        ),

        "roc_auc": (

            validation_metrics["roc_auc"] is not None

            and validation_metrics["roc_auc"] >= 0.85
        ),

        "event_recall": (

            validation_metrics["event_recall"]
            is not None

            and validation_metrics["event_recall"]
            >= 0.80
        ),

        "false_positive_rate": (

            validation_metrics["false_positive_rate"]
            <= MAX_FPR
        )
    }

    final_config = {

        "version": "2.0",

        "champion": champion["candidate"],

        "config_id": int(champion["config_id"]),

        **config,

        "selection_metric": "validation_macro_f1",

        "maximum_macro_fpr": MAX_FPR,

        "warmup_observations": 30,

        "development_machines": TRAIN_MACHINES,

        "validation_machines": VALIDATION_MACHINES,

        "reserved_test_machines": TEST_MACHINES,

        "validation_metrics": validation_metrics,

        "development_metrics": development_metrics,

        "best_individual_f1": individual_f1,

        "f1_gain_over_best_individual": (

            validation_metrics["f1_score"]
            - individual_f1

            if individual_f1 is not None

            else None
        ),

        "acceptance_checks": checks,

        "criteria_passed": sum(checks.values()),

        "criteria_total": len(checks),

        "held_out_evaluation_completed": False,

        "deployment_approved": False
    }

    save_json(

        MODEL_DIR / "champion_config.json",

        final_config
    )

    save_json(

        REPORT_DIR / "ensemble_results.json",

        final_config
    )

    print("\n========== CHAMPION ==========")

    print(

        json.dumps(

            final_config,

            indent=4
        )
    )

    print(

        "\nTotal configurations:",

        len(search)
    )

    print(

        "Feasible configurations:",

        int(search["constraint_satisfied"].sum())
    )

    print("Deployment approved: False")


if __name__ == "__main__":

    main()
