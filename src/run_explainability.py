import json
import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from xgboost import XGBClassifier

from src.ingestion.smd_loader import SMDLoader

from src.explainability.shap_explainer import (
    IncidentSHAPExplainer
)

from src.explainability.reconstruction_explainer import (
    ReconstructionExplainer
)

from src.explainability.evidence_builder import (
    EvidenceBuilder
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/prediction"
REPORT_DIR = ROOT / "reports/explainability"
FIGURE_DIR = ROOT / "reports/figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\nAEGIS AI - EXPLAINABILITY ENGINE")

    with open(MODEL_DIR / "config.json") as file:

        config = json.load(file)

    # Use development data for explainability.
    machine = config["training_machines"][0]

    threshold = config["threshold"]

    model = XGBClassifier()

    model.load_model(
        MODEL_DIR / "incident_predictor.json"
    )

    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.joblib"
    )

    builder = joblib.load(
        MODEL_DIR / "dataset_builder.joblib"
    )

    X, _, metadata, _ = builder.build(machine)

    feature_names = (
        preprocessor.get_selected_features(
            X.columns
        )
    )

    X_processed = preprocessor.transform(
        X
    ).astype(np.float32)

    scores = model.predict_proba(
        X_processed
    )[:, 1]

    print("Machine:", machine)
    print("Available observations:", len(X))
    print("Selected features:", len(feature_names))

    explainer = IncidentSHAPExplainer(
        model,
        feature_names
    )

    rng = np.random.default_rng(42)

    sample_indices = rng.choice(
        len(X_processed),
        size=min(1000, len(X_processed)),
        replace=False
    )

    sample = X_processed[sample_indices]

    print("\nCalculating global SHAP importance...")

    importance = explainer.global_importance(
        sample
    )

    importance.to_csv(
        REPORT_DIR / "global_feature_importance.csv",
        index=False
    )

    print("\n========== TOP 15 FEATURES ==========")

    print(
        importance.head(15).to_string(
            index=False
        )
    )

    top = importance.head(15)

    plt.figure(figsize=(10, 7))

    plt.barh(
        top["feature"][::-1],
        top["importance"][::-1]
    )

    plt.xlabel("Mean absolute SHAP value")
    plt.title("Aegis AI - Global Feature Importance")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "shap_feature_importance.png",
        dpi=150
    )

    plt.close()

    shap_values = explainer.explain(sample)

    shap.summary_plot(
        shap_values,
        sample,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # Explain the highest-scoring observation.
    index = int(np.argmax(scores))

    observation = X_processed[
        index:index + 1
    ]

    risk_score = float(scores[index])

    time_step = int(
        metadata.iloc[index]["time_step"]
    )

    local_evidence = (
        explainer.local_explanation(
            observation,
            top_k=10
        )
    )

    metric_evidence = (
        explainer.aggregate_metrics(
            observation
        )[:10]
    )

    reconstruction_evidence = None

    # The autoencoder was trained on machine-1-1.
    # Do not apply it to unrelated machines.
    if machine == "machine-1-1":

        _, raw_test, _ = SMDLoader(
            machine
        ).load()

        raw_observation = raw_test.iloc[
            [time_step]
        ]

        reconstruction = ReconstructionExplainer()

        reconstruction_evidence = (
            reconstruction.explain(
                raw_observation
            )
        )

    evidence = EvidenceBuilder.build(
        machine=machine,
        time_step=time_step,
        risk_score=risk_score,
        threshold=threshold,
        horizon=config["horizon"],
        shap_evidence=local_evidence,
        metric_evidence=metric_evidence,
        reconstruction_evidence=reconstruction_evidence
    )

    with open(
        REPORT_DIR / "incident_evidence.json",
        "w"
    ) as file:

        json.dump(
            evidence,
            file,
            indent=4
        )

    pd.DataFrame(local_evidence).to_csv(
        REPORT_DIR / "local_explanation.csv",
        index=False
    )

    pd.DataFrame(metric_evidence).to_csv(
        REPORT_DIR / "metric_contributions.csv",
        index=False
    )

    if reconstruction_evidence is not None:

        pd.DataFrame(
            reconstruction_evidence[
                "top_contributors"
            ]
        ).to_csv(
            REPORT_DIR / "reconstruction_contributions.csv",
            index=False
        )

    print("\n========== INCIDENT EXPLANATION ==========")

    print("Machine:", machine)
    print("Time step:", time_step)
    print("Risk score:", round(risk_score, 4))
    print("Threshold:", round(threshold, 4))

    print("\nTop contributing metrics:")

    print(
        pd.DataFrame(metric_evidence)
        .round(4)
        .to_string(index=False)
    )

    print("\nExplainability reports generated.")
    print("Evidence saved to:", REPORT_DIR)


if __name__ == "__main__":

    main()
