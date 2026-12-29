import json
import numpy as np
import pandas as pd

from datetime import datetime, timezone

from src.explainability.shap_explainer import (
    IncidentSHAPExplainer
)

from src.explainability.reconstruction_explainer import (
    ReconstructionExplainer
)

from src.explainability.evidence_builder import (
    EvidenceBuilder
)

from src.rca.deviation import DeviationAnalyzer
from src.rca.correlation import CorrelationAnalyzer
from src.rca.temporal_analysis import TemporalAnalyzer
from src.rca.ranker import RootCauseRanker


class IncidentEvidencePipeline:

    def __init__(self, registry, reference):

        self.registry = registry
        self.reference = reference.copy()

        self.median = reference.median()

        scale = (
            reference.quantile(0.75)
            - reference.quantile(0.25)
        )

        self.scale = scale.where(
            scale > 1e-8, 1.0
        )

        self.shap_explainer = None

        self.reconstruction = (
            ReconstructionExplainer()
        )

        self.deviation = DeviationAnalyzer()
        self.correlation = CorrelationAnalyzer()
        self.temporal = TemporalAnalyzer()
        self.ranker = RootCauseRanker()

    def build(self, incident, prediction, history):

        machine = incident["machine"]

        step = prediction["time_step"]

        if machine != "machine-1-1":
            raise ValueError("Unsupported machine")

        if history.empty or history.index[-1] != step:
            raise ValueError("Invalid incident snapshot")

        observation = history.iloc[[-1]]

        normalized = (
            history - self.median
        ) / self.scale

        features = (
            self.registry
            .dataset_builder
            .extractor
            .transform(normalized)
        )

        if features.empty or features.index[-1] != step:
            raise ValueError(
                "Insufficient incident history"
            )

        preprocessor = (
            self.registry.prediction_preprocessor
        )

        feature_names = (
            preprocessor.get_selected_features(
                features.columns
            )
        )

        X = preprocessor.transform(
            features.iloc[[-1]]
        ).astype(np.float32)

        if self.shap_explainer is None:

            self.shap_explainer = (
                IncidentSHAPExplainer(
                    self.registry.prediction_model,
                    feature_names
                )
            )

        local_evidence = (
            self.shap_explainer.local_explanation(
                X, top_k=10
            )
        )

        metric_evidence = (
            self.shap_explainer.aggregate_metrics(X)
        )

        reconstruction_evidence = (
            self.reconstruction.explain(
                observation,
                top_k=len(observation.columns)
            )
        )

        evidence = EvidenceBuilder.build(
            machine=machine,
            time_step=step,
            risk_score=prediction["risk_score"],
            threshold=prediction[
                "prediction_threshold"
            ],
            horizon=prediction[
                "prediction_horizon"
            ],
            shap_evidence=local_evidence,
            metric_evidence=metric_evidence,
            reconstruction_evidence=(
                reconstruction_evidence
            )
        )

        deviations = self.deviation.analyze(
            self.reference,
            observation.iloc[0]
        )

        _, relationships = (
            self.correlation.analyze(history)
        )

        temporal = self.temporal.analyze(
            self.reference,
            history,
            step
        )

        ranking = self.ranker.rank(
            deviations,
            temporal,
            evidence
        )

        hypotheses = json.loads(
            ranking.head(10).to_json(
                orient="records"
            )
        )

        return {
            "schema_version": "1.0",

            "incident_id": incident["incident_id"],

            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "machine": machine,

            "time_step": step,

            "incident_prediction": evidence[
                "incident_prediction"
            ],

            "stream_detection": prediction,

            "history_window": {
                "start": int(history.index[0]),
                "end": int(history.index[-1]),
                "samples": len(history)
            },

            "primary_hypothesis": (
                hypotheses[0]
                if hypotheses else None
            ),

            "ranked_hypotheses": hypotheses,

            "metric_relationships": relationships,

            "temporal_evidence": temporal,

            "explainability_evidence": evidence[
                "feature_attribution"
            ],

            "reconstruction_evidence":
                reconstruction_evidence,

            "limitations": [
                "SMD metrics are anonymous.",
                "Hypothesis scores are heuristic.",
                "Correlation is not causal proof.",
                "Risk scores are not calibrated probabilities.",
                "Predictor may be unreliable during active anomalies."
            ],

            "human_approval_required": True,

            "automatic_remediation_allowed": False
        }
