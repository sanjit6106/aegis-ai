from src.investigation.validation import validate_evidence

from src.explainability.ensemble_explainer import (
    EnsembleExplainer
)

from src.rca.deviation import DeviationAnalyzer

from src.rca.correlation import CorrelationAnalyzer

from src.rca.temporal_analysis import TemporalAnalyzer

from src.rca.ranker_v2 import RootCauseRankerV2


class IncidentEvidencePipelineV2:

    def __init__(self, detector, reference):

        self.detector = detector

        self.reference = reference.copy()

        self.explainer = EnsembleExplainer(
            detector
        )

        self.deviation = DeviationAnalyzer(
            threshold=3.5
        )

        self.correlation = CorrelationAnalyzer(
            threshold=0.75
        )

        self.temporal = TemporalAnalyzer(
            threshold=3.5,
            persistence=3
        )

        self.ranker = RootCauseRankerV2()

    def build(
        self,
        incident,
        prediction,
        history
    ):

        if incident["machine"] != prediction["machine"]:
            raise ValueError(
                "Incident machine mismatch"
            )

        if prediction["machine"] != self.detector.machine:
            raise ValueError(
                "Detector machine mismatch"
            )

        step = int(prediction["time_step"])

        if int(history.index[-1]) != step:
            raise ValueError(
                "History time-step mismatch"
            )

        explanation = self.explainer.explain(
            history,
            prediction
        )

        deviations = self.deviation.analyze(
            self.reference,
            history.iloc[-1]
        )

        _, relationships = self.correlation.analyze(
            history
        )

        temporal = self.temporal.analyze(
            self.reference,
            history,
            step
        )

        ranking = self.ranker.rank(
            deviations,
            temporal,
            explanation
        )

        evidence = {
            "schema_version": "2.0",
            "incident_id": incident["incident_id"],
            "machine": incident["machine"],
            "time_step": step,
            "incident_created_at": incident.get("created_at"),
            "early_prediction_enabled": False,
            "investigation_status": (
                "hypothesis_generation"
            ),
            "operating_mode": "experimental",
            "incident_prediction": {
                "enabled": False,
                "warning": False,
                "risk_score": None,
                "status": (
                    "disabled_insufficient_reliability"
                )
            },
            "stream_detection": prediction,
            "history_window": {
                "start": int(history.index[0]),
                "end": int(history.index[-1]),
                "samples": len(history)
            },
            "primary_hypothesis": (
                ranking[0]
                if ranking
                else None
            ),
            "ranked_hypotheses": ranking,
            "metric_relationships": relationships,
            "temporal_evidence": temporal,
            "explainability_evidence": explanation,
            "limitations": [
                "Experimental anomaly detection model.",
                "Held-out benchmark passed only "
                "1 of 10 acceptance criteria.",
                "Early incident prediction is disabled.",
                "Metric identifiers are anonymous.",
                "Correlation does not establish causality.",
                "Hypothesis scores are heuristic.",
                "Physical root cause is unverified.",
                "Human review is mandatory."
            ],
            "human_approval_required": True,
            "deployment_approved": False,
            "automatic_remediation_allowed": False
        }

        validate_evidence(evidence, incident, prediction, history)
        return evidence
