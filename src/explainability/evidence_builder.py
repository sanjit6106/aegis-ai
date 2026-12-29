from datetime import datetime, timezone


class EvidenceBuilder:

    @staticmethod
    def build(
        machine,
        time_step,
        risk_score,
        threshold,
        horizon,
        shap_evidence,
        metric_evidence,
        reconstruction_evidence=None
    ):

        return {
            "schema_version": "1.0",

            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "machine": machine,

            "time_step": int(time_step),

            "incident_prediction": {
                "model": "xgboost",
                "risk_score": float(risk_score),
                "threshold": float(threshold),
                "horizon_steps": int(horizon),
                "warning": bool(
                    risk_score >= threshold
                )
            },

            "feature_attribution": {
                "method": "TreeSHAP",
                "output_space": "raw_margin",
                "top_features": shap_evidence,
                "top_metrics": metric_evidence
            },

            "current_anomaly_evidence":
                reconstruction_evidence,

            "diagnostic_status": (
                "investigation_required"
                if risk_score >= threshold
                else "monitoring"
            ),

            "limitations": [
                "Feature attribution is not causal proof.",
                "SMD metrics have anonymous identifiers.",
                "Risk score is not a calibrated probability."
            ],

            "human_approval_required": True
        }
