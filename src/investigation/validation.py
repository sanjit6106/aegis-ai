"""V2 evidence checks and reproducible human-facing incident reports."""
import json
import math
import re

from src.persistence.investigation_store import SAFETY
from src.rca.ranker_v2 import RootCauseRankerV2


CHECKS = {
    "history": "Compare the ranked metrics with their historical baselines.",
    "residuals": "Inspect reconstruction and forecasting residuals around the alert.",
    "timeline": "Check the order of deviations against the incident timeline.",
    "mapping": "Ask the operator to verify anonymous metric mappings before diagnosis.",
}


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid investigation field: {field}")


def unit(value):
    return type(value) in (int, float) and 0 <= value <= 1


def validate_evidence(data, incident, prediction, history):
    json.dumps(data, allow_nan=False)
    machine, step = prediction["machine"], prediction["time_step"]
    require(data["schema_version"] == "2.0" and data["operating_mode"] == "experimental",
            "schema or mode")
    require(data["incident_id"] == incident["incident_id"]
            and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", data["incident_id"]), "incident")
    require(machine == incident["machine"] == data["machine"]
            and re.fullmatch(r"machine-\d+-\d+", machine), "machine")
    require(type(step) is int and step == data["time_step"] == incident["opened_step"], "step")
    require(list(history.index) == list(range(step + 1 - len(history), step + 1))
            and data["history_window"] == dict(start=int(history.index[0]), end=step,
                                                samples=len(history)), "window")
    require(data["stream_detection"] == prediction and prediction["is_anomaly"] is True,
            "detection")
    for source in (data, prediction):
        require(all(source.get(k) is v for k, v in SAFETY.items()), "safety")
    disabled = data["incident_prediction"]
    require(disabled["enabled"] is False and disabled["warning"] is False
            and disabled["risk_score"] is None and prediction["risk_score"] is None
            and prediction["incident_warning"] is False, "prediction")
    explanation = data["explainability_evidence"]
    score = prediction["anomaly_score"]
    require(unit(score) and explanation["ensemble_score"] == score
            and explanation["machine"] == machine and explanation["time_step"] == step,
            "explanation")
    contributions = explanation["detector_contributions"]
    names = {"isolation_forest", "autoencoder", "lstm"}
    require(len(contributions) == 3 and {c["detector"] for c in contributions} == names
            and set(prediction["detector_scores"]) == names, "detectors")
    for c in contributions:
        value = c["calibrated_score"]
        require(unit(value) and value == prediction["detector_scores"][c["detector"]]
                and math.isclose(c["weight"], 1/3)
                and math.isclose(c["weighted_contribution"], value / 3), "contribution")
    require(math.isclose(sum(c["weighted_contribution"] for c in contributions), score),
            "ensemble score")
    metrics = set(history.columns)
    require(metrics and all(re.fullmatch(r"metric_\d+", m) for m in metrics), "metrics")
    ranks = data["ranked_hypotheses"]
    for rows in (ranks, data["temporal_evidence"], explanation["forecasting_residuals"],
                 explanation["reconstruction_residuals"]):
        require(len(rows) == len(metrics) and {r["metric"] for r in rows} == metrics,
                "metric coverage")
    for rows in (explanation["forecasting_residuals"], explanation["reconstruction_residuals"]):
        total = sum(row["squared_error"] for row in rows)
        for row in rows:
            delta = row["observed_normalized"] - row["expected_normalized"]
            error = row["squared_error"]
            percent = 100 * error / total if total else 0
            # Residuals originate in float32 tensors.
            require(error >= 0 and math.isclose(error, delta ** 2, rel_tol=1e-5, abs_tol=1e-12)
                    and math.isclose(row["contribution_percent"], percent, rel_tol=1e-5),
                    "residual")
    for row in data["temporal_evidence"]:
        first = row["first_deviation_step"]
        count = row["abnormal_observations"]
        require(type(count) is int and 0 <= count <= len(history), "abnormal observations")
        require(row["persistent_deviation"] is (first is not None), "persistence")
        if first is None:
            require(row["lead_steps"] is None, "lead steps")
        else:
            require(first in history.index and row["lead_steps"] == step - first,
                    "deviation timing")
    require(data["primary_hypothesis"] == ranks[0], "primary hypothesis")
    previous = 100.000001
    for position, row in enumerate(ranks, 1):
        parts = row["evidence_components"]
        weights = RootCauseRankerV2.WEIGHTS
        require(parts.keys() == weights.keys() and all(map(unit, parts.values())), "components")
        expected = 100 * sum(parts[k] * weights[k] for k in weights)
        require(row["rank"] == position and row["diagnostic_status"] == "unverified_hypothesis"
                and math.isclose(row["hypothesis_score"], expected)
                and expected <= previous, "ranking")
        previous = expected
    for edge in data["metric_relationships"]:
        require(edge["source"] in metrics and edge["target"] in metrics
                and unit(abs(edge["correlation"])), "relationship")


def render_report(evidence, accepted, checks):
    require(isinstance(checks, list) and 1 <= len(checks) <= len(CHECKS)
            and all(isinstance(c, str) and c in CHECKS for c in checks)
            and len(set(checks)) == len(checks), "diagnostic checks")
    detection = evidence["stream_detection"]
    window = evidence["history_window"]
    assessment = ("The critic accepted the evidence for human review."
                  if accepted else "The diagnosis remains unresolved. Escalate to a human operator.")
    lines = [
        "# Incident Report", "## Executive Summary",
        f"Experimental anomaly alert {evidence['incident_id']} on {evidence['machine']} "
        f"at step {evidence['time_step']}.",
        "## Monitoring Findings",
        f"Anomaly score {detection['anomaly_score']:.6f} across a history window of "
        f"{window['samples']} observations ending at step {window['end']}.",
        "## Ranked Hypotheses",
    ]
    for row in evidence["ranked_hypotheses"][:3]:
        lines.append(f"- {row['metric']} — heuristic score {row['hypothesis_score']:.2f}/100")
    lines.extend(["## Evidence Assessment", assessment,
                  "The physical root cause is unverified.", "## Recommended Diagnostic Actions"])
    lines.extend("- " + CHECKS[c] for c in checks)
    lines.extend(["## Uncertainty and Limitations",
                  "Metric identifiers are anonymous. Correlation cannot establish causality.",
                  "The model passed 1 of 10 held-out deployment criteria. Early prediction is disabled.",
                  "## Human Review Requirements",
                  "Human approval is required. Automatic remediation and deployment are disabled."])
    return "\n\n".join(lines)


def validate_result(result, evidence):
    require(isinstance(result.get("final_report"), str) and result["final_report"].strip(),
            "final report")
    require(result.get("status") in ("awaiting_human_review", "unresolved_requires_review"),
            "status")
    if evidence.get("schema_version") != "2.0":
        return
    accepted = result["evidence_accepted"]
    critic = result["critic_feedback"]
    require(type(accepted) is bool and critic["accepted"] is accepted
            and (not accepted or (critic["unsupported_claims"] == []
                                  and critic["missing_evidence"] == [])), "critic")
    require(accepted == (result["status"] == "awaiting_human_review"), "review route")
    require(result["incident_id"] == evidence["incident_id"] and result["evidence"] == evidence,
            "evidence integrity")
    require(all(result.get(k) is v for k, v in SAFETY.items()), "result safety")
    require(result["final_report"] == render_report(evidence, accepted, result["report_checks"]),
            "report grounding")
