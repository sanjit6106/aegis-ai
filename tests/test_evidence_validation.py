from unittest.mock import Mock

import pandas as pd
import pytest

from src.agents import nodes
from src.investigation.validation import render_report, validate_evidence, validate_result
from src.persistence.investigation_store import SAFETY
from src.rca.ranker_v2 import RootCauseRankerV2


@pytest.fixture
def sample():
    incident = dict(machine="machine-1-8", incident_id="incident", opened_step=5)
    detectors = dict(lstm=1., autoencoder=1., isolation_forest=1.)
    prediction = dict(machine=incident["machine"], time_step=5, anomaly_score=1.,
                      detector_scores=detectors, is_anomaly=True, incident_warning=False,
                      risk_score=None, **SAFETY)
    history = pd.DataFrame({"metric_1": [4., 5.]}, index=[4, 5])
    rank = dict(metric="metric_1", rank=1, hypothesis_score=100.,
                evidence_components=dict.fromkeys(RootCauseRankerV2.WEIGHTS, 1.),
                diagnostic_status="unverified_hypothesis")
    rows = [dict(metric="metric_1", observed_normalized=2., expected_normalized=1.,
                 squared_error=1., contribution_percent=100.)]
    temporal = [dict(metric="metric_1", first_deviation_step=None, lead_steps=None,
                     persistent_deviation=False, abnormal_observations=1)]
    explanation = dict(machine=incident["machine"], time_step=5, ensemble_score=1.,
                       reconstruction_residuals=rows, forecasting_residuals=rows,
                       detector_contributions=[
                           dict(detector=d, weight=1/3, calibrated_score=1.,
                                weighted_contribution=1/3) for d in detectors])
    data = dict(schema_version="2.0", operating_mode="experimental", incident_id="incident",
                machine=incident["machine"], time_step=5, stream_detection=prediction,
                incident_prediction=dict(enabled=False, warning=False, risk_score=None),
                history_window=dict(start=4, end=5, samples=2), temporal_evidence=temporal,
                ranked_hypotheses=[rank], primary_hypothesis=rank, metric_relationships=[],
                explainability_evidence=explanation, **SAFETY)
    return data, incident, prediction, history


@pytest.mark.parametrize("path,value", [
    (("incident_id",), "wrong"), (("time_step",), 3),
    (("history_window", "samples"), 0), (("early_prediction_enabled",), True),
    (("stream_detection", "anomaly_score"), float("nan")),
    (("ranked_hypotheses", 0, "hypothesis_score"), 33),
    (("ranked_hypotheses", 0, "metric"), "CPU"),
    (("explainability_evidence", "detector_contributions", 0, "weight"), 1.),
    (("incident_prediction", "enabled"), True),
    (("temporal_evidence", 0, "lead_steps"), 10),
    (("explainability_evidence", "forecasting_residuals", 0, "squared_error"), 0.),
    (("explainability_evidence", "reconstruction_residuals", 0, "contribution_percent"), 0.),
])
def test_invalid_evidence(sample, path, value):
    validate_evidence(*sample)
    target = sample[0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        validate_evidence(*sample)


@pytest.mark.parametrize("accepted", [True, False])
def test_grounded_report(sample, accepted):
    data = sample[0]
    checks = ["timeline", "mapping"]
    report = render_report(data, accepted, checks)
    result = dict(evidence=data, incident_id="incident", evidence_accepted=accepted,
                  critic_feedback=dict(accepted=accepted, unsupported_claims=[], missing_evidence=[]),
                  report_checks=checks, final_report=report,
                  status="awaiting_human_review" if accepted else "unresolved_requires_review",
                  **SAFETY)
    validate_result(result, data)
    assert ("unresolved" in report) == (not accepted)
    for override in ({"incident_id": "wrong"}, {"final_report": " "},
                     {"final_report": report + " Root cause confirmed"},
                     {"report_checks": ["restart"]}, {"evidence_accepted": not accepted},
                     {"deployment_approved": True}, {"evidence": {}}):
        with pytest.raises(ValueError):
            validate_result({**result, **override}, data)


def test_unsupported_selection_uses_safe_defaults(sample, monkeypatch):
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value.checks = ["delete"]
    monkeypatch.setattr(nodes, "get_llm", lambda: model)
    result = nodes.report_node(dict(evidence=sample[0], recovery_plan="test",
                                    evidence_accepted=False))
    assert result["report_checks"] == ["history", "mapping"]
    assert "delete" not in result["final_report"]
