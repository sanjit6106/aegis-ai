from typing import TypedDict, Any


class InvestigationState(TypedDict, total=False):

    incident_id: str

    evidence: dict[str, Any]

    investigation_plan: str

    monitoring_analysis: str

    diagnostic_analysis: str

    critic_feedback: dict[str, Any]

    evidence_accepted: bool

    retry_count: int

    recovery_plan: str

    final_report: str

    status: str

    human_approval_required: bool

    automatic_remediation_allowed: bool

    execution_log: list[str]


    report_checks: list[str]
    deployment_approved: bool
    early_prediction_enabled: bool
