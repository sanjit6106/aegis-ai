import json

from pydantic import BaseModel, Field

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from src.agents.llm import get_llm
from src.agents.state import InvestigationState

from src.agents.prompts import (
    SUPERVISOR_PROMPT,
    MONITORING_PROMPT,
    DIAGNOSTIC_PROMPT,
    CRITIC_PROMPT,
    RECOVERY_PROMPT,
    REPORT_PROMPT
)


class CriticDecision(BaseModel):

    accepted: bool

    unsupported_claims: list[str] = Field(
        default_factory=list
    )

    missing_evidence: list[str] = Field(
        default_factory=list
    )

    feedback: str


def compact_evidence(evidence):

    ranking = evidence.get(
        "ranked_hypotheses",
        []
    )[:10]

    metrics = {
        row["metric"]
        for row in ranking
    }

    relationships = [
        row
        for row in evidence.get(
            "metric_relationships",
            []
        )
        if row["source"] in metrics
        and row["target"] in metrics
    ][:20]

    temporal = [
        row
        for row in evidence.get(
            "temporal_evidence",
            []
        )
        if row["metric"] in metrics
    ][:10]

    explanation = evidence.get(
        "explainability_evidence",
        {}
    )

    return {
        "machine": evidence.get("machine"),
        "time_step": evidence.get("time_step"),
        "incident_prediction": evidence.get(
            "incident_prediction"
        ),
        "stream_detection": evidence.get(
            "stream_detection"
        ),
        "primary_hypothesis": evidence.get(
            "primary_hypothesis"
        ),
        "ranked_hypotheses": ranking,
        "metric_relationships": relationships,
        "temporal_evidence": temporal,
        "detector_contributions": explanation.get(
            "detector_contributions",
            []
        ),
        "reconstruction_residuals": explanation.get(
            "reconstruction_residuals",
            []
        )[:5],
        "forecasting_residuals": explanation.get(
            "forecasting_residuals",
            []
        )[:5],
        "limitations": evidence.get(
            "limitations",
            []
        ),
        "human_approval_required": True,
        "automatic_remediation_allowed": False
    }



def invoke_agent(prompt, payload):

    llm = get_llm()

    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(
            content=json.dumps(
                payload,
                indent=2
            )
        )
    ])

    return str(response.content)


def log_step(state, message):

    print(message)

    return state.get(
        "execution_log", []
    ) + [message]


def supervisor_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Supervisor] Planning investigation"
    )

    result = invoke_agent(
        SUPERVISOR_PROMPT,
        compact_evidence(state["evidence"])
    )

    return {
        "investigation_plan": result,
        "status": "investigating",
        "execution_log": logs
    }


def monitoring_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Monitoring] Reviewing telemetry"
    )

    result = invoke_agent(
        MONITORING_PROMPT,
        compact_evidence(state["evidence"])
    )

    return {
        "monitoring_analysis": result,
        "execution_log": logs
    }


def diagnostic_node(
    state: InvestigationState
):

    attempt = state.get(
        "retry_count", 0
    ) + 1

    logs = log_step(
        state,
        f"[Diagnostic] Attempt {attempt}"
    )

    result = invoke_agent(
        DIAGNOSTIC_PROMPT,
        {
            "evidence": compact_evidence(
                state["evidence"]
            ),
            "investigation_plan": state[
                "investigation_plan"
            ],
            "monitoring_analysis": state[
                "monitoring_analysis"
            ],
            "previous_feedback": state.get(
                "critic_feedback", {}
            )
        }
    )

    return {
        "diagnostic_analysis": result,
        "retry_count": attempt,
        "execution_log": logs
    }


def critic_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Critic] Validating diagnostic claims"
    )

    try:

        llm = get_llm().with_structured_output(
            CriticDecision,
            method="json_schema"
        )

        decision = llm.invoke([
            SystemMessage(
                content=CRITIC_PROMPT
            ),
            HumanMessage(
                content=json.dumps({
                    "evidence": compact_evidence(
                        state["evidence"]
                    ),
                    "diagnostic_analysis": state[
                        "diagnostic_analysis"
                    ]
                })
            )
        ])

        accepted = (
            decision.accepted
            and not decision.unsupported_claims
        )

        feedback = decision.model_dump()

    except Exception as error:

        accepted = False

        feedback = {
            "accepted": False,
            "unsupported_claims": [],
            "missing_evidence": [],
            "feedback": (
                "Critic validation failed: "
                + str(error)
            )
        }

    feedback["accepted"] = accepted

    print(
        "[Critic] Accepted:",
        accepted
    )

    return {
        "critic_feedback": feedback,
        "evidence_accepted": accepted,
        "execution_log": logs
    }


def recovery_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Recovery] Preparing recommendations"
    )

    result = invoke_agent(
        RECOVERY_PROMPT,
        {
            "evidence": compact_evidence(
                state["evidence"]
            ),
            "diagnostic_analysis": state[
                "diagnostic_analysis"
            ],
            "critic_feedback": state[
                "critic_feedback"
            ]
        }
    )

    return {
        "recovery_plan": result,
        "execution_log": logs
    }


def escalation_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Escalation] Diagnosis unresolved"
    )

    return {
        "recovery_plan": (
            "Evidence validation was unsuccessful. "
            "Escalate to a human operator for "
            "additional read-only investigation. "
            "No infrastructure changes authorized."
        ),
        "execution_log": logs
    }


def report_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Report] Generating incident report"
    )

    result = invoke_agent(
        REPORT_PROMPT,
        {
            "incident_id": state["incident_id"],
            "evidence": compact_evidence(
                state["evidence"]
            ),
            "monitoring": state[
                "monitoring_analysis"
            ],
            "diagnosis": state[
                "diagnostic_analysis"
            ],
            "critic": state["critic_feedback"],
            "recovery": state["recovery_plan"],
            "evidence_accepted": state[
                "evidence_accepted"
            ]
        }
    )

    return {
        "final_report": result,
        "execution_log": logs
    }


def human_review_node(
    state: InvestigationState
):

    logs = log_step(
        state,
        "[Safety] Awaiting human review"
    )

    status = (
        "awaiting_human_review"
        if state.get("evidence_accepted")
        else "unresolved_requires_review"
    )

    return {
        "status": status,
        "human_approval_required": True,
        "automatic_remediation_allowed": False,
        "execution_log": logs
    }
