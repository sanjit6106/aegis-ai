from langgraph.graph import (
    StateGraph,
    START,
    END
)

from src.agents.state import InvestigationState

from src.agents.nodes import (
    supervisor_node,
    monitoring_node,
    diagnostic_node,
    critic_node,
    recovery_node,
    escalation_node,
    report_node,
    human_review_node
)


MAX_DIAGNOSTIC_ATTEMPTS = 3


def route_after_critic(
    state: InvestigationState
):

    if state.get("evidence_accepted"):

        return "recovery"

    if state.get(
        "retry_count", 0
    ) < MAX_DIAGNOSTIC_ATTEMPTS:

        return "diagnostic"

    return "escalation"


def build_workflow():

    graph = StateGraph(
        InvestigationState
    )

    graph.add_node(
        "supervisor", supervisor_node
    )

    graph.add_node(
        "monitoring", monitoring_node
    )

    graph.add_node(
        "diagnostic", diagnostic_node
    )

    graph.add_node(
        "critic", critic_node
    )

    graph.add_node(
        "recovery", recovery_node
    )

    graph.add_node(
        "escalation", escalation_node
    )

    graph.add_node(
        "report", report_node
    )

    graph.add_node(
        "human_review", human_review_node
    )

    graph.add_edge(
        START, "supervisor"
    )

    graph.add_edge(
        "supervisor", "monitoring"
    )

    graph.add_edge(
        "monitoring", "diagnostic"
    )

    graph.add_edge(
        "diagnostic", "critic"
    )

    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "recovery": "recovery",
            "diagnostic": "diagnostic",
            "escalation": "escalation"
        }
    )

    graph.add_edge(
        "recovery", "report"
    )

    graph.add_edge(
        "escalation", "report"
    )

    graph.add_edge(
        "report", "human_review"
    )

    graph.add_edge(
        "human_review", END
    )

    return graph.compile()
