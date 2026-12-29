from src.agents.workflow import (
    route_after_critic
)

from src.agents.nodes import (
    human_review_node
)


def test_accepted_evidence():

    state = {
        "evidence_accepted": True,
        "retry_count": 1
    }

    assert (
        route_after_critic(state)
        == "recovery"
    )


def test_rejected_evidence_retry():

    state = {
        "evidence_accepted": False,
        "retry_count": 1
    }

    assert (
        route_after_critic(state)
        == "diagnostic"
    )


def test_retry_limit():

    state = {
        "evidence_accepted": False,
        "retry_count": 3
    }

    assert (
        route_after_critic(state)
        == "escalation"
    )


def test_remediation_disabled():

    state = {
        "evidence_accepted": True,
        "execution_log": []
    }

    result = human_review_node(state)

    assert result[
        "human_approval_required"
    ] is True

    assert result[
        "automatic_remediation_allowed"
    ] is False


def test_unresolved_status():

    result = human_review_node({
        "evidence_accepted": False
    })

    assert (
        result["status"]
        == "unresolved_requires_review"
    )
