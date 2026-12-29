from enum import Enum


class WorkerState(str, Enum):

    INITIALIZED = "initialized"

    RUNNING = "running"

    STOPPING = "stopping"

    DRAINING = "draining"

    CANCELLING = "cancelling"

    STOPPED = "stopped"

    FAILED = "failed"


class InvestigationState(str, Enum):

    QUEUED = "queued"

    INVESTIGATING = "investigating"

    AWAITING_HUMAN_REVIEW = "awaiting_human_review"

    UNRESOLVED = "unresolved_requires_review"

    CANCELLED = "cancelled"

    TIMED_OUT = "timed_out"

    FAILED = "failed"


TERMINAL_INVESTIGATION_STATES = frozenset({
    InvestigationState.AWAITING_HUMAN_REVIEW,
    InvestigationState.UNRESOLVED,
    InvestigationState.CANCELLED,
    InvestigationState.TIMED_OUT,
    InvestigationState.FAILED
})