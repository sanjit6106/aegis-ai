import uuid

from copy import deepcopy
from datetime import datetime, timezone


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


class IncidentManagerV2:

    def __init__(self, recovery_steps=5):

        if recovery_steps < 1:
            raise ValueError(
                "Invalid recovery steps"
            )

        self.recovery_steps = recovery_steps

        self.active_incident = None

        self.normal_count = 0

        self.incidents_created = 0

        self.incidents_closed = 0

        self.last_step = None

        self.machine = None

    def process(self, result):

        step = int(result["time_step"])

        machine = result["machine"]

        if self.machine is None:
            self.machine = machine

        if machine != self.machine:
            raise ValueError(
                "Machine mismatch"
            )

        if (
            self.last_step is not None
            and step != self.last_step + 1
        ):
            raise ValueError(
                "Non-consecutive incident observations"
            )

        self.last_step = step

        # Only ensemble anomaly decisions are used.
        alert = bool(result["is_anomaly"])

        events = []

        if alert:

            self.normal_count = 0

            if self.active_incident is None:

                incident_id = (
                    "AEGIS-"
                    + uuid.uuid4().hex[:8].upper()
                )

                self.active_incident = {
                    "incident_id": incident_id,
                    "machine": machine,
                    "status": "open",
                    "opened_step": step,
                    "last_step": step,
                    "trigger": "ensemble_anomaly",
                    "maximum_anomaly_score": float(
                        result["anomaly_score"]
                    ),
                    "maximum_risk_score": None,
                    "alert_observations": 1,
                    "created_at": utc_now(),
                    "operating_mode": "experimental",
                    "human_approval_required": True,
                    "deployment_approved": False,
                    "automatic_remediation_allowed": False
                }

                self.incidents_created += 1

                events.append({
                    "event": "incident_opened",
                    "incident": deepcopy(
                        self.active_incident
                    )
                })

            else:

                incident = self.active_incident

                incident["last_step"] = step

                incident["alert_observations"] += 1

                incident["maximum_anomaly_score"] = max(
                    incident["maximum_anomaly_score"],
                    float(result["anomaly_score"])
                )

                events.append({
                    "event": "incident_updated",
                    "incident": deepcopy(incident)
                })

        elif self.active_incident is not None:

            self.normal_count += 1

            self.active_incident["last_step"] = step

            if self.normal_count >= self.recovery_steps:

                incident = self.active_incident

                incident["status"] = "closed"

                incident["closed_step"] = step

                incident["closed_at"] = utc_now()

                incident["duration_steps"] = (
                    step - incident["opened_step"] + 1
                )

                self.incidents_closed += 1

                events.append({
                    "event": "incident_closed",
                    "incident": deepcopy(incident)
                })

                self.active_incident = None

                self.normal_count = 0

        return events
