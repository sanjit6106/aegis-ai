import uuid

from datetime import datetime, timezone


class IncidentManager:

    def __init__(
        self,
        persistence=3,
        recovery_steps=5,
        cooldown_steps=20
    ):

        self.persistence = persistence
        self.recovery_steps = recovery_steps
        self.cooldown_steps = cooldown_steps

        self.active_incident = None

        self.alert_count = 0
        self.normal_count = 0

        self.last_closed_step = None

        self.incidents_created = 0
        self.incidents_closed = 0

    def process(self, result):

        step = result["time_step"]

        alert = (
            result["is_anomaly"]
            or result["incident_warning"]
        )

        events = []

        if alert:

            self.alert_count += 1
            self.normal_count = 0

        else:

            self.normal_count += 1
            self.alert_count = 0

        if self.active_incident is not None:

            incident = self.active_incident

            incident["last_step"] = step

            incident["maximum_risk_score"] = max(
                incident["maximum_risk_score"],
                result["risk_score"]
            )

            incident["maximum_anomaly_score"] = max(
                incident["maximum_anomaly_score"],
                result["anomaly_score"]
            )

            if alert:
                incident["alert_observations"] += 1

            if self.normal_count >= self.recovery_steps:

                incident["status"] = "closed"

                incident["closed_step"] = step

                incident["duration_steps"] = (
                    step - incident["opened_step"] + 1
                )

                events.append({
                    "event_type": "incident_closed",
                    "incident": incident.copy()
                })

                self.active_incident = None

                self.last_closed_step = step

                self.incidents_closed += 1

                self.alert_count = 0
                self.normal_count = 0

            return events

        in_cooldown = (
            self.last_closed_step is not None
            and step - self.last_closed_step
            < self.cooldown_steps
        )

        if (
            self.alert_count >= self.persistence
            and not in_cooldown
        ):

            incident = {
                "incident_id": (
                    "AEGIS-"
                    + uuid.uuid4().hex[:8].upper()
                ),
                "machine": result["machine"],
                "status": "open",
                "opened_step": step,
                "last_step": step,
                "trigger": (
                    "anomaly_and_prediction"
                    if (
                        result["is_anomaly"]
                        and result["incident_warning"]
                    )
                    else "anomaly"
                    if result["is_anomaly"]
                    else "predictive_warning"
                ),
                "maximum_risk_score": result[
                    "risk_score"
                ],
                "maximum_anomaly_score": result[
                    "anomaly_score"
                ],
                "alert_observations": 1,
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "human_approval_required": True,
                "automatic_remediation_allowed": False
            }

            self.active_incident = incident

            self.incidents_created += 1

            events.append({
                "event_type": "incident_opened",
                "incident": incident.copy()
            })

        return events
