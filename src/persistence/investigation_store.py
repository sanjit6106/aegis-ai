from contextlib import contextmanager
import json
import re
import math
import secrets

from datetime import datetime, timezone, timedelta

from src.persistence.database import configured_database


TERMINAL_STATES = {
    "awaiting_human_review",
    "unresolved_requires_review",
    "cancelled",
    "timed_out",
    "failed"
}


VALID_TRANSITIONS = {
    "queued": {
        "investigating",
        "cancelled",
        "failed"
    },
    "investigating": TERMINAL_STATES
}


SAFETY = {
    "human_approval_required": True,
    "automatic_remediation_allowed": False,
    "deployment_approved": False,
    "early_prediction_enabled": False,
}


class QueueFull(Exception):
    """The run has reached its queued task limit."""


class LeaseError(PermissionError):
    """A worker does not hold the current unexpired lease."""


class InvestigationStore:

    def __init__(self, database=None):

        self.database = database or configured_database()

    @staticmethod
    def _now():

        return datetime.now(
            timezone.utc
        ).isoformat()

    @staticmethod
    def _serialize(data):

        return json.dumps(
            data,
            allow_nan=False,
            sort_keys=True
        )

    @staticmethod
    def _decode(row):

        if row is None:

            return None

        record = dict(row)

        record["payload"] = json.loads(
            record.pop("payload_json")
        )

        result = record.pop("result_json")

        record["result"] = (
            json.loads(result)
            if result is not None
            else None
        )

        # Only the successful claimant receives its token.
        record.pop("lease_token")
        for field in SAFETY:
            record[field] = bool(record[field])
        if record["result"] is not None:
            record["result"].update(SAFETY)

        return record

    def _add_event(
        self,
        connection,
        incident_id,
        event_type,
        details
    ):

        connection.execute(
            """
            INSERT INTO investigation_events (
                incident_id,
                event_type,
                details_json,
                created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                incident_id,
                event_type,
                self._serialize(details),
                self._now()
            )
        )

    def create(
        self,
        incident_id,
        run_id,
        machine,
        payload,
        *, max_queued=None
    ):

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}",
            incident_id
        ):

            raise ValueError("Invalid incident ID")

        if not run_id or not machine:

            raise ValueError(
                "Run ID and machine are required"
            )

        payload_json = self._serialize(payload)

        now = self._now()

        with self.database.connection() as connection:

            if max_queued is not None:
                self.database.begin_write(connection, run_id)
                if not connection.execute(
                    "SELECT 1 FROM investigations WHERE incident_id = ?", (incident_id,)
                ).fetchone() and self._pending(connection, run_id) >= max_queued:
                    raise QueueFull(run_id)

            cursor = connection.execute(
                """
                INSERT INTO investigations (
                    incident_id,
                    run_id,
                    machine,
                    status,
                    payload_json,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, 'queued', ?, ?, ?)

                ON CONFLICT(incident_id) DO NOTHING
                """,
                (
                    incident_id,
                    run_id,
                    machine,
                    payload_json,
                    now,
                    now
                )
            )

            if cursor.rowcount == 0:

                existing = connection.execute(
                    """
                    SELECT run_id, machine, payload_json
                    FROM investigations
                    WHERE incident_id = ?
                    """,
                    (incident_id,)
                ).fetchone()

                if (
                    existing["run_id"] != run_id
                    or existing["machine"] != machine
                    or existing["payload_json"] != payload_json
                ):

                    raise ValueError(
                        "Incident ID already exists "
                        "with different data"
                    )

                return False

            self._add_event(
                connection,
                incident_id,
                "created",
                {"status": "queued"}
            )

        return True

    def get(self, incident_id):

        with self.database.connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM investigations
                WHERE incident_id = ?
                """,
                (incident_id,)
            ).fetchone()

        return self._decode(row)

    @staticmethod
    def _deadline(now, seconds):
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid lease duration")
        start = datetime.fromisoformat(now)
        try:
            end = start + timedelta(seconds=seconds)
        except OverflowError as exc:
            raise ValueError("Invalid lease duration") from exc
        if end <= start:
            raise ValueError("Lease duration below clock resolution")
        return end.isoformat()

    def _row(self, connection, incident_id):
        row = connection.execute(
            "SELECT * FROM investigations WHERE incident_id = ?" + self.database.row_lock,
            (incident_id,),
        ).fetchone()
        if row is None:
            raise KeyError(incident_id)
        return row

    @staticmethod
    def _owns(row, worker_id, lease_token, now):
        return bool(
            row and row["status"] == "investigating"
            and worker_id and row["worker_id"] == worker_id
            and lease_token and row["lease_token"] == lease_token
            and row["lease_expires_at"] > now
        )

    @staticmethod
    def _pending(db, run_id):
        return db.execute(
            "SELECT COUNT(*) AS count FROM investigations WHERE run_id = ? AND status = 'queued'",
            (run_id,),
        ).fetchone()["count"]

    def pending(self, run_id):
        with self.database.connection() as db:
            return self._pending(db, run_id)

    def incident_ids(self, run_id):
        with self.database.connection() as db:
            return [r["incident_id"] for r in db.execute(
                "SELECT incident_id FROM investigations WHERE run_id = ?", (run_id,)
            )]

    def claim_next(self, worker_id, lease_seconds, *, run_id=None):
        """Claim the oldest queued investigation, or return None."""
        return self._claim(None, worker_id, lease_seconds, run_id)

    def claim_by_id(self, incident_id, worker_id, lease_seconds):
        if not incident_id:
            raise ValueError("Incident ID required")
        return self._claim(incident_id, worker_id, lease_seconds)

    def _claim(self, incident_id, worker_id, lease_seconds, run_id=None):
        if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 128:
            raise ValueError("Invalid worker ID")
        with self.database.connection() as db:
            # Acquire the writer lock before selecting a task or sampling time.
            self.database.begin_write(db)
            now = self._now()
            expires = self._deadline(now, lease_seconds)
            if incident_id is None:
                row = db.execute("""
                    SELECT incident_id FROM investigations WHERE status = 'queued'
                    AND (CAST(? AS TEXT) IS NULL OR run_id = ?)
                    ORDER BY created_at, incident_id LIMIT 1
                """ + self.database.claim_lock, (run_id, run_id)).fetchone()
                if row is None:
                    return None
                incident_id = row["incident_id"]
            token = secrets.token_urlsafe(32)
            updated = db.execute("""
                UPDATE investigations SET status = 'investigating',
                    worker_id = ?, lease_token = ?, claimed_at = ?,
                    heartbeat_at = ?, lease_expires_at = ?, updated_at = ?,
                    attempts = attempts + 1
                WHERE incident_id = ? AND status = 'queued'
            """, (worker_id, token, now, now, expires, now, incident_id))
            if not updated.rowcount:
                return None
            self._add_event(db, incident_id, "claimed", {
                "worker_id": worker_id, "lease_expires_at": expires,
                "previous_status": "queued", "new_status": "investigating",
            })
            record = self._decode(self._row(db, incident_id))
            record["lease_token"] = token
            return record

    @contextmanager
    def owned_export(self, incident_id, worker_id, lease_token):
        """Serialize in-progress artifact publication with recovery and claims."""
        with self.database.connection() as db:
            self.database.begin_write(db)
            if not self._owns(self._row(db, incident_id), worker_id, lease_token, self._now()):
                raise LeaseError("Cannot publish for an expired or superseded claim")
            yield

    def recover_expired(self, run_id, max_claims=3):
        """Recover only leased work. Attempts count claims, never workflow retries."""
        if not run_id or type(max_claims) is not int or max_claims < 1:
            raise ValueError("Expected a run ID and positive claim limit")
        outcomes = {}
        with self.database.connection() as db:
            self.database.begin_write(db)
            now = self._now()
            expired = db.execute("""
                SELECT incident_id, worker_id, attempts, lease_expires_at
                FROM investigations WHERE run_id = ? AND status = 'investigating'
                AND lease_token IS NOT NULL AND lease_expires_at <= ?
                ORDER BY lease_expires_at, incident_id
            """ + self.database.claim_lock, (run_id, now)).fetchall()
            for row in expired:
                incident_id = row["incident_id"]
                exhausted = row["attempts"] >= max_claims
                status = "failed" if exhausted else "queued"
                error = "Lease expired at claim limit" if exhausted else None
                db.execute("""
                    UPDATE investigations SET status = ?, updated_at = ?, error = ?,
                        worker_id = NULL, lease_token = NULL, claimed_at = NULL,
                        heartbeat_at = NULL, lease_expires_at = NULL
                    WHERE incident_id = ?
                """, (status, now, error, incident_id))
                self._add_event(db, incident_id, "lease_expired", {
                    "previous_status": "investigating", "new_status": status,
                    "worker_id": row["worker_id"], "attempts": row["attempts"],
                    "lease_expires_at": row["lease_expires_at"], "error": error,
                })
                outcomes[incident_id] = status
        return outcomes

    def active_count(self, run_id):
        with self.database.connection() as db:
            return db.execute("""
                SELECT COUNT(*) AS count FROM investigations
                WHERE run_id = ? AND status = 'investigating'
            """, (run_id,)).fetchone()["count"]

    def verify_ownership(self, incident_id, worker_id, lease_token):
        """Snapshot only. Mutations always repeat validation under a write lock."""
        with self.database.connection() as db:
            row = db.execute(
                "SELECT * FROM investigations WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            return self._owns(row, worker_id, lease_token, self._now())

    def renew_lease(self, incident_id, worker_id, lease_token, lease_seconds):
        with self.database.connection() as db:
            self.database.begin_write(db)
            row = self._row(db, incident_id)
            now = self._now()
            if not self._owns(row, worker_id, lease_token, now):
                raise LeaseError("Invalid or expired investigation lease")
            expires = self._deadline(now, lease_seconds)
            db.execute("""
                UPDATE investigations SET heartbeat_at = ?, updated_at = ?,
                    lease_expires_at = ? WHERE incident_id = ?
            """, (now, now, expires, incident_id))
            self._add_event(db, incident_id, "lease_renewed", {
                "worker_id": worker_id, "lease_expires_at": expires,
            })
            return self._decode(self._row(db, incident_id))

    def transition(self, incident_id, new_status, result=None, error=None):
        """Preserve unleased 12D.3A transitions, never bypass a claim."""
        return self._transition(incident_id, new_status, result, error, None)

    def complete_owned(self, incident_id, worker_id, lease_token, result,
                       status="awaiting_human_review"):
        if status not in ("awaiting_human_review", "unresolved_requires_review"):
            raise ValueError("Invalid completion status")
        if not isinstance(result, dict):
            raise ValueError("Result must be a dictionary")
        return self._transition(incident_id, status, result, None, (worker_id, lease_token))

    def fail_owned(self, incident_id, worker_id, lease_token, error, *, timed_out=False, diagnostics=None):
        status = "timed_out" if timed_out else "failed"
        return self._transition(incident_id, status, None, error, (worker_id, lease_token), diagnostics)

    def cancel_owned(self, incident_id, worker_id, lease_token, error=None, *, diagnostics=None):
        return self._transition(incident_id, "cancelled", None, error, (worker_id, lease_token), diagnostics)

    def _transition(self, incident_id, new_status, result, error, owner, diagnostics=None):
        with self.database.connection() as db:
            self.database.begin_write(db)
            row = self._row(db, incident_id)
            now = self._now()
            if owner is not None:
                if not self._owns(row, *owner, now):
                    raise LeaseError("Invalid or expired investigation lease")
            elif row["lease_token"] is not None:
                raise LeaseError("Claimed investigations require ownership")

            previous = row["status"]
            if new_status not in VALID_TRANSITIONS.get(previous, set()):
                raise ValueError(f"Invalid transition: {previous} -> {new_status}")
            result_json = None
            if result is not None:
                if not isinstance(result, dict):
                    raise ValueError("Result must be a dictionary")
                result_json = self._serialize({**result, **SAFETY})

            db.execute("""
                UPDATE investigations SET status = ?, result_json = ?, error = ?,
                    attempts = attempts + ?, updated_at = ?, worker_id = NULL,
                    lease_token = NULL, lease_expires_at = NULL
                WHERE incident_id = ?
            """, (new_status, result_json, error, int(new_status == "investigating"),
                  now, incident_id))
            self._add_event(db, incident_id, "status_changed", {
                "previous_status": previous, "new_status": new_status,
                "error": error, "worker_id": row["worker_id"],
                "diagnostics": diagnostics,
            })
            return self._decode(self._row(db, incident_id))

    def list(
        self,
        status=None,
        run_id=None,
        limit=100,
        *, offset=0, summaries=False
    ):

        if not isinstance(limit, int):

            raise ValueError("Limit must be an integer")

        if not 1 <= limit <= 1000:

            raise ValueError("Invalid limit")

        if type(offset) is not int or offset < 0:
            raise ValueError("Invalid offset")
        columns = ("incident_id, run_id, machine, status, attempts, created_at, updated_at"
                   if summaries else "*")
        query = f"SELECT {columns} FROM investigations"

        conditions = []
        parameters = []

        if status is not None:

            conditions.append("status = ?")
            parameters.append(status)

        if run_id is not None:

            conditions.append("run_id = ?")
            parameters.append(run_id)

        if conditions:

            query += (
                " WHERE " + " AND ".join(conditions)
            )

        query += (
            " ORDER BY created_at DESC, incident_id"
            " LIMIT ? OFFSET ?"
        )

        parameters.extend([limit, offset])

        with self.database.connection() as connection:

            rows = connection.execute(
                query,
                parameters
            ).fetchall()

        if summaries:
            return [{**dict(row), **SAFETY} for row in rows]
        return [
            self._decode(row)
            for row in rows
        ]

    def events(self, incident_id):

        with self.database.connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM investigation_events

                WHERE incident_id = ?

                ORDER BY event_id
                """,
                (incident_id,)
            ).fetchall()

        events = []

        for row in rows:

            event = dict(row)

            event["details"] = json.loads(
                event.pop("details_json")
            )

            events.append(event)

        return events

    def summary(self):

        with self.database.connection() as connection:

            rows = connection.execute(
                """
                SELECT status, COUNT(*) AS count

                FROM investigations

                GROUP BY status
                """
            ).fetchall()

        counts = {
            status: 0
            for status in (
                "queued",
                "investigating",
                *sorted(TERMINAL_STATES)
            )
        }

        for row in rows:

            counts[row["status"]] = row["count"]

        return {
            "total": sum(counts.values()),
            "by_status": counts
        }