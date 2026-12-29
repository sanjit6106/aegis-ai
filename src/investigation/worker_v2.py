import json
import math
import time
import threading

from uuid import uuid4

from src.investigation.validation import validate_result
from src.investigation.task_payload import encode_task, decode_task
from src.persistence.database import Database
from src.persistence.investigation_store import (
    InvestigationStore, LeaseError, QueueFull, SAFETY, TERMINAL_STATES,
)
from pathlib import Path
from datetime import datetime, timezone

from src.reliability.events import LifecycleLog
from src.reliability.heartbeat import LeaseHeartbeat
from src.reliability.lifecycle import (
    WorkerState
)

from src.reliability.cancellation import (
    CancellationToken,
    InvestigationCancelled
)

from src.reliability.retry import (
    InvestigationTimeout
)


class InvestigationWorkerV2:

    def __init__(
        self,
        pipeline,
        workflow,
        output_dir,
        max_queue_size=5,
        shutdown_timeout=30.0,
        *, store=None, run_id=None, lease_seconds=60, max_claims=3
    ):

        if max_queue_size < 1:
            raise ValueError("Invalid queue size")

        if (
            not math.isfinite(shutdown_timeout)
            or shutdown_timeout <= 0
        ):
            raise ValueError("Invalid shutdown timeout")

        self.pipeline = pipeline
        self.workflow = workflow

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.store = store or InvestigationStore(Database(self.output_dir / "investigations.db"))
        self.run_id = run_id or self.output_dir.name
        self.worker_id = uuid4().hex
        self.log = LifecycleLog(self.output_dir / f"worker-{self.worker_id}.jsonl",
                                self.run_id, self.worker_id)
        self.max_queue_size = max_queue_size
        if not math.isfinite(lease_seconds) or not 0.03 <= lease_seconds <= 86400:
            raise ValueError("Lease must be between 30 milliseconds and one day")
        if type(max_claims) is not int or max_claims < 1:
            raise ValueError("Invalid maximum claim count")
        self.max_claims = max_claims
        self.lease_seconds = lease_seconds
        self.wake = threading.Event()

        self.shutdown_timeout = shutdown_timeout

        self.lock = threading.RLock()

        self.stop_event = threading.Event()

        self.cancel_pending = False

        self.state = WorkerState.INITIALIZED

        self.active_incident_id = None
        self.active_token = None

        self.stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "timed_out": 0,
            "duplicates": 0,
            "lease_renewals": 0,
            "requeued": 0,
            "recovery_exhausted": 0,
            "queue_full": 0
        }

        # Repair interrupted exports without rerunning a completed workflow.
        for incident_id in self.store.incident_ids(self.run_id):
            record = self.store.get(incident_id)
            if record["status"] in TERMINAL_STATES:
                self._export(record)

        self.thread = threading.Thread(
            target=self._run,
            name="aegis-investigation-worker-v2",
            daemon=True
        )

        self.state = WorkerState.RUNNING

        self.log.emit("worker_started")
        self.thread.start()

    @staticmethod
    def _write_json(path, data):

        temporary = path.with_suffix(f".{uuid4().hex}.tmp")

        temporary.write_text(
            json.dumps(
                data,
                indent=4,
                allow_nan=False
            ),
            encoding="utf-8"
        )

        temporary.replace(path)

    def _status(
        self,
        directory,
        status,
        **extra
    ):

        self._write_json(
            directory / "status.json",
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                **extra,
                "status": status,
                **SAFETY,
            }
        )

    def _submission_status(self, incident_id, status):
        # The committed SQLite decision is authoritative even if this preview fails.
        try:
            self._publish_preview(incident_id, status)
        except OSError as error:
            self.log.emit("preview_failed", incident_id=incident_id, status=status, error=error)

    def _publish_preview(self, incident_id, status):
        # Publish only if another worker has not already written a newer state.
        directory = self.output_dir / incident_id
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f"submission.{uuid4().hex}.json"
        self._write_json(temporary, {
            "status": status, "updated_at": datetime.now(timezone.utc).isoformat(), **SAFETY,
        })
        try:
            (directory / "status.json").hardlink_to(temporary)
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)

    def submit(self, incident, prediction, history):
        with self.lock:
            if self.state != WorkerState.RUNNING:
                return "worker_closed"
            incident_id = incident["incident_id"]
            machine = incident.get("machine", prediction.get("machine", "unknown"))
            try:
                created = self.store.create(
                    incident_id, self.run_id, machine,
                    encode_task(incident, prediction, history),
                    max_queued=self.max_queue_size,
                )
            except QueueFull:
                self.log.emit("queue_full", incident_id=incident_id)
                self.stats["queue_full"] += 1
                self._submission_status(incident_id, "queue_full")
                return "queue_full"
            except Exception as error:
                self.log.emit("submission_failed", error=error)
                raise
            if not created:
                self.log.emit("duplicate", incident_id=incident_id)
                self.stats["duplicates"] += 1
                return "duplicate"
            self.log.emit("queued", incident_id=incident_id)
            self.stats["submitted"] += 1
            self.wake.set()
            self._submission_status(incident_id, "queued")
            return "queued"

    def _export(self, record):
        incident_id = record["incident_id"]
        directory = self.output_dir / incident_id
        directory.mkdir(parents=True, exist_ok=True)
        result = record["result"]
        extra = {"attempt": record["attempts"], "updated_at": record["updated_at"]}
        if record["status"] in {"cancelled", "timed_out", "failed"}:
            details = self.store.events(incident_id)[-1]["details"]
            extra.update(details.get("diagnostics") or {})
        if record["error"]:
            extra["error"] = record["error"]
        if result and "final_report" in result:
            self._write_json(directory / "investigation_result.json", result)
            report = (
                f"# {incident_id}\n\nStatus: {record['status']}\n\n"
                "Human approval required: Yes\n\nAutomatic remediation: Disabled\n\n"
                + result["final_report"]
            )
            temporary = directory / f"incident_report.{uuid4().hex}.tmp"
            temporary.write_text(report, encoding="utf-8")
            temporary.replace(directory / "incident_report.md")
            for key in ("execution_time_seconds", "evidence_accepted", "workflow_attempts"):
                if key in result:
                    extra[key] = result[key]
        self._status(directory, record["status"], **extra)

    def _investigate(self, record, token):
        incident_id = record["incident_id"]
        owner = (incident_id, self.worker_id, record["lease_token"])
        self.log.emit("claimed", incident_id=incident_id, attempt=record["attempts"])
        start = time.perf_counter()

        def diagnostics(error):
            self.log.emit("execution_interrupted", incident_id=incident_id, error=error)
            return {
                "error_type": type(error).__name__,
                "execution_time_seconds": round(time.perf_counter() - start, 2),
            }

        heartbeat = LeaseHeartbeat(self.store, owner, token, self.lease_seconds)
        try:
            with heartbeat:
                token.raise_if_cancelled()
                with self.store.owned_export(*owner):
                    self._export(record)
                evidence = self.pipeline.build(*decode_task(record))
                token.raise_if_cancelled()
                with self.store.owned_export(*owner):
                    self._write_json(self.output_dir / incident_id / "diagnostic_evidence.json", evidence)
                result = self.workflow.invoke(
                    {"incident_id": incident_id, "evidence": evidence,
                     "retry_count": 0, "evidence_accepted": False,
                     "status": "initialized", "execution_log": [], **SAFETY},
                    config={"recursion_limit": 25}, cancellation_token=token,
                )
                token.raise_if_cancelled()
                validate_result(result, evidence)
                result["execution_time_seconds"] = round(time.perf_counter() - start, 2)
                json.dumps(result, allow_nan=False)
            with self.lock:
                token.raise_if_cancelled()
                terminal = self.store.complete_owned(*owner, result, status=result["status"])
        except LeaseError as error:
            self.log.emit("ownership_lost", incident_id=incident_id, error=error)
            raise
        except InvestigationCancelled as error:
            terminal = self.store.cancel_owned(*owner, str(error), diagnostics=diagnostics(error))
        except InvestigationTimeout as error:
            terminal = self.store.fail_owned(
                *owner, str(error), timed_out=True, diagnostics=diagnostics(error)
            )
        except Exception as error:
            terminal = self.store.fail_owned(*owner, str(error), diagnostics=diagnostics(error))

        finally:
            with self.lock:
                self.stats["lease_renewals"] += heartbeat.renewals

        # A failed export must never reverse an already committed outcome.
        key = "completed" if terminal["result"] is not None else terminal["status"]
        with self.lock:
            self.stats[key] += 1
        self.log.emit("terminal_committed", incident_id=incident_id,
                      status=terminal["status"], attempt=terminal["attempts"])
        self._export(terminal)
        self.log.emit("report_exported", incident_id=incident_id, status=terminal["status"])
        print(f"[Worker V2] {incident_id}: {terminal['status']}", flush=True)

    def _recover(self):
        outcomes = self.store.recover_expired(self.run_id, self.max_claims)
        for incident_id, status in outcomes.items():
            self.log.emit("lease_expired", incident_id=incident_id, status=status)
            if status == "failed":
                self.stats["recovery_exhausted"] += 1
                self.stats["failed"] += 1
                self._export(self.store.get(incident_id))
            else:
                self.stats["requeued"] += 1

    def _run(self):
        try:
            while True:
                with self.lock:
                    self.wake.clear()
                    if not self.cancel_pending:
                        self._recover()
                    record = self.store.claim_next(
                        self.worker_id, self.lease_seconds, run_id=self.run_id
                    )
                    if record is None:
                        if self.stop_event.is_set():
                            break
                    else:
                        token = CancellationToken()
                        if self.cancel_pending:
                            token.cancel()
                        self.active_token = token
                        self.active_incident_id = record["incident_id"]

                if record is None:
                    self.wake.wait(min(1, self.lease_seconds / 3))
                    continue
                try:
                    self._investigate(record, token)
                finally:
                    with self.lock:
                        self.active_token = None
                        self.active_incident_id = None
        except Exception as error:
            with self.lock:
                self.state = WorkerState.FAILED
            self.log.emit("worker_failed", error=error)
            print(f"[Worker V2] Fatal error: {type(error).__name__}", flush=True)
        finally:
            with self.lock:
                if self.state != WorkerState.FAILED:
                    self.state = WorkerState.STOPPED
                self.log.emit("worker_exit", status=self.state.value)

    def cancel_active(self):

        with self.lock:

            if self.active_token is None:

                return False

            self.active_token.cancel()

            return True

    def _request_cancellation(self):

        with self.lock:

            self.cancel_pending = True

            self.state = WorkerState.CANCELLING

            if self.active_token is not None:

                self.active_token.cancel()

    def shutdown(
        self,
        drain=True,
        timeout=None
    ):

        timeout = (
            self.shutdown_timeout
            if timeout is None
            else float(timeout)
        )

        if not math.isfinite(timeout) or timeout <= 0:

            raise ValueError("Invalid shutdown timeout")

        with self.lock:

            if self.state == WorkerState.STOPPED:

                return True

            if self.state == WorkerState.FAILED:

                return False

            self.log.emit("shutdown_requested", status="drain" if drain else "cancel")
            self.state = WorkerState.STOPPING

            self.stop_event.set()
            self.wake.set()

            if drain and not self.cancel_pending:

                self.state = WorkerState.DRAINING

            else:

                self._request_cancellation()

        print(
            f"[Worker V2] Shutdown: {self.state.value}",
            flush=True
        )

        self.thread.join(timeout=timeout)

        if self.thread.is_alive():

            self._request_cancellation()

            print(
                "[Worker V2] Shutdown deadline reached; "
                "cancellation requested",
                flush=True
            )

            return False

        return self.state == WorkerState.STOPPED

    def summary(self):

        with self.lock:

            return {
                **self.stats,
                "log_write_failures": self.log.failures,
                "worker_state": self.state.value,
                "active_incident_id": (
                    self.active_incident_id
                ),
                "pending_investigations": (
                    self.store.pending(self.run_id)
                ),
                "thread_alive": (
                    self.thread.is_alive()
                )
            }