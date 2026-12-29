import json
import time
import threading

from copy import deepcopy
from pathlib import Path
from queue import Queue, Full
from datetime import datetime, timezone


class InvestigationWorker:

    def __init__(
        self,
        pipeline,
        workflow,
        output_dir,
        max_queue_size=5,
        max_attempts=2
    ):

        self.pipeline = pipeline
        self.workflow = workflow

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.queue = Queue(
            maxsize=max_queue_size
        )

        self.max_attempts = max_attempts

        self.lock = threading.Lock()

        self.submitted_ids = set()

        self.accepting = True

        self.stats = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "duplicates": 0,
            "queue_full": 0
        }

        self.thread = threading.Thread(
            target=self._run,
            name="aegis-investigation-worker",
            daemon=False
        )

        self.thread.start()

    def _increment(self, key):

        with self.lock:
            self.stats[key] += 1

    @staticmethod
    def _write_json(path, data):

        temporary = path.with_suffix(".tmp")

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                allow_nan=False
            )

        temporary.replace(path)

    def _status(self, directory, status, **extra):

        self._write_json(
            directory / "status.json",
            {
                "status": status,

                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat(),

                "human_approval_required": True,

                "automatic_remediation_allowed": False,

                **extra
            }
        )

    def submit(
        self,
        incident,
        prediction,
        history
    ):

        incident_id = incident["incident_id"]

        with self.lock:

            if not self.accepting:
                return "worker_closed"

            if incident_id in self.submitted_ids:

                self.stats["duplicates"] += 1

                return "duplicate"

            task = {
                "incident": deepcopy(incident),
                "prediction": deepcopy(prediction),
                "history": history.copy(deep=True)
            }

            directory = (
                self.output_dir / incident_id
            )

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

            self._status(
                directory,
                "queued"
            )

            try:

                self.queue.put_nowait(task)

            except Full:

                self.stats["queue_full"] += 1

                self._status(
                    directory,
                    "queue_full"
                )

                return "queue_full"

            self.submitted_ids.add(
                incident_id
            )

            self.stats["submitted"] += 1

        return "queued"

    def _investigate(self, task):

        incident = task["incident"]

        incident_id = incident["incident_id"]

        directory = (
            self.output_dir / incident_id
        )

        start = time.perf_counter()

        last_error = None

        for attempt in range(
            1, self.max_attempts + 1
        ):

            try:

                self._status(
                    directory,
                    "investigating",
                    attempt=attempt
                )

                evidence = self.pipeline.build(
                    incident,
                    task["prediction"],
                    task["history"]
                )

                self._write_json(
                    directory / "diagnostic_evidence.json",
                    evidence
                )

                initial_state = {
                    "incident_id": incident_id,
                    "evidence": evidence,
                    "retry_count": 0,
                    "evidence_accepted": False,
                    "status": "initialized",
                    "execution_log": [],
                    "human_approval_required": True,
                    "automatic_remediation_allowed": False
                }

                result = self.workflow.invoke(
                    initial_state,
                    config={
                        "recursion_limit": 25
                    }
                )

                duration = round(
                    time.perf_counter() - start,
                    2
                )

                result["execution_time_seconds"] = (
                    duration
                )

                self._write_json(
                    directory / "investigation_result.json",
                    result
                )

                report = (
                    f"# {incident_id}\n\n"
                    f"Status: {result['status']}\n\n"
                    "Human approval required: Yes\n\n"
                    "Automatic remediation: Disabled\n\n"
                    + result["final_report"]
                )

                (
                    directory / "incident_report.md"
                ).write_text(
                    report,
                    encoding="utf-8"
                )

                self._status(
                    directory,
                    result["status"],
                    attempt=attempt,
                    evidence_accepted=result[
                        "evidence_accepted"
                    ],
                    execution_time_seconds=duration
                )

                self._increment("completed")

                print(
                    f"\n[Worker] Completed {incident_id}\n"
                )

                return

            except Exception as error:

                last_error = str(error)

                print(
                    f"[Worker] {incident_id} "
                    f"attempt {attempt} failed: "
                    f"{last_error}"
                )

                if attempt < self.max_attempts:
                    time.sleep(2)

        self._status(
            directory,
            "failed",
            error=last_error,
            attempts=self.max_attempts
        )

        self._increment("failed")

    def _run(self):

        while True:

            task = self.queue.get()

            try:

                if task is None:
                    return

                self._investigate(task)

            except Exception as error:

                self._increment("failed")

                print(
                    "[Worker] Unexpected error:",
                    error
                )

            finally:

                self.queue.task_done()

    def summary(self):

        with self.lock:
            return dict(self.stats)

    def shutdown(self):

        with self.lock:

            if not self.accepting:
                return

            self.accepting = False

        print(
            "\n[Worker] Waiting for investigations..."
        )

        self.queue.join()

        self.queue.put(None)

        self.thread.join()

        print("[Worker] Shutdown complete")
