"""Best-effort JSONL diagnostics, separate from the transactional SQLite audit."""
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


class LifecycleLog:
    def __init__(self, path, run_id, worker_id=None):
        self.path = Path(path)
        self.run_id = run_id
        self.worker_id = worker_id
        self.failures = 0
        self.lock = Lock()

    def emit(self, event, *, incident_id=None, status=None, attempt=None, error=None):
        # An explicit field list excludes workflow content, exception messages and leases.
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": "error" if error is not None else "info",
            "event": event,
            "run_id": self.run_id,
            "worker_id": self.worker_id,
            "incident_id": incident_id,
            "status": status,
            "attempt": attempt,
            "error_type": type(error).__name__ if error is not None else None,
        }
        with self.lock:
            try:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            except (OSError, TypeError, ValueError):
                self.failures += 1
