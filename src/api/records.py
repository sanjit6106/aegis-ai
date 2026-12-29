"""Read append-only V2 streams without loading the full telemetry file."""
import json
from datetime import datetime, timezone

from fastapi import HTTPException

from src.persistence.investigation_store import SAFETY


def batch(path, offset, limit):
    rows = []
    if not path.is_file():
        return rows, offset
    with path.open("rb") as stream:
        stream.seek(offset)
        while len(rows) < limit:
            line = stream.readline()
            if not line.endswith(b"\n"):
                break  # retry an incomplete final row on the next poll
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError
                json.dumps(item, allow_nan=False)
            except ValueError as error:
                raise HTTPException(503, "Malformed runtime event") from error
            rows.append(item)
            offset = stream.tell()
    return rows, offset


def records(path):
    offset = 0
    while True:
        rows, offset = batch(path, offset, 128)
        yield from rows
        if len(rows) < 128:
            return


def incidents(folder):
    latest = {}
    for row in records(folder / "incidents.jsonl"):
        if "incident" in row:
            item = row["incident"]
            latest[item["incident_id"]] = {**item, **SAFETY}
    return latest


class Acknowledgements:
    """Operator acknowledgement is separate from detection and remediation."""
    def __init__(self, database):
        self.database = database
        with database.connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS incident_acknowledgements (
                    run_id TEXT NOT NULL, incident_id TEXT NOT NULL,
                    operator TEXT NOT NULL, acknowledged_at TEXT NOT NULL,
                    PRIMARY KEY(run_id, incident_id)
                )
            """)

    def record(self, run_id, incident_id, operator):
        with self.database.connection() as db:
            db.execute("""
                INSERT INTO incident_acknowledgements VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, incident_id) DO NOTHING
            """, (run_id, incident_id, operator, datetime.now(timezone.utc).isoformat()))
        return self.for_run(run_id)[incident_id]

    def for_run(self, run_id):
        with self.database.connection() as db:
            rows = db.execute("""
                SELECT incident_id, operator, acknowledged_at
                FROM incident_acknowledgements WHERE run_id = ?
            """, (run_id,))
            return {row["incident_id"]: dict(row) for row in rows}


def latest_record(path):
    """Scan backwards to the last complete line, including during a write."""
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(0, 2)
        pos = stream.tell()
        end = None
        while pos:
            size = min(pos, 8192)
            pos -= size
            stream.seek(pos)
            block = stream.read(size)
            if end is None:
                newline = block.rfind(b"\n")
                if newline == -1:
                    continue
                end = pos + newline
                block = block[:newline]
            previous = block.rfind(b"\n")
            if previous >= 0 or pos == 0:
                rows, _ = batch(path, pos + previous + 1, 1)
                return rows[0] if rows else None
    return None
