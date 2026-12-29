"""Offline, explicit copy of a quiescent V2 SQLite database to empty PostgreSQL."""
import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from src.api.records import Acknowledgements
from src.persistence.database import configured_database

COLUMNS = {
    "investigations": "incident_id run_id machine status payload_json result_json error attempts "
                      "created_at updated_at human_approval_required automatic_remediation_allowed "
                      "deployment_approved worker_id lease_token claimed_at lease_expires_at "
                      "heartbeat_at early_prediction_enabled",
    "investigation_events": "event_id incident_id event_type details_json created_at",
    "incident_acknowledgements": "run_id incident_id operator acknowledged_at",
}


def copy_snapshot(path, destination):
    if destination.backend != "postgresql":
        raise ValueError("Set AEGIS_DATABASE_URL to an empty PostgreSQL destination")
    Acknowledgements(destination)
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source, destination.connection() as db:
        source.execute("BEGIN")
        if source.execute("PRAGMA user_version").fetchone()[0] != 2:
            raise ValueError("Expected a schema V2 source")
        if source.execute("SELECT 1 FROM investigations WHERE status='investigating'").fetchone():
            raise ValueError("Stop workers and resolve active investigations first")
        db.execute("LOCK TABLE investigations, investigation_events, incident_acknowledgements "
                   "IN ACCESS EXCLUSIVE MODE")
        counts = {}
        for table, columns in COLUMNS.items():
            if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                raise ValueError("Destination must be empty")
            if table == "incident_acknowledgements" and not source.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone():
                continue
            fields = ", ".join(columns.split())
            params = ", ".join("?" for _ in columns.split())
            counts[table] = 0
            for row in source.execute(f"SELECT {fields} FROM {table}"):
                db.execute(f"INSERT INTO {table} ({fields}) VALUES ({params})", row)
                counts[table] += 1
        db.execute("""SELECT setval(pg_get_serial_sequence('investigation_events','event_id'),
                    COALESCE(MAX(event_id), 1), COUNT(*) > 0) FROM investigation_events""")
        return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(copy_snapshot(args.source, configured_database()))
