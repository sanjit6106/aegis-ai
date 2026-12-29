"""PostgreSQL adapter for the shared investigation SQL and state machine."""
from contextlib import contextmanager
import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from src.persistence.database import Database


class Session:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, query, params=()):
        # Internal static statements use qmark placeholders. Values stay bound.
        return self.connection.execute(query.replace("?", "%s"), params)


class PostgresDatabase:
    backend = "postgresql"
    claim_lock = " FOR UPDATE SKIP LOCKED"
    row_lock = " FOR UPDATE"

    def __init__(self, dsn):
        self._dsn = dsn
        with self.connection() as db:
            db.execute("SELECT pg_advisory_xact_lock(8135014)")
            db.execute("CREATE SCHEMA IF NOT EXISTS aegis")
            db.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
            row = db.execute("SELECT version FROM schema_version").fetchone()
            if row is None:
                Database._create_v1(db, identity="BIGSERIAL PRIMARY KEY")
                Database._migrate_v2(db)
                db.execute("INSERT INTO schema_version VALUES (2)")
            elif row["version"] != 2:
                raise RuntimeError("Unsupported PostgreSQL schema version")

    @contextmanager
    def connection(self):
        options = {}
        secret = os.getenv("AEGIS_PG_PASSWORD_FILE")
        if secret:
            options["password"] = Path(secret).read_text().rstrip("\r\n")
            if not options["password"]:
                raise ValueError("Empty PostgreSQL password file")
        with psycopg.connect(self._dsn, **options, row_factory=dict_row, connect_timeout=5,
                             application_name="aegis") as connection:
            connection.execute("SET LOCAL search_path TO aegis")
            connection.execute("SET LOCAL lock_timeout = '10s'")
            connection.execute("SET LOCAL statement_timeout = '30s'")
            yield Session(connection)

    @staticmethod
    def begin_write(db, run_id=None):
        # psycopg already opened a transaction. Serialize bounded admissions per run.
        if run_id is not None:
            db.execute("SELECT pg_advisory_xact_lock(8135015, hashtext(?))", (run_id,))

    def health(self):
        with self.connection() as db:
            row = db.execute("SELECT version FROM schema_version").fetchone()
            db.execute("SELECT incident_id FROM investigations LIMIT 0")
            return {"backend": self.backend, "healthy": row["version"] == 2,
                    "schema_version": row["version"]}
