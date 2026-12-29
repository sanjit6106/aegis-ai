import os
import sqlite3

from pathlib import Path
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB_PATH = (
    ROOT / "data" / "state" / "aegis.db"
)


def configured_database():
    dsn = os.getenv("AEGIS_DATABASE_URL")
    if dsn is None:
        return Database()
    if not dsn.startswith(("postgresql://", "postgres://")):
        raise ValueError("Expected PostgreSQL URL or unset AEGIS_DATABASE_URL")
    from src.persistence.postgres import PostgresDatabase
    return PostgresDatabase(dsn)


class Database:
    backend = "sqlite"
    claim_lock = row_lock = ""

    @staticmethod
    def begin_write(db, run_id=None):
        db.execute("BEGIN IMMEDIATE")


    def __init__(self, path=DEFAULT_DB_PATH):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize()

    @contextmanager
    def connection(self):

        connection = sqlite3.connect(
            self.path,
            timeout=10.0
        )

        connection.row_factory = sqlite3.Row

        try:

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            connection.execute(
                "PRAGMA busy_timeout = 10000"
            )

            connection.execute(
                "PRAGMA synchronous = FULL"
            )

            yield connection

            connection.commit()

        except BaseException:

            connection.rollback()

            raise

        finally:

            connection.close()

    def initialize(self):

        with self.connection() as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2):
                raise RuntimeError(f"Unsupported database schema version {version}")
            if version == 0:
                self._create_v1(connection)
            if version < 2:
                self._migrate_v2(connection)
                connection.execute("PRAGMA user_version = 2")

    @staticmethod
    def _create_v1(connection, identity="INTEGER PRIMARY KEY AUTOINCREMENT"):
        # executescript would implicitly commit the migration transaction.
        schema = f"""
                CREATE TABLE IF NOT EXISTS investigations (

                    incident_id TEXT PRIMARY KEY,

                    run_id TEXT NOT NULL,

                    machine TEXT NOT NULL,

                    status TEXT NOT NULL CHECK (
                        status IN (
                            'queued',
                            'investigating',
                            'awaiting_human_review',
                            'unresolved_requires_review',
                            'cancelled',
                            'timed_out',
                            'failed'
                        )
                    ),

                    payload_json TEXT NOT NULL,

                    result_json TEXT,

                    error TEXT,

                    attempts INTEGER NOT NULL DEFAULT 0,

                    created_at TEXT NOT NULL,

                    updated_at TEXT NOT NULL,

                    human_approval_required INTEGER
                        NOT NULL DEFAULT 1
                        CHECK (human_approval_required = 1),

                    automatic_remediation_allowed INTEGER
                        NOT NULL DEFAULT 0
                        CHECK (automatic_remediation_allowed = 0),

                    deployment_approved INTEGER
                        NOT NULL DEFAULT 0
                        CHECK (deployment_approved = 0)

                );

                CREATE TABLE IF NOT EXISTS investigation_events (

                    event_id {identity},

                    incident_id TEXT NOT NULL,

                    event_type TEXT NOT NULL,

                    details_json TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    FOREIGN KEY (incident_id)
                        REFERENCES investigations(incident_id)

                );

                CREATE INDEX IF NOT EXISTS
                    idx_investigations_status
                ON investigations(status);

                CREATE INDEX IF NOT EXISTS
                    idx_investigations_run_id
                ON investigations(run_id);

                CREATE INDEX IF NOT EXISTS
                    idx_events_incident_id
                ON investigation_events(incident_id);

        """
        for statement in schema.split(";"):
            if statement.strip():
                connection.execute(statement)

    @staticmethod
    def _migrate_v2(connection):
        for column in ("worker_id", "lease_token", "claimed_at",
                       "lease_expires_at", "heartbeat_at"):
            connection.execute(f"ALTER TABLE investigations ADD COLUMN {column} TEXT")
        connection.execute("""
            ALTER TABLE investigations ADD COLUMN early_prediction_enabled
            INTEGER NOT NULL DEFAULT 0 CHECK (early_prediction_enabled = 0)
        """)
        connection.execute("""
            CREATE INDEX idx_investigations_queue
            ON investigations(status, created_at, incident_id)
        """)

    def health(self):

        with self.connection() as connection:

            integrity = connection.execute(
                "PRAGMA quick_check"
            ).fetchone()[0]

            journal_mode = connection.execute(
                "PRAGMA journal_mode"
            ).fetchone()[0]

            schema_version = connection.execute(
                "PRAGMA user_version"
            ).fetchone()[0]

        return {
            "database_path": str(self.path),
            "healthy": integrity == "ok",
            "integrity": integrity,
            "journal_mode": journal_mode,
            "schema_version": schema_version
        }