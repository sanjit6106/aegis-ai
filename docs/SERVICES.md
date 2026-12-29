# PostgreSQL and Kafka

SQLite and local JSONL are the defaults. Both integrations are opt-in. Export
settings in the shell that starts the API, runner or consumer. The application
does not automatically load .env files. Install requirements.txt in the project
virtual environment. Do not put credentials in tracked files.

## PostgreSQL

Use a dedicated database and role with permission to create the aegis schema.
On a local PostgreSQL server with an existing database named aegis, set

```bash
export AEGIS_DATABASE_URL=postgresql://localhost/aegis
```

Supply credentials via pgpass or the local environment. Starting the API
initializes the tables. GET /health/ready returns the selected backend.
An invalid URL or database error does not silently switch to SQLite.
PostgreSQL stores investigations, audit events, acknowledgements and the
optional Kafka inbox. Prediction files, incident history and report exports
remain local. Keep the same filesystem for the runner and API.

The investigation state machine uses row locks for owner checks, SKIP LOCKED
for competing claims and recovery, and per-run transaction advisory locks for
bounded admission. The short transactions use independent connections.
Run clocks should agree because lease deadlines use UTC application time.

### Optional one-time import

Stop all writers first. Back up the source and verify it is at schema V2.
Resolve outstanding investigating records on the original backend first.
Choose an **empty** PostgreSQL destination before running this command.

```bash
.venv/bin/python -m src.persistence.import_sqlite data/state/aegis.db
```

The import reads a SQLite snapshot and copies investigations, event IDs and
acknowledgements in a single destination transaction. It leaves the original
database and report files in place. The Kafka inbox is independent and is
not copied. There is no dual writing. Unset AEGIS_DATABASE_URL to use the
local SQLite database again. Changes made after switching are not synchronized.

## Kafka

Use a trusted single-node local broker with a plaintext loopback listener.
The configured bootstrap addresses must be localhost or 127.0.0.1 with a port.
With that broker running, create the topics, then start the consumer.

```bash
export AEGIS_KAFKA_BOOTSTRAP_SERVERS=127.0.0.1:9092
.venv/bin/python -m src.streaming init
.venv/bin/python -m src.streaming consume
```

In another shell export the same broker and database settings. Start the
[API](API.md) or the existing CLI, for example

```bash
.venv/bin/python -m src.run_live_v2 --start 2100 --limit 20 --max-investigations 0
```

GET /api/v1/streaming shows configuration and topic names. This does not probe
broker connectivity. GET /api/v1/replays/RUN_ID includes the final Kafka
delivery summary for new replays. A drained publisher means broker acknowledgement.
Consumer progress is separate.

| Topic | Local source |
| --- | --- |
| aegis.telemetry.v1 | predictions.jsonl |
| aegis.incidents.v1 | incidents.jsonl |
| aegis.investigations.v1 | worker lifecycle JSONL in investigations_v2 |
| aegis.runtime.v1 | lifecycle.jsonl |

Each topic starts with one partition and replication factor one. Messages
are keyed by run ID. V1 JSON includes kind, run_id, event_id, data, the
experimental mode and four safety flags. IDs combine the run ID, source
filename and byte position. Preserve the append-only files and per-file
.kafka-offset cursors. Cross-topic ordering is not guaranteed.

The producer runs in a background thread with bounded batches. A missing
broker does not stop inference. If drained is false, restore the broker
and retry the same run with its eight-character ID, for example

```bash
.venv/bin/python -m src.streaming publish 87692efc
```

This delivers remaining rows from the existing files without rerunning
inference. It does not rebuild events lost before file creation. Each run's
cursors belong to one broker deployment. Do not reuse them for a different
cluster. Malformed complete rows halt that stream at the bad row. Inspect
the source and retain backups before any repair.

Delivery is at least once. The consumer group aegis-inbox-v1 commits offsets
only after writing kafka_inbox. Replayed IDs are deduplicated and conflicting
payloads fail closed. Consumer errors leave the failing offset uncommitted.
Use one inbox database per consumer group. Do not change the destination
while the group is active. The consumer never triggers remediation.
Unset AEGIS_KAFKA_BOOTSTRAP_SERVERS to disable automatic publishing.

## Verification

The normal pytest command skips isolated service tests when their binaries
are unavailable. Set AEGIS_TEST_PG_BIN to the directory containing initdb
and pg_ctl. Set AEGIS_TEST_KAFKA_HOME to an extracted Kafka distribution and
AEGIS_TEST_JAVA to an absolute Java executable path. The integration fixtures
create a fresh PostgreSQL cluster with a private Unix socket, and an Apache
Kafka KRaft broker on temporary loopback ports. Tests use temporary data and
offline model responses. The combined replay needs the local frozen V2 models
and SMD data. No pre-existing PostgreSQL or Kafka service is required.

For the test runtimes installed in this workspace run

```bash
AEGIS_TEST_PG_BIN=.venv/phase-tests/pgserver/pginstall/bin \
AEGIS_TEST_JAVA="$PWD/.venv/phase-tests/jdk4py/java-runtime/bin/java" \
AEGIS_TEST_KAFKA_HOME=.venv/phase-tests/kafka_2.13-4.3.2 \
.venv/bin/python -m pytest tests/ -q
```
