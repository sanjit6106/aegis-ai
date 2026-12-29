# Aegis AI development checkpoint

## Phases 18–20 — local infrastructure, evaluation and demonstration

The CPU image built and ran 40 steps of machine-1-8 offline with investigations
disabled. Readiness and dashboard checks returned HTTP 200. The disposable
container exited and the temporary Colima VM was stopped. Both Compose files
passed configuration checks. The combined Compose stack remains untested.

The full Python suite passed 316 tests in 33.01 seconds with temporary
PostgreSQL and Kafka. The CI subset passed 79 tests locally. Three Node tests
and the recorded Chrome walkthrough passed. See the [demo and architecture](README.md)
and [container instructions](docs/CONTAINERS.md).

The [independent audit](docs/EVALUATION.md) reproduced nine non-latency
metrics on existing data. The validation challenger increased false positives
without improving event recall. Configuration 3365 remains frozen. New labelled
telemetry from an unseen period or fleet is required to evaluate generalization.
No deployment, automatic action or model promotion was authorized.

## Phases 16 and 17 complete — dashboard and model operations

The full suite passed 304 Python tests in 33.68 seconds with PostgreSQL and Kafka
enabled. Three Node tests and three Playwright Chrome tests passed. The browser
checks use fixture telemetry and a replay process double. The combined service
test used real SMD inference and offline agent responses. Test servers stopped.

The [dashboard guide](docs/DASHBOARD.md) covers the React build, local startup
at /dashboard/, release registration, monitoring heuristics and limitations.
All five V2 machine releases were registered after verifying 40 artifacts.
New runs record release fingerprints. Older runs retain their original metadata.
Frozen evaluation results are unchanged. No automatic promotion or retraining.

## Phases 14 and 15 complete — PostgreSQL and Kafka

Full regression with temporary PostgreSQL 16.2 and Apache Kafka 4.3.2 passed
289 tests in 30.23 seconds. The standard offline run passed 282 tests and
skipped the seven opt-in service tests in 7.55 seconds. See
[service configuration and verification](docs/SERVICES.md).

Phase 14 added PostgreSQL support for investigation state, audit events,
leases and incident acknowledgements. The explicit SQLite snapshot importer
was tested on temporary records. No existing local state was migrated.

Phase 15 added a background Kafka publisher for four versioned topics,
per-file delivery checkpoints, backlog replay, a consumer with manual commits
and an idempotent SQL inbox. The integrated test used real SMD inference and
LangGraph with offline agent responses. It verified the PostgreSQL-backed
report through FastAPI and checked all four streams, including 20 predictions.
Service fixtures shut down their temporary servers. No permanent services
were installed. SQLite and Kafka-off remain the defaults. Delivery is at
least once and relies on local append-only replay files.

The React dashboard followed in Phase 16.

## Phase 13 complete — local FastAPI backend

270 offline tests passed in 8.14 seconds, including 23 API cases. Dependency
consistency passed. See [docs/API.md](docs/API.md) for the single-worker
startup command, endpoints, WebSocket protocol and operational limits.

- 13A/B — Liveness, SQLite and model readiness, metadata and system status.
- 13C/D — Incident lifecycle, durable operator acknowledgement, investigation
  summaries, evidence, events, Markdown and separate historical file reports.
- 13E/F/G — Host and replay telemetry, single-replay subprocess controls,
  historical and live WebSocket delivery with an exclusive step cursor.
- 13H — HTTP and WebSocket tests plus live loopback Uvicorn verification.

Replay 87692efc delivered 20 SMD observations and one incident opening at
step 2113. The WebSocket and HTTP rows matched. The stop endpoint interrupted
a881f9d9 after telemetry started. These runs used temporary API SQLite storage,
existing local models and no Ollama investigations. Generated runtime files
are ignored. The temporary verification server was stopped.

Local use only. No authentication. Acknowledgement records receipt only.
The API defaults to zero investigations. The service owns one active replay
per server process. It cannot adopt external runners after a restart.
PostgreSQL and Kafka were added in subsequent phases.

## Phase 12 complete

Final offline regression suite passed 247 tests in 7.63 seconds, including
25 new crash, validation and fault cases. Local Ollama and LangGraph replay
273bf12b processed 20 observations on machine-1-8 beginning at step 2100.
The investigation at step 2113 reached awaiting_human_review with 11 lease
renewals, no log write failures and a successful drain. Exported result JSON
matched SQLite. Total run time was 242.30 seconds. Storage was temporary.
Additional residual and timing checks were verified offline against eight
historical evidence snapshots. Phase 13 followed this checkpoint.

### 12D.3E — Process restart tests

tests/test_crash_restart.py kills an isolated worker process during execution
and after a terminal commit before export. Both cases verify SQLite integrity,
queued work, final reports and a single committed terminal event per task.
The workflow is simulated in these tests. They do not kill an Ollama server.
Execution is at least once. A crash may repeat work before the terminal commit.

### 12D.4 — Validation

The V2 pipeline binds evidence to the opening incident and telemetry window.
It checks finite values, detector contributions, metric coverage, residual and
timing arithmetic, rank scores and safety flags. Evidence uses incident_created_at
instead of an export clock. The V2 report agent selects check IDs from a
read-only catalog. Invalid selections fall back to history and mapping checks.
Markdown is rendered from measured evidence and validated again before commit.
Free-form agent analyses remain unverified internal material in the result JSON.
Earlier terminal records remain unchanged and are not retroactively validated.

### 12D.5 — Operational diagnostics

Per-run lifecycle.jsonl lives under reports/runtime_v2/RUN_ID. Each worker
writes worker-WORKER_ID.jsonl under reports/investigations_v2/RUN_ID.
These are best-effort logs containing event IDs, timestamps, status, attempts
and exception types. SQLite events are the authoritative audit trail. Check
log_write_failures in the runtime and worker summaries. Fault tests inject
storage errors, interrupted exports, unwritable logs and invalid agent outputs.

## 2026-12-29 — Phase 12D.3D verified

222 offline tests passed in 6.07 seconds, including 12 new recovery cases.
Tests used temporary SQLite databases and controlled workflows. Process crash
simulation and live integration checks remain in 12D.3E.

AEGIS_LEASE_SECONDS defaults to 60. A dedicated heartbeat renews ownership
every third of the lease during evidence generation and workflow execution.
A renewal error requests cooperative cancellation and fails the worker without
writing a terminal result. Restart the same run after expiration to recover.
AEGIS_MAX_CLAIMS defaults to 3 total claims, including the first. This is
independent of LLM retries. Expiration at the limit records a terminal failure.

Before claiming work and while idle, a running worker recovers expired leases
in its own run under a SQLite write lock. Unleased legacy rows are untouched.
Recovery can repeat computation. Ownership checks protect terminal writes and
in-progress artifact publication. Worker counters include lease_renewals,
requeued and recovery_exhausted.

After process exit, start the same run with --resume-investigations as below.
Resume drains available tasks and exits. It does not wait for live leases.
A claims_outstanding summary means active rows remain. Inspect their ownership
and rerun after expiry if the former worker has stopped.

## 2026-12-29 — Phase 12D.3C verified

210 offline tests passed in 4.13 seconds. The integrated runner now uses
data/state/aegis.db. Standalone workers default to investigations.db in their
output directory. Tests used temporary databases. A 20-observation SMD replay
starting at 2100 on machine-1-8 used real detection and evidence generation with
an offline workflow stub. The investigation reached awaiting_human_review and
its exported result matched SQLite. Live Ollama was not rerun in this phase.

Submissions persist versioned telemetry snapshots before acknowledgment.
Workers claim queued records by run ID and commit outcomes before report export.
Task attempts count claims. Successful executor results include workflow_attempts.
The initial fixed lease was superseded by the heartbeat policy in 12D.3D.

To drain an existing run, use
`.venv/bin/python -m src.run_live_v2 --machine MACHINE --resume-investigations RUN_ID`.
Specify the original machine and eight-character run ID. Resume rebuilds terminal
exports and drains all queued tasks without replaying telemetry. It preserves the
original summary and writes a separate resume summary. Normal replay starts a new run.

## 2026-12-29 — Phase 12D.3B verified

The offline regression suite passed 201 tests in 8.50 seconds, up from 179.
The persistence subset passed 44 tests, including 22 new lease and migration cases.
PyTorch required execution outside the sandbox on this Mac.

Phase 12D.2 integrated Ctrl+C verification passed during an active investigation.
Local run 17c0d4d0 on machine-1-8 cancelled AEGIS-EF8AF275, stopped the worker
and left no pending tasks. See reports/runtime_v2/17c0d4d0/live_summary.json.

Phase 12D.3A introduced SQLite state and event history. Phase 12D.3B adds
transactional schema v2 migration, atomic queue claims, worker ownership,
renewable leases and guarded terminal transitions. Tests used temporary databases.
Opening an existing v1 database with Database upgrades it automatically.

## Ownership contract

Use claim_next or claim_by_id with a worker ID and lease duration in seconds.
An unavailable task returns None. Retain the returned lease_token privately.
Ordinary reads omit it. Use renew_lease, complete_owned, fail_owned or cancel_owned
with the same worker ID and token. Invalid or expired ownership raises LeaseError.
Renewal sets expiry relative to the current UTC time. The original transition
method supports unleased records only. Expired claims are handled by the 12D.3D recovery scan.

## Evaluation constraints

Frozen ensemble 3365 passed 1/10 held-out deployment criteria. Streaming parity
passed. Early prediction passed 1/6 offline criteria and remains disabled.
Keep human approval mandatory, automatic remediation disabled and deployment
unapproved. The regression results measure software behavior only.
