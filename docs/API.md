# Aegis AI local API

Use Python 3.11 in the project virtual environment. From the repository root run

```bash
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [interactive API documentation](http://127.0.0.1:8000/docs) or
[OpenAPI JSON](http://127.0.0.1:8000/openapi.json). The service is for a trusted
local machine. There is no authentication. Keep the loopback binding and use
one worker without hot reload. Process ownership is local to that server.
Browser requests must be same-origin. Operator names are self-reported.

## Check readiness and run the example

```bash
base=http://127.0.0.1:8000
curl "$base/health/ready"
curl "$base/api/v1/model"
curl -X POST "$base/api/v1/replays" -H 'Content-Type: application/json' \
  -d '{"machine":"machine-1-8","start":2100,"limit":20,"interval":0.05,"max_investigations":0}'
```

Copy the returned eight-character run ID into the commands below.
The runner reconstructs detector state before emitting observations.
HTTP 202 means the process started. Check its status for the final result.
A second active request returns 409. Set max_investigations to 1 to include
a local Ollama investigation. The default is 0 and the maximum is 5.
The interval is in seconds. The maximum replay length is 50,000 observations.

```bash
run=87692efc
curl "$base/api/v1/replays/$run"
curl "$base/api/v1/telemetry?run_id=$run&after_step=2100&limit=20"
curl "$base/api/v1/telemetry/latest?run_id=$run"
curl "$base/api/v1/incidents?run_id=$run"
curl "$base/api/v1/investigations?run_id=$run"
# Only while the API-owned replay is active
curl -X POST "$base/api/v1/replays/$run/stop"
```

Stop requests signal the CLI with SIGINT. Allow it to write its summary.
Server shutdown also requests cancellation. A server restart does not adopt
or stop an existing external process. Use the Phase 12 CLI for expired-claim
recovery. Existing CLI output directories are readable as history.

## Streams and records

Connect to `ws://127.0.0.1:8000/api/v1/ws/telemetry/RUN_ID?after_step=2100`.
The stream reads complete prediction rows in order, then follows new rows
for an active API replay. Each message has type telemetry, run_id and data.
Reconnect with the last received time_step as the exclusive after_step cursor.
The final end message includes run_id and status. HTTP history uses the same
cursor and defaults to 100 records. Host measurements at
`GET /api/v1/telemetry/host` are sampled separately with psutil, cached for one
second and excluded from SMD inference.

- GET /health/live checks the API. GET /health/ready checks SQLite integrity
  and the frozen configuration and evaluation. The CLI checks model weights
  when constructing the detector. Readiness does not certify model quality.
- GET /api/v1/status returns the active replay, safety flags and investigation counts.
- GET /api/v1/replays lists recent runs. List endpoints for replays, incidents
  and investigations support limit and offset. The maximum page size is 200.
- GET /api/v1/incidents/ID?run_id=RUN_ID returns the latest lifecycle state.
  POST to /api/v1/incidents/ID/acknowledge?run_id=RUN_ID with
  `{"operator":"name"}` records the first acknowledgement in SQLite.
  It cannot close an incident, authorize changes or trigger remediation.
- GET /api/v1/investigations/ID returns evidence and status. Append /events
  for audit history or /report for Markdown. A missing report returns 409.
- GET /api/v1/replays/RUN_ID/archived-reports lists older file-only reports.
  Append /ID for unvalidated historical text.

Runtime output goes to reports/runtime_v2/RUN_ID. By default the API opens data/state/aegis.db
on startup, applies the existing investigation schema migrations and adds the
acknowledgement table. Keep the database, runner logs and generated reports local.
The system remains experimental. Prediction, automatic remediation and
deployment approval are disabled. Human approval is mandatory.

See [optional PostgreSQL and Kafka services](SERVICES.md) and GET /api/v1/streaming.
