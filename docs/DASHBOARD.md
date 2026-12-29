# React dashboard and model operations

The dashboard is built locally and served by FastAPI on the same origin.
From the repository root, use Node 22.21 or a compatible release, npm and
the existing Python virtual environment. After a fresh checkout, build before
starting FastAPI. The current workspace already contains the build.

```bash
npm --prefix dashboard ci
npm --prefix dashboard run build
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [Aegis AI](http://127.0.0.1:8000/dashboard/). Keep the server local.
There is no user authentication. See [API](API.md) and [services](SERVICES.md)
for configuration. No additional Node server is needed. Restart the API after
the first build. Font, script and style assets are served locally.

## Using the workspace

- Overview follows the selected replay's prediction stream and shows its last
  50, 100 or 500 steps. The cursor resumes after the last received step.
  Reported latency is inference time. During playback the dashboard uses the
  recent window for P95 and switches to the run summary when available.
  Host metrics are separate from SMD inference.
- Incidents shows detector lifecycle state and operator acknowledgements.
  An acknowledgement records receipt only. It cannot authorize changes.
- Investigations opens the report, evidence and audit history where available.
  Legacy reports are labelled unvalidated. Markdown is displayed as plain text.
- Replays lists recent runs. Start with machine-1-8 at step 2100, 200 observations
  and zero investigations. Increase the investigation budget only with Ollama
  running. Only one API replay may run at a time. Stop targets the run named
  on the button. The UI requests up to 200 runs, incidents and investigations
  per list. Use the paginated API for older records.
- Model health shows current artifact integrity, registered releases, frozen
  evaluation results and monitoring for the selected replay. All model versions
  remain experimental. Human review is required.

## Release tracking

```bash
.venv/bin/python -m src.mlops
```

This verifies all configured machine bundles and registers their manifests in
reports/model_registry. Each release ID hashes the machine identifier, model
version, configuration ID and hashes of the configuration, evaluation, training
manifest and eight artifact files. Re-registering identical content preserves
the original timestamp. The catalog stores metadata only. Back up model weights
separately if historical restoration is needed. Trusted local manifests are
required. Checksums detect mismatch and do not authenticate the source.

New runs register the selected bundle and record its release ID in model_metadata.json
and live_summary.json. Resume rejects a changed release for fingerprinted runs.
Older runs lack this check and are labelled unverified. The current inventory
is available from GET /api/v1/models/releases. No model is promoted or retrained.

## Runtime monitoring

GET /api/v1/replays/RUN_ID/monitoring computes diagnostics on complete prediction
rows. The dashboard polls while Model health is open. New run summaries save
the same diagnostics. Invalid rows include invalid scores, latency, safety flags,
machine or model mismatches and non-increasing steps. A gap counts one discontinuity.

The first and latest 100 scores form disjoint windows after 200 valid, consecutive
observations. The two-sample Kolmogorov–Smirnov distance measures the largest
difference between the two empirical cumulative distributions. A distance at
least 0.20 raises a review signal. Missing steps or invalid rows suppress that
comparison. P95 inference above 100 ms raises a separate signal. The window and
distance threshold are initial heuristics. Neither signal establishes accuracy
loss or predicts failure. There is no automatic remediation or retraining.

## Test commands

```bash
npm --prefix dashboard test
npm --prefix dashboard run build
npm --prefix dashboard run test:browser
.venv/bin/python -m pytest tests/ -q
```

Browser tests use installed Chrome, temporary storage, fixture telemetry and an
isolated process double. They require local model artifacts and the frozen
evaluation. See SERVICES.md to enable the seven service integration tests.
