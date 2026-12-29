# Aegis AI

A local incident investigation workbench for multivariate server telemetry.
Replay historical observations, inspect anomaly scores, trace an incident to
ranked metric hypotheses and review the evidence before deciding what to do.

![Aegis AI recorded replay dashboard](docs/overview.png)

**Experimental.** The frozen detector found 16 of 50 labelled events across
five held-out machines. Only latency passed the ten release checks. Early
prediction, automatic remediation and deployment remain disabled. Every
recovery recommendation requires human review.

## Try the recorded demo

From the repository root on macOS or Linux with Python 3.11 and Node 22,
use a fresh virtual environment or reuse the existing project environment.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r demo/requirements.txt
npm --prefix dashboard ci
npm --prefix dashboard run build
.venv/bin/python -m src.demo
```

Open the [dashboard](http://127.0.0.1:8000/dashboard/). The recording contains
200 observations and two incidents from a previous replay of the
[Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset).
The demo needs no weights, raw dataset, broker or language model.

1. Inspect the score history and incident markers on the overview.
2. Open **Investigations** and select **AEGIS-05965DAE**. Review the rank for
   `metric_12`. Its identity and causal role still require investigation.
3. Open **Model health** to inspect the failed release gate. Compare the
   [event and point results](docs/EVALUATION.md) before interpreting recall.

![Recorded evidence excerpt](docs/investigation.png)

New replays are blocked in demo mode. Acknowledgements use temporary SQLite
storage. Stop with Ctrl+C to discard the session. With Chrome installed and
port 8000 free, run `npm --prefix dashboard run demo:verify` to exercise the
walkthrough and regenerate the screenshots.

## Architecture

```mermaid
flowchart LR
  S[Historical SMD] --> D[Frozen V2 scoring]
  D --> I[Incident lifecycle]
  I --> E[Evidence and ranked hypotheses]
  E --> W[Investigation worker]
  W --> L[Local Ollama]
  L --> V[Response validation]
  V --> P[(SQLite or PostgreSQL)]
  D --> R[Replay reports]
  I --> R
  R --> K[Optional Kafka delivery]
  R --> M[Release and drift monitoring]
  M --> A[FastAPI]
  P --> A
  R --> A
  A --> U[React dashboard]
  U --> H[Human review]
```

| Area | Implementation |
| --- | --- |
| Replay and detection | `src/run_live_v2.py`, `src/anomaly_v2`, `src/inference` |
| Evidence, worker ownership and recovery | `src/investigation`, `src/agents`, `src/reliability`, `src/persistence` |
| Local API and event delivery | `src/api`, `src/streaming`, `dashboard` |
| Release tracking and audit | `src/mlops`, `src/evaluation`, `docs/phase19.json` |

The dashboard reads replay reports and investigation state through a single
local API worker. Host resource readings are separate from SMD inference.
Score drift can flag a distribution change. Measuring accuracy requires labels.

## Run inference locally

Install `requirements.txt` in the project environment. Restore the original
SMD files, held-out artifacts and frozen report at the
[documented paths](docs/CONTAINERS.md). Start with a bounded replay that
skips LLM investigations.

```sh
.venv/bin/python -m src.run_live_v2 --machine machine-1-8 --limit 200 --interval 0 --max-investigations 0
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Use local Ollama with `qwen2.5:3b` for investigations. Keep the unauthenticated
API on loopback. See the [API](docs/API.md), [dashboard and release
monitoring](docs/DASHBOARD.md), [optional services](docs/SERVICES.md) and
[container guide](docs/CONTAINERS.md).

## Verification

Run `.venv/bin/python -m pytest tests/ -q` in the full project environment
and `npm --prefix dashboard test` for dashboard logic. Service integration
tests require the isolated binaries in the services guide. CI runs a smaller
suite that requires no private model files. The [evaluation protocol](docs/EVALUATION_PROTOCOL.md)
and [project checkpoint](PROJECT_STATUS.md) describe the remaining evidence gap.
