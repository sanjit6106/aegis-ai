# Aegis AI engineering instructions

Read PROJECT_STATUS.md first and check the working tree. Preserve existing changes.
Use the actual source, tests and evaluation reports to verify progress.

## Safety and scope

Aegis AI is experimental. Keep human_approval_required=True,
automatic_remediation_allowed=False, deployment_approved=False and
early_prediction_enabled=False. Recovery recommendations require human review.
Do not claim reliable failure prediction or production readiness.

Preserve datasets, trained models, existing code and frozen evaluation artifacts.
Avoid unnecessary training. Never commit secrets, runtime databases, model weights
or large datasets. Obtain approval before pushing or deploying.

## Workflow

Work one approved phase at a time. Add automated tests for each new component.
Run `.venv/bin/python -m pytest tests/ -q` and report actual results and gaps.
Use temporary databases for tests. Update PROJECT_STATUS.md after verification
and stop for review before implementing the next phase.

Prefer local open-source dependencies suitable for an 8 GB Apple Silicon Mac.
Use Python 3.11 and the existing virtual environment. Local investigations use
Ollama with qwen2.5:3b. Keep offline tests independent of Ollama.

## Navigation

- src/run_live_v2.py runs SMD replay and generates local reports.
- src/anomaly_v2 and src/inference handle detection and incident creation.
- src/investigation, src/reliability and src/agents run investigations.
- src/persistence manages SQLite and PostgreSQL investigation state and ownership.
- src/api serves the local FastAPI application. src/streaming handles optional Kafka delivery.
- See docs/SERVICES.md for isolated integration tests. Use temporary local services
  for testing and leave existing databases and broker offsets untouched.
- reports/anomaly_v2/heldout and reports/optimization/final hold evaluation results.
- dashboard contains the React app served by FastAPI at /dashboard/. See docs/DASHBOARD.md
  for build and test commands. src/mlops handles release manifests and monitoring.
