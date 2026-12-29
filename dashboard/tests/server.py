import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.api.main import create_app
from src.api.replays import Replays
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore

with TemporaryDirectory() as folder:
    root = Path(folder)
    process = Mock()
    process.poll.return_value = None
    def stop(_signal):
        process.poll.return_value = -2
    process.send_signal.side_effect = stop
    runs = Replays(root, launch=Mock(return_value=process))
    source = root / "data/raw/smd/test"
    source.mkdir(parents=True)
    (source / "machine-1-8.txt").write_text("1\n"*2300)
    path = runs.directory / "0123abcd"
    path.mkdir(parents=True)
    summary = dict(status="completed", machine="machine-1-8", model_version="2.0", config_id=3365)
    (path / "model_metadata.json").write_text(json.dumps(summary))
    (path / "live_summary.json").write_text(json.dumps(summary))
    with (path / "predictions.jsonl").open("w") as output:
        for i in range(100):
            score = 1 if i == 42 else (i % 19) / 20
            print(json.dumps(dict(**summary, time_step=i, anomaly_score=score, is_anomaly=i==42,
                                  human_approval_required=True, automatic_remediation_allowed=False,
                                  deployment_approved=False, early_prediction_enabled=False,
                                  anomaly_threshold=.99, inference_latency_ms=5,
                                  detector_scores=dict(lstm=score, autoencoder=score,
                                                       isolation_forest=score))), file=output)
    incident = dict(incident_id="AEGIS-TEST", opened_step=42, maximum_anomaly_score=1,
                    machine="machine-1-8", status="closed")
    (path / "incidents.jsonl").write_text(json.dumps({"incident": incident})+"\n")
    store = InvestigationStore(Database(root/"test.db"))
    store.create("AEGIS-TEST", path.name, incident["machine"], {})
    store.transition("AEGIS-TEST", "investigating")
    store.transition("AEGIS-TEST", "awaiting_human_review", result={"final_report":"Review this incident"})
    uvicorn.run(create_app(store=store, replays=runs), host="127.0.0.1", port=18761)
