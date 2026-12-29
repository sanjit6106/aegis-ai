"""Serve an isolated recorded walkthrough, without model weights or external services."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi import HTTPException

from src.api.main import create_app
from src.api.replays import ROOT, Replays
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, SAFETY


class RecordedRuns(Replays):
    def start(self, request, machines):
        raise HTTPException(409, "Recorded demo cannot start inference")


def demo_app(root):
    recording = json.loads((ROOT / "demo/recording.json").read_text())
    runs = RecordedRuns(root)
    run = recording["run_id"]
    folder = runs.directory / run
    folder.mkdir(parents=True)
    summary = recording["summary"]
    meta = {k: summary[k] for k in ("machine", "config_id", "model_version")}
    meta.update(operating_mode="experimental", **SAFETY)
    (folder / "model_metadata.json").write_text(json.dumps(meta))
    (folder / "live_summary.json").write_text(json.dumps({**summary, **SAFETY}))
    with (folder / "predictions.jsonl").open("w") as output:
        for values in recording["observations"]:
            row = dict(zip(recording["fields"], values, strict=True))
            print(json.dumps({**meta, **row, "anomaly_threshold": .99}), file=output)
    with (folder / "incidents.jsonl").open("w") as output:
        for item in recording["incidents"]:
            print(json.dumps({"event": "incident_closed", "incident": item}), file=output)

    incident = recording["incidents"][0]
    name = incident["incident_id"]
    report = root / "reports/investigations_v2" / run / name
    report.mkdir(parents=True)
    scores = [f"- {r['metric']} · {r['hypothesis_score']:.2f}/100" for r in recording["ranking"]]
    (report / "incident_report.md").write_text(
        f"Recorded evidence excerpt · {name}\n\n"
        f"Step {incident['opened_step']} · peak score {incident['maximum_anomaly_score']:.6f}\n\n"
        "Highest ranked hypotheses\n" + "\n".join(scores) +
        "\n\nThese anonymous metrics are clues only. Verify their mappings and inspect the "
        "history before drawing conclusions. No change is authorized."
    )

    class Snapshot:
        def metadata(self):
            return {**meta, "recorded_demo": True, "supported_machines": []}

    def recorded_inventory(_root):
        return {"machines": [], "registered": [], "acceptance": recording["gate"],
                "recorded_demo": True, **SAFETY}

    return create_app(store=InvestigationStore(Database(root / "demo.db")), replays=runs,
                      registry_factory=Snapshot, inventory_factory=recorded_inventory)


if __name__ == "__main__":
    if not (ROOT / "dashboard/dist/index.html").is_file():
        raise SystemExit("Build first with npm --prefix dashboard run build")
    with TemporaryDirectory() as directory:
        uvicorn.run(demo_app(Path(directory)), host="127.0.0.1", port=8000)
