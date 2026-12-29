"""Export model outputs only from the recorded SMD replay. No prompts, host data or weights."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "b3ad849e"


def prepare():
    runtime = ROOT / "reports/runtime_v2" / RUN
    summary = json.loads((runtime / "live_summary.json").read_text())
    fields = ["time_step", "anomaly_score", "is_anomaly", "inference_latency_ms", "detector_scores"]
    observations = [[row[key] for key in fields] for row in
                    map(json.loads, (runtime / "predictions.jsonl").read_text().splitlines())]
    incidents = [row["incident"] for row in
                 map(json.loads, (runtime / "incidents.jsonl").read_text().splitlines())
                 if row["event"] == "incident_closed"]
    evidence = json.loads((ROOT / "reports/investigations_v2" / RUN /
                           incidents[0]["incident_id"] / "diagnostic_evidence.json").read_text())
    gate = json.loads((ROOT / "reports/anomaly_v2/heldout/deployment_acceptance.json").read_text())
    recording = dict(run_id=RUN, fields=fields, observations=observations, incidents=incidents,
                     ranking=evidence["ranked_hypotheses"][:3], gate=gate,
                     summary={key: summary[key] for key in (
                         "machine", "status", "config_id", "model_version", "observations_processed",
                         "anomalous_observations", "incidents_created", "p95_inference_latency_ms")})
    (ROOT / "demo/recording.json").write_text(json.dumps(recording, allow_nan=False))


if __name__ == "__main__":
    prepare()
