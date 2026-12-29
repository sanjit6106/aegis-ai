import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.replays import Replays
from src.mlops.monitor import monitor
from src.mlops.registry import ARTIFACTS, catalog, digest, register, verified_manifest
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, SAFETY
from src.anomaly_v2.frozen_config import sha256_file

META = {"machine": "machine-1-8", "config_id": 3365, "model_version": "2.0"}


def sample(i, value=0.1):
    return dict(**META, **SAFETY, time_step=i, anomaly_score=value, is_anomaly=value >= .99,
                inference_latency_ms=5)


def test_distinct_releases_are_immutable(tmp_path):
    entry = {"identity": META, "release_id": digest(META), **SAFETY}
    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(lambda _: register(tmp_path, entry), range(8)))) == 1
    assert len(catalog(tmp_path)) == 1
    newer = {**META, "model_version": "2.1"}
    register(tmp_path, {"identity": newer, "release_id": digest(newer), **SAFETY})
    assert len(catalog(tmp_path)) == 2
    with pytest.raises(ValueError):
        register(tmp_path, {**entry, "identity": newer})
    file = next(tmp_path.rglob("*.json"))
    file.write_text(json.dumps({**entry, "identity": {"machine": "changed"}}))
    with pytest.raises(ValueError):
        catalog(tmp_path)


@pytest.mark.parametrize("issue", ["machine", "hash", "missing", "tampered"])
def test_artifact_mismatch(tmp_path, issue):
    manifest = dict(machine="m", config_sha256="config", artifacts={})
    for name in ARTIFACTS:
        file = tmp_path / name
        file.write_text("model")
        manifest["artifacts"][name] = sha256_file(file)
    path = tmp_path / "training_manifest.json"
    path.write_text(json.dumps(manifest))
    assert verified_manifest(tmp_path, "m", "config") == manifest
    if issue == "machine":
        manifest["machine"] = "other"
    elif issue == "hash":
        manifest["config_sha256"] = "other"
    elif issue == "missing":
        manifest["artifacts"].pop("lstm_v2.pt")
    else:
        (tmp_path / "autoencoder_v2.pt").write_text("changed")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verified_manifest(tmp_path, "m", "config")


def test_score_and_latency_signals():
    rows = [sample(i, int(i >= 100)) for i in range(200)]
    for row in rows[-20:]:
        row["inference_latency_ms"] = 200
    result = monitor(rows, META)
    assert result["ks_distance"] == 1 and result["anomaly_rate"] == .5
    assert result["signals"] == ["score_shift", "high_latency"]
    assert not result["accuracy_assessed"] and not result["deployment_approved"]


def test_rolling_nonoverlapping_windows():
    assert monitor([], META)["anomaly_rate"] is None
    assert monitor([sample(i) for i in range(199)], META)["ks_distance"] is None
    rows = [sample(i, int(100 <= i < 200)) for i in range(300)]
    assert monitor(rows, META)["ks_distance"] == 0
    rows.pop(120)
    result = monitor(rows, META)
    assert result["ks_distance"] is None and result["step_gaps"] == 1


@pytest.mark.parametrize("override", [
    {"anomaly_score": float("nan")}, {"anomaly_score": 4},
    {"machine": "other"}, {"config_id": 1}, {"early_prediction_enabled": True},
    {"inference_latency_ms": -1}, {"time_step": 0},
])
def test_data_quality(override):
    rows = [sample(0), {**sample(1), **override}]
    result = monitor(rows, META)
    assert result["samples"] == result["invalid_rows"] == 1
    assert result["signals"] == ["data_quality"]


def test_monitor_api(tmp_path, monkeypatch):
    runs = Replays(tmp_path)
    directory = runs.directory / "12345678"
    directory.mkdir(parents=True)
    (directory / "model_metadata.json").write_text(json.dumps(META))
    (directory / "predictions.jsonl").write_text(json.dumps(sample(1))+"\n")
    store = InvestigationStore(Database(tmp_path / "test.db"))
    with TestClient(create_app(store=store, replays=runs), base_url="http://localhost") as client:
        data = client.get("/api/v1/replays/12345678/monitoring").json()
        assert data["samples"] == 1 and data["release_id"] is None
        assert client.get("/api/v1/replays/99999999/monitoring").status_code == 404
        def broken(root):
            raise ValueError("details")
        monkeypatch.setattr("src.api.main.inventory", broken)
        assert client.get("/api/v1/models/releases").status_code == 503
