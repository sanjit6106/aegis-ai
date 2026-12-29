import json
import signal
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api.main import create_app
from src.api.replays import Replays
from src.persistence.database import Database
from src.persistence.investigation_store import InvestigationStore, SAFETY

BASE = "/api/v1"
RUN = "abcd0123"


@pytest.fixture
def api(tmp_path):
    store = InvestigationStore(Database(tmp_path / "api.db"))
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    runs = Replays(tmp_path, launch)
    path = runs.directory / RUN
    path.mkdir(parents=True)
    source = tmp_path / "data/raw/smd/test"
    source.mkdir(parents=True)
    (source / "machine-1-8.txt").write_text("1\n2\n")
    registry = Mock()
    registry.return_value.metadata.return_value = {
        "config_id": 3365, "supported_machines": ["machine-1-8"]}
    app = create_app(store=store, replays=runs, registry_factory=registry)
    with TestClient(app, base_url="http://localhost") as client:
        yield client, store, runs, path, registry


def test_health_and_metadata(api):
    client, store, _, _, registry = api
    assert client.get("/health/live").json()["status"] == "alive"
    assert client.get("/health/ready").json()["config_id"] == 3365
    for url in ("/health/ready", BASE + "/status", BASE + "/model"):
        data = client.get(url).json()
        assert all(data[k] is v for k, v in SAFETY.items())
    registry.side_effect = RuntimeError("private failure")
    assert client.get("/health/ready").status_code == 503
    assert client.get("/health/live").status_code == 200
    store.database.health = Mock(side_effect=sqlite3.OperationalError("sensitive"))
    response = client.get("/health/ready")
    assert response.status_code == 503 and "sensitive" not in response.text


@pytest.mark.parametrize("body", [
    {"machine": "../other"}, {"limit": 0}, {"limit": True}, {"limit": 50001},
    {"start": 2}, {"interval": -1}, {"max_investigations": 6},
    {"automatic_remediation_allowed": True}, {"command": "test"},
])
def test_replay_validation(api, body):
    client, _, runs, *_ = api
    assert client.post(BASE + "/replays", json=body).status_code == 422
    runs.launch.assert_not_called()


def test_replay_control(api):
    client, _, runs, *_ = api
    url = BASE + "/replays"
    response = client.post(url, json={})
    assert response.status_code == 202
    record = response.json()
    run_id = record["run_id"]
    assert record["request"]["max_investigations"] == 0
    assert runs.launch.call_args.kwargs["env"]["AEGIS_RESERVED_RUN_ID"] == run_id
    assert client.post(url, json={}).status_code == 409
    assert client.post(f"{url}/{RUN}/stop").status_code == 409
    assert client.get(BASE + "/status").json()["active_run_id"] == run_id
    for _ in range(2):
        assert client.post(f"{url}/{run_id}/stop").json()["status"] == "stopping"
    runs.process.send_signal.assert_called_once_with(signal.SIGINT)
    runs.process.poll.return_value = -2
    assert client.get(f"{url}/{run_id}").json()["status"] == "interrupted"
    assert len(client.get(url).json()) == 2
    assert client.get(url + "/missing").status_code == 404


def test_launch_failure(api):
    client, _, runs, *_ = api
    runs.launch.side_effect = OSError("private")
    assert client.post(BASE + "/replays", json={}).status_code == 503
    assert runs.active() is None


def test_browser_origin_and_host(api):
    client = api[0]
    assert client.post(BASE + "/replays", headers={"origin": "https://other"}, json={}).status_code == 403
    assert client.get("/health/live", headers={"host": "other"}).status_code == 400
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "ws://localhost" + BASE + "/ws/telemetry/" + RUN, headers={"origin": "https://other"}):
        pytest.fail("Cross-origin stream accepted")


def test_incident_latest_and_ack(api):
    client, _, _, path, _ = api
    rows = [dict(incident=dict(incident_id=name, status=status)) for name, status in
            [("a", "open"), ("b", "open"), ("a", "closed")]]
    (path / "incidents.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    url = BASE + "/incidents"
    query = {"run_id": RUN}
    assert client.get(url, params={**query, "status": "open"}).json()[0]["incident_id"] == "b"
    assert client.get(url + "/a", params=query).json()["status"] == "closed"
    assert client.get(url + "/unknown", params=query).status_code == 404
    ack = url + "/b/acknowledge"
    assert client.post(ack, params=query, json={"operator": " "}).status_code == 422
    for operator in ("first", "second"):
        result = client.post(ack, params=query, json={"operator": operator}).json()
        assert result["operator"] == "first" and result["human_approval_required"]
    assert client.get(url + "/b", params=query).json()["status"] == "open"


def test_investigations(api):
    client, store, *_ = api
    base = BASE + "/investigations"
    assert client.get(base + "/unknown").status_code == 404
    store.create("a", RUN, "machine", {"private": "secret"})
    token = store.claim_next("worker", 60)["lease_token"]
    assert client.get(base + "/a/report").status_code == 409
    assert client.get(base + "?status=unknown").status_code == 422
    for endpoint in ("?run_id=" + RUN, "/a", "/a/events"):
        result = client.get(base + endpoint)
        assert result.status_code == 200
        assert "secret" not in result.text and token not in result.text
    store.complete_owned("a", "worker", token,
                         {"final_report": "# Test", "evidence": {"metric": 1}})
    assert client.get(base + "/a").json()["evidence"]["metric"] == 1
    assert client.get(base + "/a/report").text == "# Test"
    assert len(client.get(base + "/a/events").json()) == 3


def test_telemetry_pagination_and_websocket(api):
    client, _, _, path, _ = api
    data = "".join(json.dumps({"time_step": i}) + "\n" for i in range(130))
    (path / "predictions.jsonl").write_text(data + '{"partial":')
    (path / "live_summary.json").write_text('{"status":"completed"}')
    response = client.get(BASE + "/telemetry", params={"run_id": RUN, "after_step": 126, "limit": 2})
    assert [r["time_step"] for r in response.json()] == [127, 128]
    with client.websocket_connect("ws://localhost" + BASE + "/ws/telemetry/" + RUN + "?after_step=127") as socket:
        assert [socket.receive_json()["data"]["time_step"] for _ in range(2)] == [128, 129]
        assert socket.receive_json()["status"] == "completed"


def test_corrupt_telemetry(api):
    client, _, _, path, _ = api
    (path / "predictions.jsonl").write_text("invalid\n")
    assert client.get(BASE + "/telemetry?run_id=" + RUN).status_code == 503
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
            "ws://localhost" + BASE + "/ws/telemetry/invalid"):
        pytest.fail("Invalid run accepted")


def test_investigation_pages(api):
    client, store, *_ = api
    for name in ["a", "b"]:
        store.create(name, RUN, "machine", {"x": 1})
    page = client.get(BASE + "/investigations?offset=1&limit=1").json()
    assert len(page) == 1 and "payload" not in page[0]
    assert client.get(BASE + "/investigations?run_id=invalid").status_code == 422


def test_archived_report_and_symlink(api):
    client, store, _, path, _ = api
    folder = path.parent.parent / "investigations_v2" / RUN
    (folder / "old").mkdir(parents=True)
    (folder / "old/incident_report.md").write_text("old report")
    (folder / "alias").symlink_to(folder / "old")
    url = f"{BASE}/replays/{RUN}/archived-reports"
    assert [r["incident_id"] for r in client.get(url).json()] == ["old"]
    assert "Unvalidated" in client.get(url + "/old").text
    assert client.get(url + "/alias").status_code == 404
    store.create("old", RUN, "machine", {})
    assert client.get(url).json() == []


def test_host_metrics_cached(api, monkeypatch):
    client = api[0]
    sampler = Mock()
    sampler.collect_metrics.return_value = {"cpu_percent": 20}
    monkeypatch.setattr("src.api.main.TelemetryCollector", lambda: sampler)
    for _ in range(2):
        data = client.get(BASE + "/telemetry/host").json()
        assert not data["inference_enabled"] and data["metrics"]["cpu_percent"] == 20
    sampler.collect_metrics.assert_called_once()


def test_shutdown_stops_child(api):
    client, _, runs, *_ = api
    client.post(BASE + "/replays", json={})
    process = runs.process
    process.poll.side_effect = [None, None, None, -2]
    runs.close()
    process.send_signal.assert_called_once_with(signal.SIGINT)
    process.wait.assert_called_once()
    assert runs.active() is None


def test_active_websocket_preserves_incomplete_row(api):
    client, _, runs, *_ = api
    run_id = client.post(BASE + "/replays", json={}).json()["run_id"]
    folder = runs.folder(run_id)
    predictions = folder / "predictions.jsonl"
    predictions.write_text('{"time_step": 1}\n{"time_step":')
    with client.websocket_connect(f"ws://localhost{BASE}/ws/telemetry/{run_id}") as socket:
        assert socket.receive_json()["data"]["time_step"] == 1
        with predictions.open("a") as stream:
            stream.write('2}\n')
        (folder / "live_summary.json").write_text('{"status":"completed"}')
        runs.process.poll.return_value = 0
        assert socket.receive_json()["data"]["time_step"] == 2
        assert socket.receive_json()["type"] == "end"


def test_latest_observation(api):
    client, _, _, folder, _ = api
    url = BASE + "/telemetry/latest?run_id=" + RUN
    assert client.get(url).status_code == 404
    (folder / "predictions.jsonl").write_text('{"time_step": 4}\n{"time_step": 5}\n{"time_')
    assert client.get(url).json()["time_step"] == 5
