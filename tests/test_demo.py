from fastapi.testclient import TestClient

from src.demo import demo_app


def test_recording_is_isolated_and_cannot_start_inference(tmp_path):
    with TestClient(demo_app(tmp_path), base_url="http://localhost") as client:
        assert client.get("/health/ready").is_success
        assert client.get("/api/v1/model").json()["recorded_demo"]
        assert client.post("/api/v1/replays", json={}).status_code == 409
        run, = client.get("/api/v1/replays").json()
        path = "/api/v1/replays/" + run["run_id"]
        assert client.get(path + "/monitoring").json()["samples"] == 200
        report, = client.get(path + "/archived-reports").json()
        assert report["validated"] is False
        assert "metric_12" in client.get(path + "/archived-reports/" + report["incident_id"]).text
        assert client.get("/api/v1/models/releases").json()["acceptance"]["criteria_passed"] == 1
