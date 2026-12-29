"""Real SMD inference, PostgreSQL and Kafka. No live LLM dependency."""
import json
import sys
import time

from confluent_kafka import Consumer
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.replays import Replays
from src.persistence.database import configured_database
from src.streaming.consumer import Inbox, consume_one
from src.streaming.kafka import TOPICS


def test_replay_to_postgres_and_kafka(tmp_path, dsn, broker, monkeypatch):
    import src.run_live_v2 as runner
    from src.agents import nodes
    from src.agents.workflow import build_workflow

    class OfflineModel:
        def with_structured_output(self, schema, **kwargs):
            self.schema = schema
            return self

        def invoke(self, messages):
            if self.schema is nodes.CriticDecision:
                return self.schema(accepted=True, feedback="review")
            return self.schema(checks=["timeline"])

    class OfflineExecutor:
        def invoke(self, state, **kwargs):
            return build_workflow().invoke(state)

    monkeypatch.setattr(nodes, "get_llm", OfflineModel)
    monkeypatch.setattr(nodes, "invoke_agent", lambda *args: "offline")
    monkeypatch.setattr(runner, "CancellableWorkflowExecutor", OfflineExecutor)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("AEGIS_DATABASE_URL", dsn)
    monkeypatch.setenv("AEGIS_KAFKA_BOOTSTRAP_SERVERS", broker)
    monkeypatch.setattr(sys, "argv", ["runner", "--start", "2100", "--limit", "20",
                                      "--interval", "0", "--max-investigations", "1"])
    runner.main()
    summary = json.loads(next(tmp_path.rglob("live_summary.json")).read_text())
    run_id = summary["run_id"]
    assert summary["monitoring"]["samples"] == 20
    assert summary["monitoring"]["release_id"] == summary["release_id"]
    assert summary["kafka"]["drained"] and not summary["kafka"]["failures"]
    with TestClient(create_app(replays=Replays(tmp_path)), base_url="http://localhost") as client:
        releases = client.get("/api/v1/models/releases").json()
        assert releases["registered"][0]["release_id"] == summary["release_id"]
        assert client.get(f"/api/v1/replays/{run_id}/monitoring").json() == summary["monitoring"]
        assert client.get("/api/v1/streaming").json()["kafka_configured"]
        item, = client.get("/api/v1/investigations", params={"run_id": run_id}).json()
        assert item["status"] == "awaiting_human_review"
        assert client.get("/api/v1/investigations/" + item["incident_id"] + "/report").is_success

    inbox = Inbox(configured_database())
    consumer = Consumer({"bootstrap.servers": broker, "group.id": "integrated-" + run_id,
                         "enable.auto.commit": False, "auto.offset.reset": "earliest"})
    try:
        consumer.subscribe(list(TOPICS.values()))
        deadline = time.monotonic() + 25
        counts = {}
        while time.monotonic() < deadline:
            consume_one(consumer, inbox)
            with inbox.database.connection() as db:
                counts = {r["kind"]: r["n"] for r in db.execute(
                    "SELECT kind, COUNT(*) AS n FROM kafka_inbox WHERE run_id=? GROUP BY kind",
                    (run_id,))}
            if sum(counts.values()) == summary["kafka"]["published"]:
                break
        assert counts["telemetry"] == 20
        assert set(counts) == set(TOPICS)
        assert sum(counts.values()) == summary["kafka"]["published"]
    finally:
        consumer.close()
