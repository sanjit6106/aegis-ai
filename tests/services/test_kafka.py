import time
from confluent_kafka import Consumer
from src.persistence.database import Database
from src.streaming.__main__ import create_topics
from src.streaming.consumer import Inbox, consume_one
from src.streaming.kafka import Publisher, TOPICS, producer_for


def test_broker_delivery_restart_and_duplicates(broker, tmp_path):
    create_topics(broker)
    runtime = tmp_path / "abcd1234"
    runtime.mkdir()
    paths = [runtime / "predictions.jsonl", runtime / "incidents.jsonl",
             runtime / "lifecycle.jsonl", tmp_path / ("worker-" + "1"*32 + ".jsonl")]
    for file in paths:
        file.write_text('{"time_step":42}\n')
    publisher = Publisher(runtime, tmp_path, producer_for(broker))
    assert publisher.cycle() == 4
    again = Publisher(runtime, tmp_path, producer_for(broker))
    assert again.cycle() == 0
    # Simulate a crash between delivery and cursor replacement.
    (runtime / "predictions.jsonl.kafka-offset").write_text("0")
    assert again.cycle() == 1
    inbox = Inbox(Database(tmp_path / "events.db"))
    client = Consumer({"bootstrap.servers": broker, "group.id": "phase15",
                       "auto.offset.reset": "earliest", "enable.auto.commit": False})
    try:
        client.subscribe(list(TOPICS.values()))
        seen = []
        deadline = time.monotonic() + 25
        while len(seen) < 5 and time.monotonic() < deadline:
            result = consume_one(client, inbox)
            if result is not None:
                seen.append(result)
        assert len(seen) == 5 and sum(seen) == 4
    finally:
        client.close()
