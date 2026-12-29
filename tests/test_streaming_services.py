import json
from unittest.mock import Mock

import pytest

from src.persistence.database import Database, configured_database
from src.streaming.consumer import Inbox, consume_one
from src.streaming.kafka import Publisher, TOPICS, brokers, envelope


@pytest.fixture
def publisher(tmp_path):
    runtime = tmp_path / "1234abcd"
    runtime.mkdir()
    (runtime / "predictions.jsonl").write_text('{"time_step":1}\n')
    producer = Mock()
    producer.flush.return_value = 0
    producer.produce.side_effect = lambda *args, **kw: kw["on_delivery"](None, None)
    return Publisher(runtime, tmp_path, producer)


def test_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv("AEGIS_KAFKA_BOOTSTRAP_SERVERS", raising=False)
    assert brokers() == ""
    monkeypatch.setenv("AEGIS_DATABASE_URL", "invalid")
    with pytest.raises(ValueError):
        configured_database()


@pytest.mark.parametrize("address", ["other:9092", "localhost:0", "127.0.0.1:70000", "localhost"])
def test_invalid_broker(monkeypatch, address):
    monkeypatch.setenv("AEGIS_KAFKA_BOOTSTRAP_SERVERS", address)
    with pytest.raises(ValueError):
        brokers()


def test_failed_delivery_preserves_cursor(publisher):
    publisher.producer.flush.return_value = 1
    with pytest.raises(RuntimeError):
        publisher.cycle()
    assert not list(publisher.runtime.glob("*.kafka-offset"))
    publisher.producer.flush.return_value = 0
    assert publisher.cycle() == 1 and publisher.cycle() == 0
    values = [call.kwargs["value"] for call in publisher.producer.produce.call_args_list]
    assert values[0] == values[1]


def test_callback_failure(publisher):
    publisher.producer.produce.side_effect = lambda *a, **kw: kw["on_delivery"](RuntimeError(), None)
    with pytest.raises(RuntimeError):
        publisher.cycle()
    assert publisher.sent == 0


def test_truncation_and_partial_row(publisher):
    path = publisher.runtime / "predictions.jsonl"
    assert publisher.cycle() == 1
    with path.open("a") as stream:
        stream.write('{"time_step":')
    with pytest.raises(ValueError):
        publisher.cycle()
    with path.open("a") as stream:
        stream.write('2}\n')
    assert publisher.cycle() == 1
    path.write_text("")
    with pytest.raises(ValueError, match="truncated"):
        publisher.cycle()


def test_background_outage(publisher):
    publisher.producer.produce.side_effect = BufferError("full")
    result = publisher.start().close()
    assert not result["drained"] and result["failures"] >= 1
    assert publisher.sent == 0


def test_inbox_dedup_and_conflict(tmp_path):
    inbox = Inbox(Database(tmp_path / "inbox.db"))
    event = envelope("1234abcd", "predictions.jsonl", 0, {"time_step": 1})
    args = (TOPICS["telemetry"], b"1234abcd")
    assert inbox.accept(*args, json.dumps(event))
    assert not inbox.accept(*args, json.dumps(event))
    event["data"]["time_step"] = 2
    with pytest.raises(ValueError, match="Conflicting"):
        inbox.accept(*args, json.dumps(event))
    event["automatic_remediation_allowed"] = True
    with pytest.raises(ValueError, match="Invalid"):
        inbox.accept(*args, json.dumps(event))


def test_consumer_never_commits_on_failed_storage():
    consumer = Mock()
    consumer.poll.return_value.error.return_value = None
    inbox = Mock()
    inbox.accept.side_effect = OSError("unavailable")
    with pytest.raises(OSError):
        consume_one(consumer, inbox)
    consumer.commit.assert_not_called()


def test_invalid_row_does_not_starve_other_topics(publisher):
    (publisher.runtime / "predictions.jsonl").write_text('{"time_step":1}\nbad\n')
    (publisher.runtime / "incidents.jsonl").write_text('{"event":"incident_opened"}\n')
    assert publisher.cycle() == 2
    with pytest.raises(ValueError):
        publisher.cycle()
    assert publisher.sent == 2
