"""Manual offset commits after durable, deduplicated receipt."""
import json
import re

from src.persistence.investigation_store import SAFETY
from src.streaming.kafka import TOPICS, envelope


class Inbox:
    def __init__(self, database):
        self.database = database
        with database.connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS kafka_inbox (
                    event_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
                    kind TEXT NOT NULL, payload_json TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_kafka_run ON kafka_inbox(run_id, kind)")

    def accept(self, topic, key, value):
        event = json.loads(value)
        run, name, offset = event["event_id"].split("/")
        if (not re.fullmatch("[0-9a-f]{8}", run) or key != run.encode()
                or not offset.isdigit() or event != envelope(run, name, int(offset), event["data"])
                or TOPICS[event["kind"]] != topic
                or any(event[k] is not v for k, v in SAFETY.items())):
            raise ValueError("Invalid V1 event")
        payload = json.dumps(event, sort_keys=True, allow_nan=False)
        with self.database.connection() as db:
            inserted = db.execute("""
                INSERT INTO kafka_inbox(event_id, run_id, kind, payload_json)
                VALUES (?, ?, ?, ?) ON CONFLICT(event_id) DO NOTHING
            """, (event["event_id"], run, event["kind"], payload)).rowcount
            if not inserted:
                row = db.execute("SELECT payload_json FROM kafka_inbox WHERE event_id = ?",
                                 (event["event_id"],)).fetchone()
                if row["payload_json"] != payload:
                    raise ValueError("Conflicting event ID")
            return bool(inserted)


def consume_one(consumer, inbox, timeout=1):
    message = consumer.poll(timeout)
    if message is None:
        return None
    if message.error():
        raise RuntimeError("Kafka consumer error")
    inserted = inbox.accept(message.topic(), message.key(), message.value())
    consumer.commit(message=message, asynchronous=False)
    return inserted
