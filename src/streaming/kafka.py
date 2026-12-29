"""Bounded Kafka publishing from durable V2 JSONL files with restart cursors."""
import fcntl
import json
import os
import re
import threading
from pathlib import Path
from uuid import uuid4

from src.persistence.investigation_store import SAFETY

TOPICS = {kind: f"aegis.{kind}.v1" for kind in ("telemetry", "incidents", "investigations", "runtime")}
SOURCES = {"predictions.jsonl": "telemetry", "incidents.jsonl": "incidents",
           "lifecycle.jsonl": "runtime"}


def brokers():
    value = os.getenv("AEGIS_KAFKA_BOOTSTRAP_SERVERS", "")
    if value == "kafka:9092" and os.getenv("AEGIS_COMPOSE_NETWORK") == "1":
        return value
    if value:
        for address in value.split(","):
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost):[0-9]{1,5}", address) or not (
                1 <= int(address.split(":")[-1]) <= 65535
            ):
                raise ValueError("Kafka requires local host:port entries")
    return value


def producer_for(address):
    from confluent_kafka import Producer
    return Producer({"bootstrap.servers": address, "enable.idempotence": True,
                     "acks": "all", "linger.ms": 10, "message.timeout.ms": 4000,
                     "queue.buffering.max.kbytes": 8192, "allow.auto.create.topics": False})


def envelope(run_id, filename, offset, data):
    kind = SOURCES.get(filename, "investigations")
    if kind == "investigations" and not re.fullmatch(r"worker-[0-9a-f]{32}\.jsonl", filename):
        raise ValueError("Unknown stream file")
    if not isinstance(data, dict):
        raise ValueError("Expected an event object")
    return {"version": 1, "event_id": f"{run_id}/{filename}/{offset}", "run_id": run_id,
            "kind": kind, "data": data, "operating_mode": "experimental", **SAFETY}


class Publisher:
    def __init__(self, runtime, investigations, producer):
        self.runtime = Path(runtime)
        self.investigations = Path(investigations)
        self.producer = producer
        self.run_id = self.runtime.name
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="aegis-kafka")
        self.sent = 0
        self.failures = 0
        self.last_error = None
        self.drained = False

    def sources(self):
        for name in SOURCES:
            yield self.runtime / name
        yield from sorted(self.investigations.glob("worker-*.jsonl"))

    def send_batch(self, path, size=128):
        """Advance only after every delivery callback confirms the batch."""
        cursor = self.runtime / (path.name + ".kafka-offset")
        start = int(cursor.read_text()) if cursor.exists() else 0
        if start < 0 or start > path.stat().st_size:
            raise ValueError("Stream truncated or cursor invalid")
        confirmed = []
        messages = []

        def delivered(error, message):
            confirmed.append(error is None)

        with path.open("rb") as stream:
            stream.seek(start)
            while len(messages) < size:
                position = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    if not messages:
                        raise ValueError("Incomplete event")
                    break
                try:
                    event = envelope(self.run_id, path.name, position, json.loads(raw))
                    value = json.dumps(event, allow_nan=False).encode()
                except ValueError:
                    if messages:
                        break  # acknowledge the valid prefix before reporting the bad row
                    raise
                messages.append((TOPICS[event["kind"]], value))
                end = stream.tell()
        count = len(messages)
        if not count:
            return 0
        for topic, value in messages:
            self.producer.produce(topic, key=self.run_id, value=value, on_delivery=delivered)
        if self.producer.flush(5) or len(confirmed) != count or not all(confirmed):
            raise RuntimeError("Broker delivery incomplete")
        temp = cursor.with_suffix(f".{uuid4().hex}.tmp")
        temp.write_text(str(end))
        temp.replace(cursor)
        self.sent += count
        return count

    def cycle(self):
        # OS releases this lock on process exit, including forced termination.
        with (self.runtime / ".kafka.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sent = 0
            invalid = None
            for path in self.sources():
                if path.is_file():
                    try:
                        sent += self.send_batch(path)
                    except ValueError as error:
                        invalid = error
            if invalid:
                raise invalid
            return sent

    def _run(self):
        while True:
            stopping = self.stop.is_set()
            try:
                sent = self.cycle()
                self.last_error = None
            except Exception as error:
                self.last_error = type(error).__name__
                self.failures += 1
                if self.stop.wait(2):
                    return
                continue
            if not sent:
                if stopping:
                    self.drained = True
                    return
                self.stop.wait(0.25)

    def start(self):
        self.thread.start()
        return self

    def close(self, timeout=8):
        self.stop.set()
        self.thread.join(timeout)
        return {"enabled": True, "drained": self.drained, "published": self.sent,
                "failures": self.failures, "last_error": self.last_error}
