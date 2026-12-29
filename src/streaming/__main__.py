"""Explicit topic setup, backlog dispatch and durable consumption."""
import argparse
import json
import re
from pathlib import Path

from confluent_kafka import Consumer, KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

from src.persistence.database import configured_database
from src.streaming.consumer import Inbox, consume_one
from src.streaming.kafka import TOPICS, Publisher, brokers, producer_for


def create_topics(address):
    admin = AdminClient({"bootstrap.servers": address})
    futures = admin.create_topics([NewTopic(t, num_partitions=1, replication_factor=1)
                                   for t in TOPICS.values()], request_timeout=10)
    for future in futures.values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("consume")
    commands.add_parser("publish").add_argument("run_id")
    args = parser.parse_args()
    address = brokers()
    if not address:
        parser.error("Set AEGIS_KAFKA_BOOTSTRAP_SERVERS")
    if args.command == "init":
        create_topics(address)
    elif args.command == "publish":
        root = Path(__file__).resolve().parents[2] / "reports"
        runtime = root / "runtime_v2" / args.run_id
        if not re.fullmatch("[0-9a-f]{8}", args.run_id) or not runtime.is_dir():
            parser.error("Invalid replay")
        publisher = Publisher(runtime, root / "investigations_v2" / args.run_id,
                              producer_for(address))
        while publisher.cycle():
            pass
        print(json.dumps({"published": publisher.sent}))
    else:
        inbox = Inbox(configured_database())
        consumer = Consumer({"bootstrap.servers": address, "group.id": "aegis-inbox-v1",
                             "enable.auto.commit": False, "auto.offset.reset": "earliest",
                             "allow.auto.create.topics": False})
        try:
            consumer.subscribe(list(TOPICS.values()))
            while True:
                consume_one(consumer, inbox)
        except KeyboardInterrupt:
            pass
        finally:
            consumer.close()


if __name__ == "__main__":
    main()
