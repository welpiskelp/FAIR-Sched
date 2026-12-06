"""Read-only live view of the Kafka broker for the results UI (P7).

Only reads: whether the broker answers, the end offsets of the two pipeline
topics, and the newest record on the line topic. It never produces a record,
joins a consumer group that commits, or starts anything. Simulation, synthetic.
"""

from __future__ import annotations

import socket
import time
import uuid

from src.streaming.schema import BOOTSTRAP, CLIENT, LINE_TOPIC, OBSERVED_TOPIC, decode, unpack


def broker_up(bootstrap: str = BOOTSTRAP, timeout_s: float = 0.4) -> bool:
    host, _, port = bootstrap.partition(":")
    try:
        with socket.create_connection((host, int(port or 9092)), timeout=timeout_s):
            return True
    except OSError:
        return False


def snapshot(bootstrap: str = BOOTSTRAP) -> dict:
    """{'t': wall time, 'offsets': {topic: end offset}, 'latest': newest line record or None}."""
    from confluent_kafka import Consumer, KafkaException, TopicPartition
    c = Consumer({"bootstrap.servers": bootstrap, **CLIENT, "group.id": f"fairrail-ui-{uuid.uuid4().hex}",
                  "enable.auto.commit": False})
    out = {"t": time.time(), "offsets": {}, "latest": None}
    try:
        for topic in (LINE_TOPIC, OBSERVED_TOPIC):
            try:
                out["offsets"][topic] = c.get_watermark_offsets(TopicPartition(topic, 0), timeout=2)[1]
            except KafkaException:
                out["offsets"][topic] = None
        hi = out["offsets"].get(LINE_TOPIC)
        if hi:
            c.assign([TopicPartition(LINE_TOPIC, 0, hi - 1)])
            m = c.poll(1.5)
            if m is not None and not m.error():
                recs = unpack(decode(m.value()))
                out["latest"] = recs[-1] if recs else None
    finally:
        c.close()
    return out
