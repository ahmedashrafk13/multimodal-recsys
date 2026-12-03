"""Integration test against a real Kafka broker. Skipped unless KAFKA_BOOTSTRAP is set, e.g.

    KAFKA_BOOTSTRAP=localhost:9092 pytest tests/test_kafka.py tests/test_pipeline_e2e.py -k kafka
"""
from __future__ import annotations

import os
import threading
import time
import uuid

import pytest

from mmrec.stream.bus import KafkaBus, replay

BOOT = os.environ.get("KAFKA_BOOTSTRAP")
pytestmark = pytest.mark.skipif(not BOOT, reason="set KAFKA_BOOTSTRAP to run against a real broker")


def test_kafka_bus_round_trip_preserves_order():
    topic = f"mmrec-test-{uuid.uuid4().hex[:8]}"
    bus = KafkaBus(BOOT)
    n = replay(({"user": 1, "item": i, "ts": 1_000 + i, "rating": 5.0} for i in range(200)), bus=bus, topic=topic)
    got, stop = [], threading.Event()
    th = threading.Thread(target=bus.consume, args=(topic, got.append, stop, f"g-{topic}"), daemon=True)
    th.start()
    deadline = time.time() + 60
    while len(got) < n and time.time() < deadline:
        time.sleep(0.2)
    stop.set()
    th.join(timeout=10)
    assert [e["item"] for e in got] == list(range(200)), "single-partition topic must deliver in order"
