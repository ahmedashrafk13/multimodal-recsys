"""Event stream: Kafka when KAFKA_BOOTSTRAP is set, otherwise an in-process bus with the same interface.

Topic `interactions` carries JSON events {"user", "item", "ts", "rating"}. The replay producer feeds it from
the held-back part of the log in timestamp order; the serving process consumes it and updates the online
feature store (user histories, item counters) so recommendations react to new events.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable

TOPIC = "interactions"


class InMemoryBus:
    def __init__(self):
        self._q: dict[str, queue.Queue] = {}

    def _topic(self, t):
        return self._q.setdefault(t, queue.Queue())

    def publish(self, topic: str, msg: dict) -> None:
        self._topic(topic).put(msg)

    def flush(self):
        pass

    def consume(self, topic: str, handler: Callable[[dict], None], stop: threading.Event, group: str = "serving"):
        q = self._topic(topic)
        while not stop.is_set():
            try:
                handler(q.get(timeout=0.2))
            except queue.Empty:
                continue


class KafkaBus:
    def __init__(self, bootstrap: str):
        from kafka import KafkaProducer

        self.bootstrap = bootstrap
        self.producer = KafkaProducer(bootstrap_servers=bootstrap, value_serializer=lambda m: json.dumps(m).encode(),
                                      linger_ms=5)

    def publish(self, topic: str, msg: dict) -> None:
        self.producer.send(topic, msg)

    def flush(self):
        self.producer.flush()

    def consume(self, topic: str, handler: Callable[[dict], None], stop: threading.Event, group: str = "serving"):
        from kafka import KafkaConsumer

        c = KafkaConsumer(topic, bootstrap_servers=self.bootstrap, group_id=group, auto_offset_reset="earliest",
                          value_deserializer=lambda b: json.loads(b.decode()), consumer_timeout_ms=500)
        while not stop.is_set():
            for rec in c:
                handler(rec.value)
                if stop.is_set():
                    break
        c.close()


_BUS = None


def get_bus():
    global _BUS
    if _BUS is None:
        b = os.environ.get("KAFKA_BOOTSTRAP")
        _BUS = KafkaBus(b) if b else InMemoryBus()
    return _BUS


def replay(events: Iterable[dict], bus=None, speedup: float = 0.0, topic: str = TOPIC) -> int:
    """Publish events in timestamp order. speedup=0 sends as fast as possible; otherwise event-time gaps are
    divided by `speedup` (e.g. 86400 = one day of traffic per second)."""
    bus = bus or get_bus()
    n, prev = 0, None
    for e in events:
        if speedup and prev is not None:
            time.sleep(max(0.0, (e["ts"] - prev) / speedup))
        prev = e["ts"]
        bus.publish(topic, e)
        n += 1
    bus.flush()
    return n
