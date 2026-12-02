"""Simulated event stream: replay the post-cutoff interaction log, in timestamp order, into the serving system.

The serving process starts with its clock at the test cutoff, so these are events it has never seen.

    # with Kafka (docker compose up): the API consumes topic `interactions`
    python scripts/replay.py --kafka localhost:9092 --limit 5000 --speedup 86400

    # without Kafka: POST each event to a running API, which puts it on its in-process bus
    python scripts/replay.py --api http://localhost:8000 --limit 2000

--speedup 86400 plays one day of event time per second; 0 sends as fast as possible.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmrec.data.bundle import Bundle  # noqa: E402
from mmrec.stream.bus import TOPIC, KafkaBus, replay  # noqa: E402


def events(dataset: str, limit: int):
    b = Bundle(dataset)
    i = b.inter[b.inter.ts >= b.t_test].sort_values("ts", kind="stable").head(limit)
    for u, it, ts, r in zip(i.user.to_numpy(), i.item.to_numpy(), i.ts.to_numpy(), i.rating.to_numpy()):
        yield {"user": int(u), "item": int(it), "ts": int(ts), "rating": float(r)}


class HttpBus:
    """Same publish/flush interface as the buses, but posts to the API's /events endpoint."""

    def __init__(self, api: str):
        import requests

        self.s, self.url = requests.Session(), api.rstrip("/") + "/events"

    def publish(self, topic: str, msg: dict) -> None:
        self.s.post(self.url, json=msg, timeout=10).raise_for_status()

    def flush(self):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="amazon_video_games")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--kafka", help="bootstrap servers, e.g. localhost:9092")
    g.add_argument("--api", help="base URL of a running API, e.g. http://localhost:8000")
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--speedup", type=float, default=0.0)
    a = p.parse_args()
    bus = KafkaBus(a.kafka) if a.kafka else HttpBus(a.api)
    t = time.time()
    n = replay(events(a.dataset, a.limit), bus=bus, speedup=a.speedup, topic=TOPIC)
    print(f"replayed {n:,} events to {'kafka ' + a.kafka if a.kafka else a.api} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
