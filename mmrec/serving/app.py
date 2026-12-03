"""FastAPI service: ranked recommendations, product image search, event ingestion.

  GET  /                                      demo page (photo upload, text search, recommendations)
  GET  /recommend/{user}?k=10&explore=false   four-stage pipeline, per-stage timings in the response
  GET  /similar/{item}?k=10                   item-to-item via the two-tower FAISS index
  GET  /search/text?q=...&encoder=clip|cnn    text -> product image search
  POST /search/image?encoder=clip|cnn         image upload -> visually similar products
  POST /events                                publish an interaction to the stream (Kafka or in-memory)
  GET  /stats                                 latency percentiles per endpoint, stream counters
Env: MMREC_DATASET (default amazon_video_games), MMREC_DEVICE (cpu), KAFKA_BOOTSTRAP (optional).
"""
from __future__ import annotations

import io
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

from ..stream.bus import TOPIC, get_bus
from .pipeline import Recommender

STATE: dict = {}
LAT: dict[str, deque] = defaultdict(lambda: deque(maxlen=5000))


@asynccontextmanager
async def lifespan(app: FastAPI):
    rec = Recommender(os.environ.get("MMREC_DATASET", "amazon_video_games"),
                      device=os.environ.get("MMREC_DEVICE", "cpu"))
    stop = threading.Event()
    bus = get_bus()
    th = threading.Thread(target=bus.consume, args=(TOPIC, rec.on_event, stop), daemon=True)
    th.start()
    STATE.update(rec=rec, bus=bus, stop=stop)
    yield
    stop.set()


app = FastAPI(title="Multimodal recommender", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    route = request.scope.get("route")
    LAT[route.path if route else request.url.path].append((time.perf_counter() - t) * 1e3)
    return resp


def rec() -> Recommender:
    return STATE["rec"]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo():
    """Demo page: photo upload -> CLIP vs CNN results side by side, text search, per-user recommendations."""
    return HTMLResponse((Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
def health():
    r = rec()
    return {"status": "ok", "dataset": r.dataset, "n_items": r.b.n_items, "now": r.now,
            "load_seconds": round(r.load_seconds, 1), "bandit": r.bandit is not None}


@app.get("/recommend/{user}")
def recommend(user: int, k: int = Query(10, ge=1, le=100), explore: bool = False):
    return rec().recommend(user, k, explore)


@app.get("/similar/{item}")
def similar(item: int, k: int = Query(10, ge=1, le=100)):
    if not 0 <= item < rec().b.n_items:
        raise HTTPException(404, "unknown item")
    return {"item": rec().item_card(item), "similar": rec().similar(item, k)}


def _search_or_404(encoder: str):
    s = rec().search
    if s is None or encoder not in s.idx:
        raise HTTPException(404, f"no {encoder} image index")
    return s


@app.get("/search/text")
def search_text(q: str, k: int = Query(10, ge=1, le=100), encoder: str = "clip"):
    s = _search_or_404(encoder)
    hits = s.search(s.text_query(q, encoder), k, encoder)
    return {"query": q, "encoder": encoder, "results": [rec().item_card(i, sc) for i, sc in hits]}


@app.post("/search/image")
async def search_image(file: UploadFile = File(...), k: int = Query(10, ge=1, le=100), encoder: str = "clip"):
    s = _search_or_404(encoder)
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception as err:
        raise HTTPException(400, "not an image") from err
    hits = s.search(s.image_query(img, encoder), k, encoder)
    return {"encoder": encoder, "results": [rec().item_card(i, sc) for i, sc in hits]}


class Event(BaseModel):
    user: int
    item: int
    ts: int | None = None
    rating: float = 0.0


@app.post("/events")
def events(e: Event):
    msg = e.model_dump()
    msg["ts"] = msg["ts"] or rec().now
    STATE["bus"].publish(TOPIC, msg)
    return {"queued": True}


@app.get("/stats")
def stats():
    out = {}
    for path, v in LAT.items():
        a = np.array(v)
        out[path] = {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                     "p99_ms": float(np.percentile(a, 99))}
    return {"latency": out, "events_applied": rec().events_applied, "now": rec().now}
