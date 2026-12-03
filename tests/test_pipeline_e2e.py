"""End-to-end smoke test of the real experiment runner and the serving API on the synthetic dataset.

Runs scripts/run.py's stages (baselines -> sequential -> twotower -> rank -> bandit -> serving) with the paths
redirected to a temp dir, then boots the FastAPI app on the artifacts they wrote. This is what catches wiring
bugs (wrong file names, shapes, missing keys) before a multi-hour run on the real data does.
Content embeddings are synthetic (cluster-structured) so no image download or CLIP weights are needed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import N_CLUSTERS, N_ITEMS, synthetic_meta, synthetic_ratings

import mmrec.config as config
from mmrec.data.bundle import prepare

ROOT = Path(__file__).resolve().parents[1]
DS = "synth"


def _load_runner():
    spec = importlib.util.spec_from_file_location("mmrec_run", ROOT / "scripts" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mmrec_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def _content(bundle_items, n):
    """Cluster-structured stand-ins for MiniLM / CLIP / CNN embeddings, aligned with item ids."""
    rng = np.random.default_rng(1)
    asin_num = bundle_items.asin.str[1:].astype(int).to_numpy()
    cl = asin_num // (N_ITEMS // N_CLUSTERS)

    def emb(d):
        c = rng.normal(size=(N_CLUSTERS, d))
        f = c[cl] + 0.3 * rng.normal(size=(n, d))
        return (f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float32)

    return {"text": emb(384), "clip_img": emb(512), "clip_txt": emb(512), "cnn_img": emb(256),
            "cnn_txt": emb(256), "has_image": np.ones(n, bool)}


@pytest.fixture(scope="module")
def run_env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "PROCESSED", tmp / "processed")
    mp.setattr(config, "ARTIFACTS", tmp / "artifacts")
    run = _load_runner()
    mp.setattr(run, "DS", DS)
    mp.setattr(run, "RESULTS", tmp / "results")
    prepare(DS, synthetic_ratings(), synthetic_meta(), q_val=0.8, q_test=0.9)
    from mmrec.data.bundle import Bundle

    b = Bundle(DS)
    for k, v in _content(b.items, b.n_items).items():
        np.save(config.art_dir(DS, "content") / f"{k}.npy", v)
    args = argparse.Namespace(force=False, workers=4, workers_dl=0, cnn_epochs=1, max_minutes=0.3,
                              rank_val_requests=300, redo=False, fresh=False, bench_queries=200, bench_requests=30,
                              bench_scale=3000, bench_search=False, seeds=[0], replay_points=60, ope_draws=3,
                              replay_batch_days=1, tune_configs=1, tune_folds=2)
    yield run, args, tmp
    mp.undo()


@pytest.fixture(scope="module")
def trained(run_env):
    run, args, tmp = run_env
    for s in ("baselines", "sequential", "twotower", "tune", "rank", "bandit", "serving", "replay"):
        getattr(run, f"stage_{s}")(args)
    return run_env


def test_runner_stages_write_every_result(trained):
    run, args, tmp = trained
    recs = [json.loads(ln) for ln in (tmp / "results" / f"{DS}.jsonl").read_text().splitlines()]
    names = {r["model"] for r in recs}
    for want in ("Popularity (all-time)", "iALS (128 factors)", "Co-visitation (item-to-item)",
                 "SASRec (full softmax CE)", "BERT4Rec",
                 "Two-tower: ID + text + image, hard negatives", "LightGBM re-ranker (all features)",
                 "LightGBM re-ranker (no multimodal features)", "Candidates ordered by SASRec score"):
        assert want in names, want
    for r in recs:
        assert {"all", "warm", "cold_users", "beyond"} <= set(r["results"]), r["model"]
        assert 0 <= r["results"]["all"]["ndcg@10"] <= 1
    best = max(r["results"]["all"]["ndcg@10"] for r in recs)
    pop = next(r for r in recs if r["model"] == "Popularity (all-time)")["results"]["all"]["ndcg@10"]
    assert best > pop, "a learned model should beat popularity on the clustered synthetic data"
    bandit = json.loads((tmp / "results" / f"{DS}_bandit.json").read_text())
    assert {"IPS", "SNIPS", "DM", "DR", "true"} <= set(next(iter(bandit["ope"].values())))
    serving = json.loads((tmp / "results" / f"{DS}_serving.json").read_text())
    assert {"flat", "hnsw", "ivf"} <= set(serving["faiss"])
    assert serving["faiss"]["flat"]["recall@10_vs_flat"] == 1.0
    assert serving["api"]["/recommend/{user}"]["p50_ms"] > 0
    assert len(bandit["ope_vs_logging"]) == 5
    replay = json.loads((tmp / "results" / f"{DS}_replay.json").read_text())
    st, sm = replay["modes"]["static"]["results"], replay["modes"]["streaming"]["results"]
    assert st["Full pipeline"]["all"]["n"] == sm["Full pipeline"]["all"]["n"] > 0
    if st["Full pipeline"]["new launches"]["n"]:
        assert st["Full pipeline"]["new launches"]["hr@10"] == 0.0, "a frozen system cannot show unlaunched items"
    assert (tmp / "results" / "per_request" / "synth" / "bert4rec.npz").exists()


def test_report_renders_tables(trained):
    run, args, tmp = trained
    spec = importlib.util.spec_from_file_location("mmrec_report", ROOT / "scripts" / "report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    m = {"R@1": 0.1, "R@5": 0.3, "R@10": 0.4, "MRR": 0.2, "median_rank": 17.0}
    study = {"split": {"train": 800, "val": 50, "test": 100}}
    for k in ("clip_zeroshot", "clip_frozen", "resnet_frozen", "resnet_finetune"):
        study[k] = {"text_to_image": m, "image_to_text": m, "gallery": 100}
    (tmp / "results" / f"{DS}_search.json").write_text(json.dumps(study))
    md = rep.render(tmp / "results", DS)
    for heading in ("Model progression", "Result groups", "Coverage and diversity", "hard vs random negatives",
                    "Re-ranker on vs off", "CNN vs ViT", "Exploration", "Off-policy evaluation", "Serving"):
        assert heading in md, heading
    assert "BERT4Rec" in md and "LinUCB" in md and "ResNet-50 layer4 fine-tuned" in md
    out = rep.write_report(tmp / "results", DS)
    assert out.read_text(encoding="utf-8").startswith("# Results")


def test_api_end_to_end(trained, monkeypatch):
    from fastapi.testclient import TestClient

    from mmrec.serving import app as app_mod

    monkeypatch.setenv("MMREC_DATASET", DS)
    monkeypatch.setattr(app_mod, "STATE", {})
    with TestClient(app_mod.app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["bandit"] is True
        assert "<form" in c.get("/").text
        r = c.get("/recommend/3", params={"k": 5}).json()
        assert len(r["items"]) == 5 and {"retrieval_ms", "rerank_ms"} <= set(r["timings_ms"])
        user_hist = [i for i, _ in app_mod.STATE["rec"].hist[3]]
        assert not set(x["item"] for x in r["items"]) & set(user_hist), "never recommend already-seen items"
        assert "bandit_ms" in c.get("/recommend/3", params={"k": 5, "explore": True}).json()["timings_ms"]
        assert len(c.get("/similar/7", params={"k": 4}).json()["similar"]) == 4
        assert c.get("/similar/999999").status_code == 404
        # stream: an event must reach the user's history through the bus consumer thread. With KAFKA_BOOTSTRAP
        # set this goes API -> Kafka broker -> consumer group -> Recommender.on_event (real broker round trip)
        before = app_mod.STATE["rec"].events_applied
        assert c.post("/events", json={"user": 3, "item": 11}).json()["queued"]
        deadline = time.time() + (60 if os.environ.get("KAFKA_BOOTSTRAP") else 5)
        while app_mod.STATE["rec"].events_applied <= before and time.time() < deadline:
            time.sleep(0.05)
        assert app_mod.STATE["rec"].events_applied == before + 1
        assert 11 in {i for i, _ in app_mod.STATE["rec"].hist[3]}
        r2 = c.get("/recommend/3", params={"k": 10}).json()
        assert 11 not in {x["item"] for x in r2["items"]}
        bad = {"file": ("x.txt", b"not an image", "text/plain")}
        assert c.post("/search/image", files=bad).status_code in (400, 404)
        st = c.get("/stats").json()
        assert st["events_applied"] >= 1 and "/recommend/{user}" in st["latency"]
