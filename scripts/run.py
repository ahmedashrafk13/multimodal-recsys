"""End-to-end experiment runner. Each stage reads the previous stage's artifacts, so stages can be re-run alone.

    python scripts/run.py prepare      # raw files -> data/processed/<ds>/ (time split, held-out users)
    python scripts/run.py images       # product images -> data/images/<ds>/ (256px JPEG, resumable)
    python scripts/run.py content      # MiniLM text, CLIP image/text embeddings + CNN-vs-ViT contrastive study
    python scripts/run.py baselines    # popularity, recent popularity, iALS
    python scripts/run.py sequential   # SASRec, BERT4Rec
    python scripts/run.py twotower     # two-tower ablation (ID / text / image, random vs hard negatives)
    python scripts/run.py rank         # multi-source candidates + LightGBM LambdaMART re-ranker
    python scripts/run.py bandit       # simulated A/B test of exploration policies + off-policy evaluation
    python scripts/run.py serving      # FAISS flat/HNSW/IVF benchmark + end-to-end API latency
    python scripts/run.py all          # everything above, in order, then writes results/RESULTS.md

Checkpointing: safe to Ctrl+C or shut down at any point and re-run the same command.
  * stages     - a finished stage writes artifacts/<ds>/done/<stage>.json; `all` skips it (--redo to force)
  * models     - every neural model saves its state each epoch to artifacts/<ds>/ckpt/ and resumes from it
                 (a model that already finished is reloaded, not retrained; --fresh discards these)
  * content    - each embedding file and the fine-tuned ResNet are cached; images download resumably

Results are appended to results/<ds>.jsonl (one JSON record per model) and summarised by scripts/report.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from mmrec.config import DATA, RESULTS, art_dir, device, seed_everything  # noqa: E402

DS = "amazon_video_games"
IMG_DIR = DATA / "images" / DS


def ckpt_path(tag: str) -> Path:
    """Per-epoch training state; deleted with --fresh, otherwise resumed automatically."""
    return art_dir(DS, "ckpt") / f"{tag}.ckpt"


def stage_marker(stage: str) -> Path:
    return art_dir(DS, "done") / f"{stage}.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def results_path() -> Path:
    RESULTS.mkdir(exist_ok=True)
    return RESULTS / f"{DS}.jsonl"


def drop_results(names: list[str]) -> None:
    """Remove earlier records for these models so a re-run replaces rather than duplicates them."""
    p = results_path()
    if not p.exists():
        return
    keep = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["model"] not in names]
    p.write_text("".join(l + "\n" for l in keep), encoding="utf-8")


def record(name: str, stage: str, res: dict, extra: dict | None = None) -> None:
    from mmrec.eval.evaluate import fmt_row, save_result

    drop_results([name])
    save_result(results_path(), name, stage, res, extra)
    if "all" in res:
        log(fmt_row(name, res))


def evaluate_scorer(name: str, scorer, bundle, item_emb=None, extra=None) -> dict:
    from mmrec.eval.evaluate import evaluate_topk, topk_from_scorer

    es = bundle.eval_set("test")
    top = topk_from_scorer(scorer, es, bundle.n_items, K=100)
    res = evaluate_topk(top, es, bundle, item_emb=item_emb)
    record(name, "test", res, extra)
    return res


# ---------------------------------------------------------------------------------------------- stages
def stage_prepare(a):
    from mmrec.data import amazon
    from mmrec.data.bundle import prepare

    log("loading ratings")
    r = amazon.load_ratings("Video_Games")
    log(f"  {len(r):,} ratings, {r.uid.nunique():,} users, {r.asin.nunique():,} items")
    meta = amazon.load_meta("Video_Games", set(r.asin.unique()))
    log(f"  metadata for {len(meta):,} items, {meta.image_url.notna().sum():,} with an image url")
    info = prepare(DS, r, meta, q_val=0.90, q_test=0.95)
    log(json.dumps(info, indent=2))


def stage_images(a):
    from mmrec.data.bundle import Bundle
    from mmrec.data.images import download_images

    b = Bundle(DS)
    items = [(int(i), u) for i, u in zip(b.items.item, b.items.image_url) if isinstance(u, str)]
    log(f"downloading {len(items):,} images")
    log(download_images(items, IMG_DIR, workers=a.workers))


def stage_content(a):
    from mmrec.content import contrastive as C
    from mmrec.content import encoders as E
    from mmrec.data.bundle import Bundle

    b, dev = Bundle(DS), device()
    out = art_dir(DS, "content")
    n = b.n_items

    def cached(name, fn):
        p = out / f"{name}.npy"
        if p.exists() and not a.force:
            return np.load(p)
        v = fn()
        np.save(p, v)
        return v

    log("MiniLM text embeddings")
    text = cached("text", lambda: E.encode_text_minilm(b.items.text.tolist(), dev))
    log("CLIP image embeddings")
    if not (out / "clip_img.npy").exists() or a.force:
        ci, has = E.encode_clip_images(n, IMG_DIR, dev, workers=a.workers_dl)
        np.save(out / "clip_img.npy", ci)
        np.save(out / "has_image.npy", has)
    clip_img, has = np.load(out / "clip_img.npy"), np.load(out / "has_image.npy")
    log(f"  {has.sum():,}/{n:,} items have an image")
    log("CLIP text embeddings (titles)")
    clip_txt = cached("clip_txt", lambda: E.encode_clip_text(b.items.title.fillna("").str[:200].tolist(), dev))
    log("ResNet-50 (ImageNet) pooled features")
    if not (out / "resnet_img.npy").exists() or a.force:
        rf, _ = E.encode_resnet(n, IMG_DIR, dev, workers=a.workers_dl)
        np.save(out / "resnet_img.npy", rf)
    resnet = np.load(out / "resnet_img.npy")

    # ---- image <-> text product search study: same text side, same loss, same item split; image side varies
    rng = np.random.default_rng(0)
    img_items = rng.permutation(np.flatnonzero(has))
    n_te = int(0.1 * len(img_items))
    te, rest = np.sort(img_items[:n_te]), img_items[n_te:]
    va, tr = np.sort(rest[: n_te // 2]), np.sort(rest[n_te // 2 :])
    study = {"split": {"train": len(tr), "val": len(va), "test": len(te)}}
    log(f"contrastive study: train {len(tr)} / val {len(va)} / test {len(te)} items")
    study["clip_zeroshot"] = C.search_eval(clip_img, clip_txt, te)
    for name, feat in (("resnet_frozen", resnet), ("clip_frozen", clip_img)):
        m, info = C.train_heads(feat, text, tr, va, device=dev, log=log)
        zi, zt = C.embed_heads(m, feat, text, dev)
        study[name] = {**C.search_eval(zi, zt, te), **info}
    done_cnn = out / "resnet_contrastive.pt"
    if done_cnn.exists() and not a.force:
        log("ResNet-50 contrastive model already trained -> reusing checkpoint")
        m = C.ResNetContrastive(text.shape[1], device=dev).to(dev)
        m.load_state_dict(torch.load(done_cnn, map_location=dev))
        m.eval()
        info = json.loads((out / "resnet_contrastive.json").read_text())
    else:
        log("fine-tuning ResNet-50 layer4 contrastively")
        m, info = C.train_resnet_contrastive(IMG_DIR, text, tr, va, epochs=a.cnn_epochs, device=dev,
                                             workers=a.workers_dl, log=log)
        torch.save(m.state_dict(), done_cnn)
        (out / "resnet_contrastive.json").write_text(json.dumps(info))
    allimg = np.flatnonzero(has)
    cnn_img = np.zeros((n, 256), np.float32)
    cnn_img[allimg] = C.encode_items_resnet(m, IMG_DIR, allimg, dev, workers=a.workers_dl)
    with torch.no_grad():
        cnn_txt = m.text(torch.as_tensor(text, device=dev)).float().cpu().numpy()
    np.save(out / "cnn_img.npy", cnn_img)
    np.save(out / "cnn_txt.npy", cnn_txt)
    study["resnet_finetune"] = {**C.search_eval(cnn_img, cnn_txt, te), **{k: v for k, v in info.items() if k != "history"},
                                "history": info["history"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{DS}_search.json").write_text(json.dumps(study, indent=2))
    for k, v in study.items():
        if k != "split":
            t = v["text_to_image"]
            log(f"  {k:<16} text->image R@1 {t['R@1']:.3f}  R@10 {t['R@10']:.3f}  MRR {t['MRR']:.3f}")


def stage_baselines(a):
    from mmrec.data.bundle import Bundle
    from mmrec.models.baselines import ALS, Popularity

    b = Bundle(DS)
    text = np.load(art_dir(DS, "content") / "text.npy")
    evaluate_scorer("Popularity (all-time)", Popularity(b).scorer, b, text)
    evaluate_scorer("Popularity (last 30 days)", Popularity(b, 30).scorer, b, text)
    tr = b.train
    t0 = time.time()
    als = ALS(b.n_items, factors=128, reg=0.1, alpha=20, iters=15, device=device()).fit(
        tr.user.to_numpy(), tr.item.to_numpy(), b.n_users)
    evaluate_scorer("iALS (128 factors)", als.scorer, b, text, {"train_seconds": time.time() - t0})


def _save_seq(m, tag, kwargs, info):
    d = art_dir(DS, "models")
    torch.save(m.state_dict(), d / f"{tag}.pt")
    (d / f"{tag}.json").write_text(json.dumps({"kwargs": kwargs, "info": {k: v for k, v in info.items()}}, indent=2))


def stage_sequential(a):
    from mmrec.data.bundle import Bundle
    from mmrec.models.sequential import SeqRec
    from mmrec.train import train_sequential, val_subset

    b, dev = Bundle(DS), device()
    text = np.load(art_dir(DS, "content") / "text.npy")
    seqs, val = b.train_sequences(), val_subset(b)
    log(f"{len(seqs):,} training sequences, median length {int(np.median([len(s) for s in seqs]))}")
    runs = [
        ("SASRec (full softmax CE)", "sasrec", dict(causal=True), "ce"),
        ("SASRec (BCE, original paper)", "sasrec_bce", dict(causal=True), "bce"),
        ("BERT4Rec", "bert4rec", dict(causal=False), "ce"),
    ]
    for name, tag, kw, loss in runs:
        seed_everything(0)
        kwargs = dict(max_len=50, d=64, layers=2, heads=2, dropout=0.3, **kw)
        m = SeqRec(b.n_items, **kwargs).to(dev)
        log(f"training {name}")
        info = train_sequential(m, seqs, val, loss=loss, epochs=200, batch=256, lr=1e-3, patience=5, eval_every=2,
                                max_minutes=a.max_minutes, ckpt=ckpt_path(tag), log=log)
        _save_seq(m, tag, kwargs, info)
        evaluate_scorer(name, m.scorer, b, text, {"train_seconds": info["train_seconds"],
                                                  "best_val_ndcg@10": info["best_val_ndcg@10"]})


TT_VARIANTS = [
    # tag, display name, content features, use_id, negatives
    ("id", "Two-tower: ID only", [], True, "random"),
    ("text", "Two-tower: text only (no ID)", ["text"], False, "random"),
    ("id_text", "Two-tower: ID + text", ["text"], True, "random"),
    ("id_text_img", "Two-tower: ID + text + image", ["text", "clip_img"], True, "random"),
    ("id_text_img_hard", "Two-tower: ID + text + image, hard negatives", ["text", "clip_img"], True, "hard"),
]


def stage_twotower(a):
    from mmrec.data.bundle import Bundle
    from mmrec.models.two_tower import TwoTower, train_two_tower
    from mmrec.serving.pipeline import load_content
    from mmrec.train import quick_metric, val_subset

    b, dev = Bundle(DS), device()
    content = load_content(DS)
    seqs, val = b.train_sequences(), val_subset(b)
    freq = np.bincount(b.train.item, minlength=b.n_items)
    d = art_dir(DS, "models")
    best = (-1.0, None)
    for tag, name, feats, use_id, neg in TT_VARIANTS:
        seed_everything(0)
        kwargs = dict(d=64, d_id=64, max_len=50, use_id=use_id, id_dropout=0.1, dropout=0.1, tau=0.05)
        m = TwoTower(b.n_items, {k: content[k] for k in feats}, b.train_item_mask, **kwargs).to(dev)
        log(f"training {name}")
        info = train_two_tower(m, seqs, freq, val, quick_metric, negatives=neg, epochs=30, batch=1024, patience=3,
                               max_minutes=a.max_minutes, ckpt=ckpt_path(f"two_tower_{tag}"), log=log)
        torch.save(m.state_dict(), d / f"two_tower_{tag}.pt")
        cfg = {"content": feats, "kwargs": kwargs, "negatives": neg,
               "info": info}
        (d / f"two_tower_{tag}.json").write_text(json.dumps(cfg, indent=2))
        evaluate_scorer(name, m.scorer, b, content["text"], {"train_seconds": info["train_seconds"],
                                                              "best_val_ndcg@10": info["best_val_ndcg@10"]})
        if info["best_val_ndcg@10"] > best[0] and feats:
            best = (info["best_val_ndcg@10"], tag)
    log(f"best two-tower on validation: {best[1]} ({best[0]:.4f}) -> two_tower_best")
    for ext in ("pt", "json"):
        (d / f"two_tower_best.{ext}").write_bytes((d / f"two_tower_{best[1]}.{ext}").read_bytes())


def _ranker_inputs():
    from mmrec.data.bundle import Bundle
    from mmrec.features.definitions import build_store, item_features_asof
    from mmrec.models.baselines import Popularity
    from mmrec.rank.reranker import ItemSide
    from mmrec.serving.pipeline import load_content, load_seq, load_two_tower

    b, dev = Bundle(DS), device()
    content = load_content(DS)
    tt = load_two_tower(DS, "best", b, content, dev)
    sas = load_seq(DS, "sasrec", b.n_items, dev)
    side = ItemSide.from_items(b.items, content["clip_img"], content["clip_txt"], content["text"], content["has_image"])
    store = build_store(b.inter)
    return b, content, tt, sas, side, store, Popularity(b, 30), item_features_asof


def stage_rank(a):
    from mmrec.eval.evaluate import evaluate_topk
    from mmrec.rank.reranker import FEATURES, build_candidates, candidate_recall, rank_topk, to_matrix, train_ranker
    from mmrec.train import val_subset

    b, content, tt, sas, side, store, pop, asof = _ranker_inputs()
    kw = dict(k_tt=150, k_sas=100, k_pop=50)
    es_v = val_subset(b, a.rank_val_requests)
    es_t = b.eval_set("test")
    log(f"candidates: val {len(es_v):,} requests, test {len(es_t):,} requests")
    cv = build_candidates(es_v, tt.scorer, sas.scorer, pop.scores(es_v.cutoff).numpy(),
                          asof(store, b.n_items, es_v.cutoff), side, **kw)
    ct = build_candidates(es_t, tt.scorer, sas.scorer, pop.scores(es_t.cutoff).numpy(),
                          asof(store, b.n_items, es_t.cutoff), side, **kw)
    rec_v, rec_t = candidate_recall(cv, es_v), candidate_recall(ct, es_t)
    log(f"candidate recall (ceiling for any re-ranker): val {rec_v:.4f} test {rec_t:.4f}, "
        f"{len(ct['item']) / len(es_t):.0f} candidates per request")
    d = art_dir(DS, "models")
    ablations = {
        "LightGBM re-ranker (all features)": FEATURES,
        "LightGBM re-ranker (no multimodal features)": [f for f in FEATURES if f not in ("img_sim", "img_txt_sim",
                                                                                         "txt_sim", "has_image")],
    }
    for name, feats in ablations.items():
        ranker = train_ranker(_mask_features(cv, feats), log=log)
        scores = ranker.predict(to_matrix(_mask_features(ct, feats)))
        top = rank_topk(ct, scores, len(es_t), K=100)
        res = evaluate_topk(top, es_t, b, item_emb=content["text"])
        imp = dict(zip(FEATURES, ranker.feature_importance("gain").tolist()))
        record(name, "test", res, {"candidate_recall": rec_t, "n_features": len(feats),
                                    "feature_gain": {k: v for k, v in imp.items() if k in feats}})
        if feats is FEATURES:
            ranker.save_model(str(d / "ranker.txt"))
            np.savez_compressed(d / "test_candidates.npz", **ct, scores=scores)
    # SASRec ordering of the same candidate pool: isolates what the re-ranker adds over its best input
    top = rank_topk(ct, ct["sas_score"], len(es_t), K=100)
    record("Candidates ordered by SASRec score", "test", evaluate_topk(top, es_t, b, item_emb=content["text"]))


def _mask_features(c: dict, keep: list[str]) -> dict:
    """Ablation by neutralising dropped features (constant column) so the matrix layout stays fixed."""
    from mmrec.rank.reranker import FEATURES

    out = dict(c)
    for f in FEATURES:
        if f not in keep:
            out[f] = np.zeros_like(c[f])
    return out


def stage_bandit(a):
    from mmrec.bandit import bandits as B
    from mmrec.data.bundle import Bundle
    from mmrec.rank.reranker import FEATURES

    b = Bundle(DS)
    d = art_dir(DS, "models")
    z = dict(np.load(d / "test_candidates.npz"))
    es = b.eval_set("test")
    N = 20
    order = np.lexsort((-z["scores"], z["req"]))
    req, items = z["req"][order], z["item"][order]
    F = np.stack([z[f] for f in FEATURES], 1)[order]
    S = z["scores"][order]
    starts = np.searchsorted(req, np.arange(len(es)))
    ends = np.searchsorted(req, np.arange(len(es)), side="right")
    keep = np.flatnonzero(ends - starts >= N)
    rows = np.stack([np.arange(s, s + N) for s in starts[keep]])
    feat, sc, it = F[rows], S[rows], items[rows]
    mu = np.nanmean(feat.reshape(-1, feat.shape[-1]), 0)
    sd = np.nanstd(feat.reshape(-1, feat.shape[-1]), 0) + 1e-6
    featz = np.nan_to_num((feat - mu) / sd)
    test_counts = np.bincount(b.inter.item[b.inter.ts >= b.t_test], minlength=b.n_items)
    appeal = (pd.Series(test_counts).rank(pct=True).to_numpy() * (test_counts > 0)).astype(np.float32)
    future = [set(es.targets(r).tolist()) for r in keep]
    ctx = B.build_contexts(featz, sc, it, future, appeal)
    dim = ctx.X.shape[2]
    log(f"bandit contexts: {ctx.R:,} requests x {N} arms x {dim} features; "
        f"ranker top-1 true CTR {ctx.p[:, 0].mean():.4f}, best-arm oracle {ctx.p.max(1).mean():.4f}")

    def policies():
        return [B.Greedy(), B.EpsGreedyRanker(0.1), B.LinearBandit(dim, "eps", eps=0.1),
                B.LinearBandit(dim, "ucb", alpha=0.1), B.LinearBandit(dim, "ucb", alpha=0.5)]

    ab = B.ab_test(policies, ctx, passes=3, seeds=range(5))
    for k, v in ab.items():
        log(f"  {k:<32} expected CTR {v['expected_ctr']:.4f} ± {v['expected_ctr_ci95']:.4f}  "
            f"explore {v['explore_rate']:.2f}  unique items {v['unique_items_shown']:.0f}")
    # off-policy evaluation: learn LinUCB on one half, judge frozen policies on logs from the other half
    rng = np.random.default_rng(0)
    perm = rng.permutation(ctx.R)
    fit, ev = ctx.take(perm[: ctx.R // 2]), ctx.take(perm[ctx.R // 2 :])
    lin = B.LinearBandit(dim, "ucb", alpha=0.1)
    B.run_policy(lin, fit, np.arange(fit.R), rng)
    logs = B.log_data(B.SoftmaxRanker(3.0), ev, rng)
    w = B.fit_reward_model(ev, logs)
    ope = {}
    for pol in (B.Greedy(), B.EpsGreedyRanker(0.1), lin.frozen()):
        ope[pol.name] = {"true": B.true_value(pol, ev), **B.ope(pol, ev, logs, w)}
        e = ope[pol.name]
        log(f"  OPE {pol.name:<34} true {e['true']:.4f}  IPS {e['IPS']:.4f}  SNIPS {e['SNIPS']:.4f}  "
            f"DM {e['DM']:.4f}  DR {e['DR']:.4f}")
    (RESULTS / f"{DS}_bandit.json").write_text(json.dumps(
        {"contexts": {"requests": ctx.R, "arms": N, "dim": dim, "ranker_top1_ctr": float(ctx.p[:, 0].mean()),
                      "oracle_ctr": float(ctx.p.max(1).mean())}, "ab_test": ab, "ope": ope}, indent=2))
    # serving policy: LinUCB trained on all contexts, with the feature standardisation the API needs
    serve = B.LinearBandit(dim, "ucb", alpha=0.1)
    B.run_policy(serve, ctx, np.arange(ctx.R), rng)
    np.savez(d / "linucb.npz", A_inv=serve.A_inv, b=serve.b, alpha=0.1, mu=mu, sd=sd)


def _faiss_bench(V: np.ndarray, Q: np.ndarray, k: int = 10) -> dict:
    """Build time, single-query latency, batched throughput and recall@k against exact search, per index type.

    Recall is tie-aware: a returned item counts if its exact score reaches the exact k-th best score. (All
    three indexes store full vectors, so the scores they return are exact dot products.) Comparing item ids
    instead would count arbitrary tie-breaks among equal-scored items as misses."""
    from mmrec import index as fi

    kth = None
    out = {}
    for kind in ("flat", "hnsw", "ivf"):
        t = time.perf_counter()
        idx = fi.build_index(V, kind)
        build = time.perf_counter() - t
        fi.search(idx, Q[:8], k)  # warm-up
        lat = []
        for q in Q:
            t = time.perf_counter()
            fi.search(idx, q[None], k)
            lat.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter()
        D, _ = fi.search(idx, Q, k)
        batch_s = time.perf_counter() - t
        if kind == "flat":
            kth = D[:, k - 1 : k]
        rec = float(np.mean(D >= kth - 1e-5))
        out[kind] = {"build_seconds": round(build, 3), "p50_ms": float(np.percentile(lat, 50)),
                     "p99_ms": float(np.percentile(lat, 99)), "single_qps": float(1e3 / np.mean(lat)),
                     "batch_qps": float(len(Q) / batch_s), "recall@10_vs_flat": rec}
    return out


def stage_serving(a):
    """FAISS benchmark on the two-tower item index (real size + a scaled-up synthetic catalogue) and end-to-end
    API latency, measured in-process through the ASGI stack (excludes network)."""
    import os

    from fastapi.testclient import TestClient

    from mmrec.data.bundle import Bundle
    from mmrec.serving.pipeline import load_content, load_two_tower

    b = Bundle(DS)
    content = load_content(DS)
    tt = load_two_tower(DS, "best", b, content, "cpu")
    V = tt.all_items().cpu().numpy().astype(np.float32)
    es = b.eval_set("test")
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(es.hist_len > 0)  # an empty history gives a constant user vector: every item ties
    req = rng.choice(pool, min(a.bench_queries, len(pool)), replace=False)
    with torch.no_grad():
        Q = tt.user_vectors(es, req).cpu().numpy().astype(np.float32)
    out = {"n_items": int(len(V)), "dim": int(V.shape[1]), "n_queries": int(len(Q)), "faiss": _faiss_bench(V, Q)}
    for kind, r in out["faiss"].items():
        log(f"  FAISS {kind:<5} n={len(V):,}  p50 {r['p50_ms']:.3f} ms  batch {r['batch_qps']:,.0f} q/s  "
            f"recall@10 {r['recall@10_vs_flat']:.3f}")
    if a.bench_scale > len(V):
        # the real catalogue is small; replicate item vectors with noise to see how each index scales
        reps = int(np.ceil(a.bench_scale / len(V)))
        big = np.concatenate([V + 0.05 * rng.standard_normal(V.shape).astype(np.float32) for _ in range(reps)])
        big = big[: a.bench_scale]
        big /= np.linalg.norm(big, axis=1, keepdims=True)
        out["faiss_scaled"] = {"n_items": int(len(big)), **_faiss_bench(big, Q)}
        for kind, r in out["faiss_scaled"].items():
            if isinstance(r, dict):
                log(f"  FAISS {kind:<5} n={len(big):,}  p50 {r['p50_ms']:.3f} ms  batch {r['batch_qps']:,.0f} q/s  "
                    f"recall@10 {r['recall@10_vs_flat']:.3f}")

    from mmrec.serving import app as app_mod

    os.environ["MMREC_DATASET"] = DS
    app_mod.STATE.clear()
    app_mod.LAT.clear()
    users = es.users[req[: a.bench_requests]]
    calls = [("GET", "/recommend/{u}", {"k": 10}), ("GET", "/recommend/{u}", {"k": 10, "explore": "true"}),
             ("GET", "/similar/{i}", {"k": 10})]
    if a.bench_search:
        calls.append(("GET", "/search/text", {"q": "racing game for the whole family", "encoder": "clip"}))
    api = {}
    with TestClient(app_mod.app) as c:
        for method, path, params in calls:
            label = path.replace("{u}", "{user}").replace("{i}", "{item}") + ("?explore" if "explore" in params else "")
            for j, u in enumerate([users[0]] * 3 + list(users)):  # 3 warm-up calls, not timed
                url = path.format(u=int(u), i=int(rng.integers(b.n_items)))
                t = time.perf_counter()
                r = c.request(method, url, params=params)
                ms = (time.perf_counter() - t) * 1e3
                assert r.status_code == 200, (url, r.text[:200])
                if j >= 3:
                    api.setdefault(label, []).append(ms)
        stage_ms = {}
        for u in users:
            for k_, v in c.get(f"/recommend/{int(u)}", params={"k": 10, "explore": "true"}).json()["timings_ms"].items():
                stage_ms.setdefault(k_, []).append(v)
    out["api"] = {k: {"n": len(v), "p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
                      "p99_ms": float(np.percentile(v, 99))} for k, v in api.items()}
    out["recommend_stage_p50_ms"] = {k: float(np.percentile(v, 50)) for k, v in stage_ms.items()}
    for k, v in out["api"].items():
        log(f"  API {k:<26} p50 {v['p50_ms']:.1f} ms  p95 {v['p95_ms']:.1f} ms  p99 {v['p99_ms']:.1f} ms")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{DS}_serving.json").write_text(json.dumps(out, indent=2))


STAGES = ["prepare", "images", "content", "baselines", "sequential", "twotower", "rank", "bandit", "serving"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES + ["all"])
    p.add_argument("--force", action="store_true", help="recompute cached content embeddings")
    p.add_argument("--workers", type=int, default=32, help="image download threads")
    p.add_argument("--workers-dl", type=int, default=4, help="DataLoader workers")
    p.add_argument("--cnn-epochs", type=int, default=6)
    p.add_argument("--max-minutes", type=float, default=40, help="time budget per neural model")
    p.add_argument("--rank-val-requests", type=int, default=15000)
    p.add_argument("--bench-queries", type=int, default=2000, help="FAISS benchmark queries (test-user vectors)")
    p.add_argument("--bench-requests", type=int, default=200, help="timed API requests per endpoint")
    p.add_argument("--bench-scale", type=int, default=1_000_000, help="scaled synthetic catalogue for FAISS")
    p.add_argument("--no-bench-search", dest="bench_search", action="store_false", help="skip /search/text timing")
    p.add_argument("--redo", action="store_true", help="re-run stages already marked done")
    p.add_argument("--fresh", action="store_true", help="discard per-epoch training checkpoints")
    a = p.parse_args()
    seed_everything(0)
    log(f"device: {device()}")
    if a.fresh:
        for f in art_dir(DS, "ckpt").glob("*.ckpt"):
            f.unlink()
    for s in STAGES if a.stage == "all" else [a.stage]:
        mark = stage_marker(s)
        if mark.exists() and not a.redo and a.stage == "all":
            log(f"===== {s}: already done ({json.loads(mark.read_text())['finished']}), skipping")
            continue
        t0 = time.time()
        log(f"===== {s}")
        globals()[f"stage_{s}"](a)
        mins = (time.time() - t0) / 60
        mark.write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M"), "minutes": round(mins, 1)}))
        log(f"===== {s} done in {mins:.1f} min")
    if a.stage == "all":
        from report import write_report

        log(f"results tables -> {write_report(RESULTS, DS)}")


if __name__ == "__main__":
    main()
