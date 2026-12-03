import threading

import numpy as np
import pandas as pd
import pytest
import torch

from mmrec.bandit import bandits as B
from mmrec.content.contrastive import DualHeads, info_nce, retrieval_metrics
from mmrec.eval.evaluate import evaluate_topk, topk_from_scorer
from mmrec.eval.metrics import accuracy, beyond_accuracy, hit_matrix
from mmrec.features.definitions import WEEK, build_store, item_features_asof
from mmrec.features.store import Entity, FeatureStore, FeatureView
from mmrec.models.baselines import ALS, Popularity
from mmrec.models.covisit import CoVisit
from mmrec.models.sequential import SeqRec, bert4rec_batch, sasrec_batch
from mmrec.models.two_tower import TwoTower, train_two_tower
from mmrec.rank.reranker import ItemSide, build_candidates, candidate_recall, rank_topk, to_matrix, train_ranker
from mmrec.stream.bus import InMemoryBus, replay
from mmrec.train import quick_metric, train_sequential, val_subset


# ------------------------------------------------------------------ split discipline
def test_split_has_no_leakage(bundle):
    tr = bundle.train
    assert (tr.ts < bundle.t_val).all()
    assert not bundle.heldout[tr.user].any(), "held-out users must never be trained on"
    for stage, lo, hi in (("val", bundle.t_val, bundle.t_test), ("test", bundle.t_test, None)):
        es = bundle.eval_set(stage)
        assert len(es) > 0
        assert (es.hist_ts < es.cutoff).all()
        i = bundle.inter.set_index(["user", "item"]).ts
        for r in range(len(es)):
            assert not set(es.targets(r)) & set(es.hist(r))
            for it in es.targets(r):
                t = i.loc[(es.users[r], it)]
                assert t >= lo and (hi is None or t < hi)
    es = bundle.eval_set("test")
    assert es.heldout.any() and es.groups()["cold_users"].sum() >= 0


def test_metrics_hand_computed():
    topk = np.array([[5, 1, 2, 3], [9, 8, 7, 6]])
    ptr, items = np.array([0, 2, 3]), np.array([1, 3, 0])
    hits = hit_matrix(topk, ptr, items)
    assert hits.tolist() == [[False, True, False, True], [False] * 4]
    m = accuracy(hits, np.array([2, 1]), ks=(2, 4))
    assert m["recall@2"] == pytest.approx(0.25) and m["hr@2"] == pytest.approx(0.5)
    idcg = 1 + 1 / np.log2(3)
    assert m["ndcg@4"] == pytest.approx(0.5 * (1 / np.log2(3) + 1 / np.log2(5)) / idcg)
    assert m["mrr@4"] == pytest.approx(0.25)
    b = beyond_accuracy(np.array([[0, 1], [0, 1]]), 10, np.arange(10, dtype=float), k=2)
    assert b["coverage@2"] == pytest.approx(0.2)


# ------------------------------------------------------------------ feature store
def test_point_in_time_join_never_sees_the_future():
    ent = Entity("item", "item")
    src = pd.DataFrame({"item": [1, 1, 1, 2], "ts": [10, 20, 30, 5], "x": [1.0, 2.0, 3.0, 7.0]})
    fs = FeatureStore().apply(FeatureView("v", ent, ["x"], src, ttl_s=100))
    q = pd.DataFrame({"item": [1, 1, 1, 2, 3], "event_timestamp": [20, 25, 31, 200, 50]})
    got = fs.get_historical_features(q, ["v:x"]).x.tolist()
    assert got[:3] == [1.0, 2.0, 3.0]  # ts == event (20) is excluded: strictly earlier only
    assert np.isnan(got[3]) and np.isnan(got[4])  # TTL expired / unknown key


def test_item_features_unchanged_by_future_events(bundle):
    cutoff = bundle.t_val
    a = item_features_asof(build_store(bundle.inter), bundle.n_items, cutoff)
    future = bundle.inter[bundle.inter.ts >= cutoff].copy()
    future["rating"] = 5.0
    fake = pd.concat([bundle.inter[bundle.inter.ts < cutoff], future, future.assign(ts=future.ts + 1)])
    b = item_features_asof(build_store(fake), bundle.n_items, cutoff)
    pd.testing.assert_frame_equal(a, b)
    store = build_store(bundle.inter)
    store.materialize(cutoff, lags=(WEEK,))
    on = store.get_online_features(["item_derived:log_pop_all"], [0, 1, 2], now=cutoff)
    assert on.shape == (3, 1)


# ------------------------------------------------------------------ models
def test_popularity_and_als(bundle):
    es = bundle.eval_set("test")
    pop = Popularity(bundle)
    top = topk_from_scorer(pop.scorer, es, bundle.n_items, K=20)
    res = evaluate_topk(top, es, bundle, ks=(10, 20))
    assert set(res) >= {"all", "warm", "heldout_users", "cold_users", "beyond"}
    tr = bundle.train
    als = ALS(bundle.n_items, factors=16, iters=5).fit(tr.user.to_numpy(), tr.item.to_numpy(), bundle.n_users)
    s = als.scorer(es, np.arange(len(es)))
    assert s.shape == (len(es), bundle.n_items) and torch.isfinite(s).all()


def test_causal_mask_blocks_the_future():
    m = SeqRec(50, max_len=8, d=16, layers=2, heads=2, dropout=0.0, causal=True).eval()
    x = torch.tensor([[0, 0, 3, 4, 5, 6, 7, 8]])
    y = x.clone()
    y[0, -1] = 9
    h1, h2 = m.encode(x), m.encode(y)
    assert torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-6)
    assert not torch.allclose(h1[:, -1], h2[:, -1])
    b = SeqRec(50, max_len=8, d=16, dropout=0.0, causal=False).eval()
    assert not torch.allclose(b.encode(x)[:, 2], b.encode(y)[:, 2])  # bidirectional sees the future


def test_batches():
    x, y = sasrec_batch([np.array([3, 4, 5])], 4)
    assert x.tolist() == [[0, 0, 4, 5]] and y.tolist() == [[0, 0, 5, 6]]
    xb, yb = bert4rec_batch([np.array([3, 4, 5])], 4, mask_id=99, rng=np.random.default_rng(0))
    masked = xb == 99
    assert masked.any() and (yb[masked] > 0).all() and (yb[~masked] == 0).all()


@pytest.mark.parametrize("causal,loss", [(True, "ce"), (True, "bce"), (False, "ce")])
def test_sequential_learns(bundle, causal, loss):
    torch.manual_seed(0)
    m = SeqRec(bundle.n_items, max_len=20, d=32, layers=1, heads=2, dropout=0.1, causal=causal)
    val = val_subset(bundle, 300)
    before = quick_metric(m.eval().scorer, val, bundle.n_items)
    info = train_sequential(m, bundle.train_sequences(), val, loss=loss, epochs=30, batch=64, lr=3e-3,
                            eval_every=10, patience=10, log=lambda *_: None)
    assert info["best_val_ndcg@10"] > max(before, 0.05)


@pytest.mark.parametrize("neg", ["random", "hard"])
def test_two_tower_trains_and_handles_cold_items(bundle, content, neg):
    m = TwoTower(bundle.n_items, content, bundle.train_item_mask, d=16, d_id=16, max_len=20)
    val = val_subset(bundle, 300)
    freq = np.bincount(bundle.train.item, minlength=bundle.n_items)
    info = train_two_tower(m, bundle.train_sequences(), freq, val, quick_metric, negatives=neg, epochs=4,
                           batch=128, hard_lo=2, hard_hi=30, patience=5, log=lambda *_: None)
    assert info["best_val_ndcg@10"] > 0.02
    V = m.all_items()
    assert torch.allclose(V.norm(dim=1), torch.ones(bundle.n_items), atol=1e-4)
    empty = m.users(m.pad_hist([np.zeros(0, np.int64)]))
    assert torch.isfinite(empty).all()


def test_reranker_end_to_end(bundle, content):
    es_v, es_t = val_subset(bundle, 300), bundle.eval_set("test")
    pop = Popularity(bundle, 30)
    m = SeqRec(bundle.n_items, max_len=20, d=32, layers=1, dropout=0.1)
    train_sequential(m, bundle.train_sequences(), es_v, epochs=10, batch=64, lr=3e-3, eval_every=5, log=lambda *_: None)
    fs = build_store(bundle.inter)
    n = bundle.n_items
    side = ItemSide.from_items(bundle.items, np.zeros((n, 512), np.float32), np.zeros((n, 512), np.float32),
                               content["text"], np.zeros(n, bool))
    kw = dict(k_tt=40, k_sas=30, k_cv=20, k_pop=10)
    co_v = CoVisit(n).fit(bundle.inter, es_v.cutoff)
    co_t = CoVisit(n).fit(bundle.inter, es_t.cutoff)
    cv = build_candidates(es_v, pop.scorer, m.scorer, co_v.scorer, pop.scores(es_v.cutoff).numpy(),
                          item_features_asof(fs, n, es_v.cutoff), side, **kw)
    assert to_matrix(cv).shape[1] == 21 and candidate_recall(cv, es_v) > 0
    assert es_v.avail[cv["item"]].all(), "no candidate may be an item launched after the cutoff"
    ranker = train_ranker(cv, log=lambda *_: None)
    ct = build_candidates(es_t, pop.scorer, m.scorer, co_t.scorer, pop.scores(es_t.cutoff).numpy(),
                          item_features_asof(fs, n, es_t.cutoff), side, **kw)
    top = rank_topk(ct, ranker.predict(to_matrix(ct)), len(es_t), K=20)
    res = evaluate_topk(top, es_t, bundle, ks=(10, 20))
    assert 0 <= res["all"]["ndcg@10"] <= 1


def test_training_resumes_from_checkpoint(bundle, tmp_path):
    """Interrupted after 4 epochs, then resumed: continues from epoch 5, never from scratch."""
    val = val_subset(bundle, 200)
    ck = tmp_path / "sas.ckpt"
    kw = dict(max_len=20, d=16, layers=1, heads=2, dropout=0.1)
    torch.manual_seed(0)
    a = SeqRec(bundle.n_items, **kw)
    train_sequential(a, bundle.train_sequences(), val, epochs=4, batch=64, eval_every=2, patience=99, ckpt=ck,
                     log=lambda *_: None)
    st = torch.load(ck, weights_only=False)
    assert st["epoch"] == 4 and st["finished"]
    st["finished"] = False  # pretend it was killed after epoch 4 of 8
    torch.save(st, ck)
    msgs = []
    b = SeqRec(bundle.n_items, **kw)
    info = train_sequential(b, bundle.train_sequences(), val, epochs=8, batch=64, eval_every=2, patience=99, ckpt=ck,
                            log=msgs.append)
    assert any("resumed from epoch 4" in m for m in msgs)
    assert [h["epoch"] for h in info["history"]] == [2, 4, 6, 8]
    again = []
    train_sequential(SeqRec(bundle.n_items, **kw), bundle.train_sequences(), val, epochs=8, batch=64, eval_every=2,
                     ckpt=ck, log=again.append)
    assert not any("ep " in m for m in again), "a finished model must not train again"


# ------------------------------------------------------------------ content
def test_contrastive_and_retrieval():
    e = np.eye(5, dtype=np.float32)
    r = retrieval_metrics(e, e)
    assert r["R@1"] == 1.0 and r["MRR"] == 1.0
    h = DualHeads(8, 6, 4)
    zi, zt = h(torch.randn(10, 8), torch.randn(10, 6))
    assert info_nce(zi, zt, h.logit_scale).item() > 0


# ------------------------------------------------------------------ bandits / OPE
def test_sherman_morrison_matches_inverse():
    rng = np.random.default_rng(0)
    lb = B.LinearBandit(4, lam=1.0)
    A = np.eye(4)
    for _ in range(20):
        x = rng.normal(size=4)
        lb.update(x, 1.0)
        A += np.outer(x, x)
    assert np.allclose(lb.A_inv, np.linalg.inv(A))


def _toy_contexts(R=4000, N=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(R, N, 3)).astype(np.float32)
    X[..., 0] = 1
    p = 1 / (1 + np.exp(-(X[..., 1] * 1.5 - 1)))
    return B.Contexts(X, p.astype(np.float32), np.tile(np.arange(N), (R, 1)))


def test_ope_estimators_are_close_to_truth():
    ctx = _toy_contexts()
    logs = B.log_data(B.SoftmaxRanker(2.0), ctx, np.random.default_rng(1))
    w = B.fit_reward_model(ctx, logs)
    target = B.EpsGreedyRanker(0.2)
    truth = B.true_value(target, ctx)
    est = B.ope(target, ctx, logs, w)
    for k in ("IPS", "SNIPS", "DR"):
        assert abs(est[k] - truth) < 0.03, (k, est[k], truth)


def test_linucb_beats_greedy_when_ranker_is_wrong():
    ctx = _toy_contexts(3000)
    res = B.ab_test(lambda: [B.Greedy(), B.LinearBandit(3, "ucb", alpha=0.3)], ctx, passes=1, seeds=[0, 1])
    assert res["LinUCB (alpha=0.3)"]["expected_ctr"] > res["greedy (no exploration)"]["expected_ctr"]


# ------------------------------------------------------------------ stream
def test_in_memory_bus_replay():
    bus, got, stop = InMemoryBus(), [], threading.Event()
    th = threading.Thread(target=bus.consume, args=("interactions", got.append, stop), daemon=True)
    th.start()
    n = replay(({"user": 1, "item": i, "ts": i} for i in range(50)), bus=bus)
    for _ in range(50):
        if len(got) == n:
            break
        threading.Event().wait(0.05)
    stop.set()
    assert [e["item"] for e in got] == list(range(50))


# ------------------------------------------------------------------ catalogue-at-cutoff protocol
def test_targets_and_rankings_only_use_items_launched_before_cutoff(bundle):
    for stage in ("val", "test"):
        es = bundle.eval_set(stage)
        assert (bundle.first_seen[es.tgt_items] < es.cutoff).all()
        assert np.array_equal(es.avail, bundle.first_seen < es.cutoff)
        pop = Popularity(bundle)
        top = topk_from_scorer(pop.scorer, es, bundle.n_items, K=20)
        assert es.avail[top].all(), "a model must never rank an item that did not exist at the cutoff"


def test_covisit_ignores_events_at_or_after_cutoff(bundle):
    cut = bundle.t_test
    a = CoVisit(bundle.n_items).fit(bundle.inter, cut)
    later = bundle.inter.copy()
    later.loc[later.ts >= cut, "item"] = 0  # rewrite the future: must not change anything
    b = CoVisit(bundle.n_items).fit(later, cut)
    assert (a.C != b.C).nnz == 0
    s = a.score_hists([np.array([1, 2, 3]), np.zeros(0, np.int64)])
    assert s.shape == (2, bundle.n_items) and (s[1] == 0).all()


def test_candidate_ndcg_matches_hand_computed():
    from mmrec.rank.reranker import candidate_ndcg, take_requests

    # request 0: positives ranked 1st and 3rd of 3; request 1: one positive ranked 2nd; request 2: no positive
    c = {"req": np.array([0, 0, 0, 1, 1, 2, 2]), "item": np.arange(7),
         "label": np.array([1, 0, 1, 0, 1, 0, 0], np.float32)}
    s = np.array([0.9, 0.5, 0.1, 0.8, 0.2, 0.5, 0.4])
    r0 = (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    r1 = (1 / np.log2(3)) / 1.0
    assert np.isclose(candidate_ndcg(c, s), (r0 + r1) / 2)  # request 2 carries no signal and is skipped
    assert np.isclose(candidate_ndcg(take_requests(c, np.array([1])), s[c["req"] == 1]), r1)
