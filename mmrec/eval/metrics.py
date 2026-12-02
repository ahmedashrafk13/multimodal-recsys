"""Ranking, coverage and diversity metrics over full-catalog top-K lists (no sampled-negative metrics).

All accuracy metrics take a (R, K) top-K matrix and CSR target sets.
  Recall@k  = |top-k ∩ T| / |T|
  NDCG@k    = DCG@k / IDCG@k with binary gains, IDCG over min(|T|, k)
  HR@k      = 1[top-k ∩ T ≠ ∅]
  MRR@K     = 1 / rank of the first relevant item within the full K list (0 if none)
"""
from __future__ import annotations

import numpy as np


def hit_matrix(topk: np.ndarray, tgt_ptr: np.ndarray, tgt_items: np.ndarray) -> np.ndarray:
    R, K = topk.shape
    hits = np.zeros((R, K), bool)
    for r in range(R):
        t = tgt_items[tgt_ptr[r] : tgt_ptr[r + 1]]
        if len(t):
            hits[r] = np.isin(topk[r], t, assume_unique=False)
    return hits


def accuracy(hits: np.ndarray, n_tgt: np.ndarray, ks=(10, 20, 50, 100)) -> dict[str, float]:
    R, K = hits.shape
    if R == 0:
        return {}
    out = {}
    disc = 1.0 / np.log2(np.arange(2, K + 2))
    for k in ks:
        if k > K:
            continue
        h = hits[:, :k]
        out[f"recall@{k}"] = float(np.mean(h.sum(1) / np.maximum(n_tgt, 1)))
        dcg = (h * disc[:k]).sum(1)
        idcg = np.array([disc[: min(n, k)].sum() for n in n_tgt])
        out[f"ndcg@{k}"] = float(np.mean(dcg / np.maximum(idcg, 1e-12)))
        out[f"hr@{k}"] = float(np.mean(h.any(1)))
    first = np.where(hits.any(1), hits.argmax(1) + 1, 0)
    out[f"mrr@{K}"] = float(np.mean(np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)))
    return out


def beyond_accuracy(
    topk: np.ndarray,
    n_items: int,
    item_pop: np.ndarray,
    item_emb: np.ndarray | None = None,
    k: int = 10,
    n_users_pop: int | None = None,
) -> dict[str, float]:
    """Coverage, exposure concentration, novelty and intra-list diversity of the top-k lists.

    A popularity-only system scores well on NDCG in many datasets; these numbers expose it.
    """
    top = topk[:, :k]
    flat = top.ravel()
    flat = flat[flat >= 0]  # candidate-based rankers pad short lists with -1
    expo = np.bincount(flat, minlength=n_items).astype(np.float64)
    out = {f"coverage@{k}": float((expo > 0).mean())}
    s = np.sort(expo)
    n = len(s)
    out[f"gini@{k}"] = float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * s.sum())) if s.sum() else 0.0
    head = np.argsort(-item_pop)[: max(1, int(0.2 * n_items))]
    is_head = np.zeros(n_items, bool)
    is_head[head] = True
    out[f"head_share@{k}"] = float(is_head[flat].mean())
    denom = n_users_pop or max(item_pop.max(), 1)
    p = np.clip(item_pop / denom, 1e-9, 1)
    out[f"novelty@{k}"] = float((-np.log2(p))[flat].mean())
    if item_emb is not None:
        e = item_emb / np.maximum(np.linalg.norm(item_emb, axis=1, keepdims=True), 1e-9)
        ild = []
        for row in top[: min(len(top), 5000)]:
            v = e[row]
            sim = v @ v.T
            ild.append(1 - (sim.sum() - np.trace(sim)) / (k * (k - 1)))
        out[f"ild@{k}"] = float(np.mean(ild))
    return out
