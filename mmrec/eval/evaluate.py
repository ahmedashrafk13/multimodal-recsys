"""Shared evaluation: every model is scored by the same function over the same EvalSet and groups."""
from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import torch

from ..data.bundle import Bundle, EvalSet
from .metrics import accuracy, beyond_accuracy, hit_matrix

Scorer = Callable[[EvalSet, np.ndarray], torch.Tensor]  # (es, request idx) -> (b, n_items) scores


@torch.no_grad()
def topk_from_scorer(scorer: Scorer, es: EvalSet, n_items: int, K: int = 100, batch: int = 512) -> np.ndarray:
    out = np.zeros((len(es), K), np.int64)
    for s in range(0, len(es), batch):
        idx = np.arange(s, min(s + batch, len(es)))
        sc = scorer(es, idx).float()
        if es.avail is not None:  # items launched after the cutoff cannot be recommended at the cutoff
            sc[:, torch.as_tensor(~es.avail, device=sc.device)] = -torch.inf
        rows, cols = [], []
        for j, r in enumerate(idx):
            h = es.hist(r)
            rows.append(np.full(len(h), j))
            cols.append(h)
        if rows:
            rr = torch.as_tensor(np.concatenate(rows), device=sc.device)
            cc = torch.as_tensor(np.concatenate(cols), device=sc.device)
            sc[rr, cc] = -torch.inf
        out[idx] = torch.topk(sc, K, dim=1).indices.cpu().numpy()
    return out


def evaluate_topk(
    topk: np.ndarray,
    es: EvalSet,
    bundle: Bundle,
    ks=(10, 20, 50, 100),
    item_emb: np.ndarray | None = None,
) -> dict:
    hits = hit_matrix(topk, es.tgt_ptr, es.tgt_items)
    n_tgt = np.diff(es.tgt_ptr)
    res = {}
    for g, m in es.groups().items():
        res[g] = {"n": int(m.sum()), **accuracy(hits[m], n_tgt[m], ks)}
    # cold items: only targets the training data never contained; requests that have at least one
    cold = es.cold_item[es.tgt_items]
    per_req = np.add.reduceat(cold, es.tgt_ptr[:-1]) if len(cold) else []
    c_ptr = np.concatenate([[0], np.cumsum(per_req)]).astype(np.int64)
    c_n = np.diff(c_ptr)
    has = c_n > 0
    if has.any():
        c_items = es.tgt_items[cold]
        sel = np.flatnonzero(has)
        sub_ptr = np.concatenate([[0], np.cumsum(c_n[sel])])
        sub_items = np.concatenate([c_items[c_ptr[r] : c_ptr[r + 1]] for r in sel])
        ch = hit_matrix(topk[sel], sub_ptr, sub_items)
        res["cold_items"] = {"n": int(len(sel)), **accuracy(ch, c_n[sel], ks)}
    pop = bundle.item_counts(es.cutoff)
    res["beyond"] = beyond_accuracy(topk, bundle.n_items, pop, item_emb, k=10, n_users_pop=bundle.n_users)
    res["_per_request"] = per_request(hits, n_tgt)
    return res


def per_request(hits: np.ndarray, n_tgt: np.ndarray) -> dict[str, np.ndarray]:
    """Per-request NDCG@10 / Recall@20 / HR@10, kept for bootstrap CIs and paired significance tests."""
    disc = 1.0 / np.log2(np.arange(2, 12))
    idcg = np.array([disc[: min(n, 10)].sum() for n in n_tgt])
    return {
        "ndcg@10": ((hits[:, :10] * disc).sum(1) / np.maximum(idcg, 1e-12)).astype(np.float32),
        "recall@20": (hits[:, :20].sum(1) / np.maximum(n_tgt, 1)).astype(np.float32),
        "hr@10": hits[:, :10].any(1).astype(np.float32),
    }


def fmt_row(name: str, res: dict, keys=("recall@20", "ndcg@10", "hr@10", "mrr@100")) -> str:
    a = res["all"]
    return f"{name:<34}" + "  ".join(f"{k}={a.get(k, float('nan')):.4f}" for k in keys)


def save_result(path, name: str, stage: str, res: dict, extra: dict | None = None) -> None:
    rec = {"model": name, "stage": stage, **(extra or {}), "results": {k: v for k, v in res.items()
                                                                       if not k.startswith("_")}}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
