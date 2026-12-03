"""Stage 3: candidate generation from several sources + LightGBM LambdaMART re-ranking.

Candidates per request: two-tower top-K ∪ SASRec top-K ∪ co-visitation top-K ∪ recent-popularity top-K
(history and items launched after the cutoff excluded).
Features per (request, candidate):
  retrieval  tt_score, tt_rank                    two-tower score and its full-catalog rank
  sequential sas_score, sas_rank                  SASRec score and rank
  item-item  cv_score, cv_rank                    time-decayed co-visitation with the recent history
  multimodal img_sim        candidate CLIP image · mean CLIP image of the last 10 history items
             img_txt_sim    candidate CLIP image · mean CLIP *text* of the last 10 history titles (cross-modal)
             txt_sim        candidate MiniLM text · mean MiniLM text of the history
  popularity log_pop_all, log_pop_7d, log_pop_30d, avg_rating     (point-in-time, from the feature store)
  recency    item_age_days, item_days_since_last, user_days_since_last
  user/item  hist_len, same_store_frac, same_cat_frac, has_image, log_price
The ranker trains on the validation window (labels: candidate in the user's val targets) and is evaluated
on the test window, so its labels and its evaluation never overlap in time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..data.bundle import EvalSet

FEATURES = [
    "tt_score", "tt_rank", "sas_score", "sas_rank", "cv_score", "cv_rank", "img_sim", "img_txt_sim", "txt_sim",
    "log_pop_all", "log_pop_7d", "log_pop_30d", "avg_rating", "item_age_days", "item_days_since_last",
    "user_days_since_last", "hist_len", "same_store_frac", "same_cat_frac", "has_image", "log_price",
]


@dataclass
class ItemSide:
    clip_img: np.ndarray  # (n_items, 512) zeros where no image
    clip_txt: np.ndarray  # (n_items, 512)
    text: np.ndarray  # (n_items, 384)
    has_image: np.ndarray
    store_id: np.ndarray
    cat_id: np.ndarray
    log_price: np.ndarray

    @classmethod
    def from_items(cls, items: pd.DataFrame, clip_img, clip_txt, text, has_image) -> ItemSide:
        price = items.price.to_numpy(dtype=np.float64, na_value=np.nan)
        return cls(clip_img, clip_txt, text, has_image,
                   pd.factorize(items.store)[0], pd.factorize(items.category)[0], np.log1p(price))


def _profile(emb: np.ndarray, hist: np.ndarray, mask: np.ndarray | None = None, last: int = 10) -> np.ndarray:
    h = hist[-last:]
    if mask is not None:
        h = h[mask[h]]
    if len(h) == 0:
        return np.zeros(emb.shape[1], np.float32)
    v = emb[h].mean(0)
    return v / max(np.linalg.norm(v), 1e-9)


def _ranks(scores: torch.Tensor) -> torch.Tensor:
    order = scores.argsort(1, descending=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, torch.arange(scores.shape[1], device=scores.device).expand_as(order))
    return r + 1


ITEM_FEATS = ("log_pop_all", "log_pop_7d", "log_pop_30d", "avg_rating", "item_age_days", "item_days_since_last")


def featurize(cand: np.ndarray, hist: np.ndarray, hist_ts: np.ndarray, cutoff: int, tt: np.ndarray,
              tt_rank: np.ndarray, sa: np.ndarray, sa_rank: np.ndarray, cv: np.ndarray, cv_rank: np.ndarray,
              ifeat: dict[str, np.ndarray], side: ItemSide) -> dict[str, np.ndarray]:
    """Feature rows for one request's candidates. Shared by offline training/eval and the online API, so
    the served features are computed by exactly the code the ranker was trained on."""
    n = len(cand)
    p_img = _profile(side.clip_img, hist, side.has_image)
    p_txt = _profile(side.clip_txt, hist)
    p_mini = _profile(side.text, hist, last=50)
    f = {
        "tt_score": tt[cand], "tt_rank": tt_rank[cand], "sas_score": sa[cand], "sas_rank": sa_rank[cand],
        "cv_score": np.log1p(np.maximum(cv[cand], 0)), "cv_rank": cv_rank[cand],
        "img_sim": side.clip_img[cand] @ p_img, "img_txt_sim": side.clip_img[cand] @ p_txt,
        "txt_sim": side.text[cand] @ p_mini,
        **{c: ifeat[c][cand] for c in ITEM_FEATS},
        "user_days_since_last": np.full(n, (cutoff - hist_ts[-1]) / 86400 if len(hist_ts) else np.nan),
        "hist_len": np.full(n, len(hist)),
        "has_image": side.has_image[cand].astype(np.float32),
        "log_price": side.log_price[cand],
    }
    if len(hist):
        f["same_store_frac"] = (side.store_id[cand][:, None] == side.store_id[hist][None]).mean(1)
        f["same_cat_frac"] = (side.cat_id[cand][:, None] == side.cat_id[hist][None]).mean(1)
    else:
        f["same_store_frac"] = f["same_cat_frac"] = np.zeros(n)
    return f


def item_feature_arrays(item_feats: pd.DataFrame) -> dict[str, np.ndarray]:
    return {c: item_feats[c].to_numpy(np.float32) for c in ITEM_FEATS}


def build_candidates(
    es: EvalSet,
    tt_scorer,
    sas_scorer,
    cv_scorer,
    pop_recent: np.ndarray,
    item_feats: pd.DataFrame,
    side: ItemSide,
    *,
    k_tt: int = 150,
    k_sas: int = 100,
    k_cv: int = 100,
    k_pop: int = 200,
    batch: int = 256,
) -> dict[str, np.ndarray]:
    """Returns flat arrays: req (request index), item, label, and one array per feature."""
    cols: dict[str, list] = {c: [] for c in ["req", "item", "label", *FEATURES]}
    gone = None if es.avail is None else torch.as_tensor(~es.avail)
    pop_order = np.argsort(-np.where(es.avail if es.avail is not None else True, pop_recent, -np.inf))
    ifeat = item_feature_arrays(item_feats)
    for s in range(0, len(es), batch):
        idx = np.arange(s, min(s + batch, len(es)))
        with torch.no_grad():
            tt = tt_scorer(es, idx).float()
            sa = sas_scorer(es, idx).float()
            cv = cv_scorer(es, idx).float()
            for x in (tt, sa, cv):
                if gone is not None:
                    x[:, gone.to(x.device)] = -torch.inf
            for j, r in enumerate(idx):  # exclude history from every source
                h = torch.as_tensor(es.hist(r))
                tt[j, h.to(tt.device)] = -torch.inf
                sa[j, h.to(sa.device)] = -torch.inf
                cv[j, h] = -torch.inf
            tt_rank, sa_rank, cv_rank = _ranks(tt).cpu().numpy(), _ranks(sa).cpu().numpy(), _ranks(cv).numpy()
            tt_top = torch.topk(tt, k_tt, 1).indices.cpu().numpy()
            sa_top = torch.topk(sa, k_sas, 1).indices.cpu().numpy()
            cv_val, cv_top = torch.topk(cv, k_cv, 1)
            cv_ok = (cv_val > 0).numpy()  # only items that actually co-occur with the history
            cv_top = cv_top.numpy()
            tt, sa, cv = tt.cpu().numpy(), sa.cpu().numpy(), cv.numpy()
        for j, r in enumerate(idx):
            hist = es.hist(r)
            hs = set(hist.tolist())
            pop = [i for i in pop_order[: k_pop + len(hist)] if i not in hs][:k_pop]
            cand = np.array(list(dict.fromkeys([*tt_top[j].tolist(), *sa_top[j].tolist(),
                                                *cv_top[j][cv_ok[j]].tolist(), *pop])))
            f = featurize(cand, hist, es.hist_times(r), es.cutoff, tt[j], tt_rank[j], sa[j], sa_rank[j],
                          cv[j], cv_rank[j], ifeat, side)
            cols["req"].append(np.full(len(cand), r))
            cols["item"].append(cand)
            cols["label"].append(np.isin(cand, es.targets(r)).astype(np.float32))
            for c in FEATURES:
                cols[c].append(f[c])
    return {c: np.concatenate(v).astype(np.int64 if c in ("req", "item") else np.float32) for c, v in cols.items()}


def candidate_recall(c: dict, es: EvalSet) -> float:
    """Fraction of target items that made it into the candidate set (ceiling for any re-ranker)."""
    hit = np.bincount(c["req"], weights=c["label"], minlength=len(es))
    return float(np.mean(hit / np.maximum(np.diff(es.tgt_ptr), 1)))


def to_matrix(c: dict) -> np.ndarray:
    return np.stack([c[f] for f in FEATURES], 1)


def take_requests(c: dict, reqs: np.ndarray) -> dict:
    """The candidate rows of the given requests (every value of `c` is a per-candidate array)."""
    m = np.isin(c["req"], reqs)
    return {k: v[m] for k, v in c.items()}


def candidate_ndcg(c: dict, scores: np.ndarray, k: int = 10) -> float:
    """Mean NDCG@k over the requests in `c` that have a positive candidate, ranking each request's candidates
    by `scores`. Used to compare re-ranker settings on validation folds; the ideal DCG counts only positives
    present in the pool, so this measures ordering quality, not retrieval."""
    order = np.lexsort((-scores, c["req"]))
    req, lab = c["req"][order], c["label"][order]
    starts = np.flatnonzero(np.r_[True, req[1:] != req[:-1]])
    ends = np.r_[starts[1:], len(req)]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    out = []
    for s, e in zip(starts, ends):
        y = lab[s:e]
        n_pos = int((y > 0).sum())
        if n_pos:
            out.append(float((y[:k] * disc[: min(k, e - s)]).sum() / disc[: min(k, n_pos)].sum()))
    return float(np.mean(out)) if out else 0.0


def train_ranker(c: dict, *, val_frac: float = 0.15, seed: int = 0, params: dict | None = None, log=print):
    import lightgbm as lgb

    reqs = np.unique(c["req"])
    pos_reqs = np.unique(c["req"][c["label"] > 0])  # requests with no positive candidate carry no signal
    rng = np.random.default_rng(seed)
    va_reqs = set(rng.choice(pos_reqs, max(1, int(val_frac * len(pos_reqs))), replace=False).tolist())
    keep = np.isin(c["req"], pos_reqs)
    is_va = np.array([r in va_reqs for r in c["req"]]) & keep
    is_tr = keep & ~is_va
    X, y, q = to_matrix(c), c["label"], c["req"]

    def ds(m):
        order = np.argsort(q[m], kind="stable")
        groups = np.unique(q[m][order], return_counts=True)[1]
        return lgb.Dataset(X[m][order], y[m][order], group=groups, feature_name=FEATURES, free_raw_data=False)

    p = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10, 20], "learning_rate": 0.05,
        "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambdarank_truncation_level": 30, "verbose": -1, "seed": seed,
        **(params or {}),
    }
    dtr, dva = ds(is_tr), ds(is_va)
    model = lgb.train(p, dtr, num_boost_round=2000, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    log(f"  ranker: {len(reqs)} requests ({len(pos_reqs)} with a positive candidate), "
        f"best iter {model.best_iteration}, val ndcg@10 {model.best_score['val']['ndcg@10']:.4f}")
    return model


def rank_topk(c: dict, scores: np.ndarray, n_req: int, K: int = 100) -> np.ndarray:
    """Order each request's candidates by `scores`; pad with -1 if a request has fewer than K candidates."""
    out = np.full((n_req, K), -1, np.int64)
    order = np.lexsort((-scores, c["req"]))
    req, item = c["req"][order], c["item"][order]
    starts = np.searchsorted(req, np.arange(n_req))
    ends = np.searchsorted(req, np.arange(n_req), side="right")
    for r in range(n_req):
        it = item[starts[r] : ends[r]][:K]
        out[r, : len(it)] = it
    return out
