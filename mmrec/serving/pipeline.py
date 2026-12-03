"""Online recommender: FAISS two-tower retrieval -> SASRec scoring -> LightGBM re-rank -> optional LinUCB slot.

State is a simulated clock `now` (defaults to the test cutoff) plus an online feature store materialised as
of `now`; stream events advance the clock, append to user histories and bump item counters.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict

import numpy as np
import torch

from .. import index as faiss_index
from ..config import art_dir
from ..content.encoders import l2n
from ..data.bundle import Bundle
from ..features.definitions import MONTH, WEEK, build_store
from ..models.sequential import SeqRec
from ..models.two_tower import TwoTower
from ..rank.reranker import FEATURES, ITEM_FEATS, ItemSide, featurize

_ITEM_SRC = {"log_pop_all", "log_pop_7d", "log_pop_30d", "avg_rating", "item_age_days", "item_days_since_last"}


def load_content(dataset: str) -> dict[str, np.ndarray]:
    c = art_dir(dataset, "content")
    out = {}
    for name in ("text", "clip_img", "clip_txt", "has_image", "cnn_img", "cnn_txt"):
        p = c / f"{name}.npy"
        if p.exists():
            out[name] = np.load(p)
    return out


def load_two_tower(dataset: str, tag: str, bundle: Bundle, content: dict, device="cpu") -> TwoTower:
    d = art_dir(dataset, "models")
    cfg = json.loads((d / f"two_tower_{tag}.json").read_text())
    feats = {k: content[k] for k in cfg["content"]}
    m = TwoTower(bundle.n_items, feats, bundle.train_item_mask, **cfg["kwargs"]).to(device)
    m.load_state_dict(torch.load(d / f"two_tower_{tag}.pt", map_location=device), strict=False)
    return m.eval()


def load_seq(dataset: str, tag: str, n_items: int, device="cpu") -> SeqRec:
    d = art_dir(dataset, "models")
    cfg = json.loads((d / f"{tag}.json").read_text())
    m = SeqRec(n_items, **cfg["kwargs"]).to(device)
    m.load_state_dict(torch.load(d / f"{tag}.pt", map_location=device))
    return m.eval()


class Recommender:
    def __init__(self, dataset: str, tt_tag: str = "best", now: int | None = None, device: str = "cpu",
                 n_candidates=(150, 100, 100, 200), with_search: bool = True, warehouse=None):
        """warehouse: the offline interaction log that daily batch jobs (`refresh_batch`) read from. Defaults to
        the log before `now`; the replay evaluation passes the full log, and every read of it is filtered
        to rows strictly before the batch time, so nothing from the future is visible."""
        t0 = time.time()
        self.b = b = Bundle(dataset)
        self.dataset, self.dev = dataset, device
        self.now = int(now or b.t_test)
        self.content = content = load_content(dataset)
        n = b.n_items
        zeros512 = np.zeros((n, 512), np.float32)
        self.side = ItemSide.from_items(b.items, content.get("clip_img", zeros512), content.get("clip_txt", zeros512),
                                        content["text"], content.get("has_image", np.zeros(n, bool)))
        self.tt = load_two_tower(dataset, tt_tag, b, content, device)
        self.V = self.tt.all_items().cpu().numpy()
        self.ann = faiss_index.build_index(self.V, "hnsw")
        self.sas = load_seq(dataset, "sasrec", n, device)
        import lightgbm as lgb

        self.ranker = lgb.Booster(model_file=str(art_dir(dataset, "models") / "ranker.txt"))
        self.k_tt, self.k_sas, self.k_cv, self.k_pop = n_candidates
        past = b.inter[b.inter.ts < self.now]
        self.warehouse = past if warehouse is None else warehouse
        # catalogue = items launched before `now`; the stream adds new launches as their first event arrives
        self.avail = b.available(self.now + 1).copy()
        self.store = build_store(self.warehouse)
        self.store.materialize(self.now + 1, lags=(WEEK, MONTH))
        from ..models.covisit import CoVisit

        self.covisit = CoVisit(n).fit(self.warehouse, self.now + 1)
        self.batch_time = self.now
        self.hist: dict[int, list] = defaultdict(list)
        for u, i, t in zip(past.user.to_numpy(), past.item.to_numpy(), past.ts.to_numpy()):
            self.hist[int(u)].append((int(i), int(t)))
        self.lock = threading.Lock()
        self._pop_order, self._pop_dirty = None, True
        self.bandit = self._load_bandit()
        self.search = SearchIndex(content, dataset, device) if with_search else None
        self.events_applied = 0
        self.load_seconds = time.time() - t0

    # ------------------------------------------------------------------ state
    def _load_bandit(self):
        p = art_dir(self.dataset, "models") / "linucb.npz"
        if not p.exists():
            return None
        from ..bandit.bandits import LinearBandit

        z = np.load(p)
        lb = LinearBandit(len(z["b"]), "ucb", float(z["alpha"]))
        lb.A_inv, lb.b = z["A_inv"], z["b"]
        self.bandit_feat_mu, self.bandit_feat_sd = z["mu"], z["sd"]
        return lb

    def on_event(self, e: dict) -> None:
        u, i, ts = int(e["user"]), int(e["item"]), int(e["ts"])
        r = float(e.get("rating", 0.0))
        with self.lock:
            self.hist[u].append((i, ts))
            cur = self.store.online.get("item_counts", {}).get(i, {})
            self.store.push("item_counts", [{
                "item": i, "ts": ts, "cum_count": cur.get("cum_count", 0) + 1,
                "cum_rating_sum": cur.get("cum_rating_sum", 0) + r,
                "first_ts": cur.get("first_ts", ts) if cur else ts, "last_ts": ts,
            }])
            self.avail[i] = True
            self.now = max(self.now, ts)
            self.events_applied += 1
            self._pop_dirty = True

    def refresh_batch(self, t: int) -> None:
        """The daily batch job: re-materialise the online store (incl. the 7/30-day lagged snapshots) and refit
        co-visitation from the warehouse as of `t`. Streamed pushes keep the latest counts fresh in between."""
        from ..models.covisit import CoVisit

        cv = CoVisit(self.b.n_items).fit(self.warehouse, t + 1)
        with self.lock:
            self.store.materialize(t + 1, lags=(WEEK, MONTH))
            self.covisit = cv
            self.batch_time = t
            self._pop_dirty = True

    def _item_features(self, cand: np.ndarray) -> dict[str, np.ndarray]:
        df = self.store.get_online_features([f"item_derived:{f}" for f in ITEM_FEATS], cand.tolist(), self.now)
        out = {}
        for c in ITEM_FEATS:
            a = np.full(self.b.n_items, np.nan, np.float32)
            a[cand] = df[c].to_numpy(np.float32)
            out[c] = a
        return out

    def _pop(self) -> np.ndarray:
        if self._pop_dirty or self._pop_order is None:
            all_items = np.arange(self.b.n_items)
            df = self.store.get_online_features(["item_derived:log_pop_30d"], all_items.tolist(), self.now)
            pop = np.nan_to_num(df["log_pop_30d"].to_numpy(), nan=0.0)
            self._pop_order = np.argsort(-np.where(self.avail, pop, -np.inf))
            self._pop_dirty = False
        return self._pop_order

    # ------------------------------------------------------------------ recommend
    @torch.no_grad()
    def recommend(self, user: int, k: int = 10, explore: bool = False) -> dict:
        T = {}
        t = time.perf_counter()
        with self.lock:
            h = list(self.hist.get(int(user), []))
            now = self.now
            avail = self.avail.copy()
            covisit = self.covisit
            pop_order = self._pop()
        hist = np.array([x[0] for x in h], np.int64)
        hist_ts = np.array([x[1] for x in h], np.int64)
        seen = set(hist.tolist())
        gone = ~avail
        # stage 1: two-tower + FAISS (over-fetch, then drop seen items and items not launched yet)
        u = self.tt.users(self.tt.pad_hist([hist])).cpu().numpy()
        _, ann = faiss_index.search(self.ann, u, 2 * self.k_tt + len(seen))
        tt_c = [i for i in ann[0].tolist() if i >= 0 and i not in seen and avail[i]][: self.k_tt]
        tt = (self.V @ u[0]).astype(np.float32)
        tt[gone] = -np.inf
        T["retrieval_ms"] = (time.perf_counter() - t) * 1e3
        # stage 2: SASRec + item-to-item co-visitation + recent popularity
        t = time.perf_counter()
        x = torch.as_tensor(self.sas.infer_input(hist)[None], device=self.dev)
        sa = self.sas.logits(self.sas.last_hidden(x))[0].float().cpu().numpy()
        cv = covisit.score_hists([hist])[0]
        sa[gone] = -np.inf
        cv[gone] = -np.inf
        if len(hist):
            tt[hist] = -np.inf
            sa[hist] = -np.inf
            cv[hist] = -np.inf
        sa_c = np.argpartition(-sa, self.k_sas)[: self.k_sas].tolist()
        cv_top = np.argpartition(-cv, self.k_cv)[: self.k_cv]
        cv_c = cv_top[cv[cv_top] > 0].tolist()
        pop_c = [i for i in pop_order[: self.k_pop + len(seen)].tolist() if i not in seen][: self.k_pop]
        cand = np.array(list(dict.fromkeys(tt_c + sa_c + cv_c + pop_c)), np.int64)
        tt_rank, sa_rank, cv_rank = _rank(tt), _rank(sa), _rank(cv)
        T["sequential_ms"] = (time.perf_counter() - t) * 1e3
        # stage 3: features + LambdaMART
        t = time.perf_counter()
        f = featurize(cand, hist, hist_ts, now, tt, tt_rank, sa, sa_rank, cv, cv_rank, self._item_features(cand),
                      self.side)
        X = np.stack([f[c] for c in FEATURES], 1)
        T["features_ms"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        s = self.ranker.predict(X, num_threads=1)
        order = np.argsort(-s)
        ranked, scores = cand[order], s[order]
        T["rerank_ms"] = (time.perf_counter() - t) * 1e3
        # stage 4: exploration slot
        explored = False
        if explore and self.bandit is not None:
            t = time.perf_counter()
            N = min(20, len(ranked))
            fz = (X[order[:N]] - self.bandit_feat_mu) / self.bandit_feat_sd
            z = (scores[:N] - scores[:N].mean()) / (scores[:N].std() + 1e-6)
            Xb = np.concatenate([np.ones((N, 1)), z[:, None], (1.0 / np.arange(1, N + 1))[:, None],
                                 np.nan_to_num(fz)], 1)
            a = int(np.argmax(self.bandit.scores(Xb)))
            if a != 0:
                explored = True
                ranked = np.concatenate([[ranked[a]], np.delete(ranked, a)])
                scores = np.concatenate([[scores[a]], np.delete(scores, a)])
            T["bandit_ms"] = (time.perf_counter() - t) * 1e3
        top = ranked[:k]
        return {"user": int(user), "history_len": len(hist), "explored": explored,
                "items": [self.item_card(int(i), float(sc)) for i, sc in zip(top, scores[:k])],
                "n_candidates": len(cand), "timings_ms": {k_: round(v, 3) for k_, v in T.items()}}

    def item_card(self, i: int, score: float | None = None) -> dict:
        r = self.b.items.iloc[i]
        d = {"item": i, "asin": r.asin, "title": r.title, "store": r.store, "category": r.category,
             "image_url": r.image_url if isinstance(r.image_url, str) else None}
        if score is not None:
            d["score"] = round(score, 5)
        return d

    def similar(self, item: int, k: int = 10) -> list[dict]:
        _, nn = faiss_index.search(self.ann, self.V[item : item + 1], k + 1)
        return [self.item_card(int(i)) for i in nn[0] if i != item][:k]


def _rank(s: np.ndarray) -> np.ndarray:
    r = np.empty(len(s), np.float32)
    r[np.argsort(-s)] = np.arange(1, len(s) + 1)
    return r


class SearchIndex:
    """Product search over item images: CLIP ViT (zero-shot) or the contrastively trained ResNet."""

    def __init__(self, content: dict, dataset: str, device="cpu"):
        self.dev, self.dataset = device, dataset
        self.has = content.get("has_image")
        self.items = np.flatnonzero(self.has) if self.has is not None else np.zeros(0, np.int64)
        self.idx = {}
        if "clip_img" in content:
            self.idx["clip"] = faiss_index.build_index(content["clip_img"][self.items], "flat")
        if "cnn_img" in content:
            self.idx["cnn"] = faiss_index.build_index(content["cnn_img"][self.items], "flat")
        self._clip = self._minilm = self._cnn = None

    def _clip_model(self):
        if self._clip is None:
            from ..content.encoders import load_clip

            self._clip = load_clip(self.dev)
        return self._clip

    @torch.no_grad()
    def text_query(self, q: str, encoder: str = "clip") -> np.ndarray:
        if encoder == "clip":
            m, _, tok = self._clip_model()
            return l2n(m.encode_text(tok([q]).to(self.dev)).float().cpu().numpy())
        if self._minilm is None:
            from sentence_transformers import SentenceTransformer

            from ..content.encoders import TEXT_MODEL

            self._minilm = SentenceTransformer(TEXT_MODEL, device=str(self.dev))
        e = self._minilm.encode([q], normalize_embeddings=True)
        return self._cnn_model().text(torch.as_tensor(e, device=self.dev)).float().cpu().numpy()

    def _cnn_model(self):
        if self._cnn is None:
            from ..content.contrastive import ResNetContrastive

            m = ResNetContrastive(device=self.dev)
            p = art_dir(self.dataset, "content") / "resnet_contrastive.pt"
            m.load_state_dict(torch.load(p, map_location=self.dev))
            self._cnn = m.to(self.dev).eval()
        return self._cnn

    @torch.no_grad()
    def image_query(self, img, encoder: str = "clip") -> np.ndarray:
        if encoder == "clip":
            m, pre, _ = self._clip_model()
            return l2n(m.encode_image(pre(img)[None].to(self.dev)).float().cpu().numpy())
        from ..content.encoders import resnet_transform

        return self._cnn_model().image(resnet_transform()(img)[None].to(self.dev)).float().cpu().numpy()

    def search(self, qv: np.ndarray, k: int, encoder: str) -> list[tuple[int, float]]:
        s, i = faiss_index.search(self.idx[encoder], qv, k)
        return [(int(self.items[j]), float(v)) for j, v in zip(i[0], s[0]) if j >= 0]
