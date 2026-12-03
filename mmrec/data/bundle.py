"""Dataset bundle: id mapping, the user + time split, and leakage-safe evaluation sets.

Split protocol (no random split anywhere):
  * Two global time cutoffs t_val < t_test chosen at interaction-time quantiles.
  * A random 10% of users are *held out*: none of their interactions are used to train any model.
  * Models train on interactions of non-held-out users with ts < t_val.
  * Eval stage "val": history = everything before t_val, targets = new items in [t_val, t_test).
    Eval stage "test": history = everything before t_test, targets = new items in [t_test, end].
  * Every feature for a stage is computed as of that stage's cutoff, so nothing observed after the
    predicted interactions can leak in. Items already in a user's history are excluded from both
    ranking and targets.
Result groups: warm users, held-out users, cold users (<= COLD_USER_MAX prior interactions),
and cold items (targets that never appear in the training interactions).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ds_dir

COLD_USER_MAX = 2


@dataclass
class EvalSet:
    stage: str
    cutoff: int
    users: np.ndarray  # (R,) user ids
    hist_ptr: np.ndarray  # CSR over chronological history items
    hist_items: np.ndarray
    hist_ts: np.ndarray
    tgt_ptr: np.ndarray  # CSR over distinct target items
    tgt_items: np.ndarray
    heldout: np.ndarray  # (R,) bool
    cold_item: np.ndarray = field(default=None)  # (n_items,) bool, filled by the bundle
    avail: np.ndarray = field(default=None)  # (n_items,) bool: item existed (had any interaction) before cutoff
    n_unavailable_targets: int = 0  # targets dropped because the item launched after the cutoff

    def __len__(self) -> int:
        return len(self.users)

    def hist(self, r: int) -> np.ndarray:
        return self.hist_items[self.hist_ptr[r] : self.hist_ptr[r + 1]]

    def hist_times(self, r: int) -> np.ndarray:
        return self.hist_ts[self.hist_ptr[r] : self.hist_ptr[r + 1]]

    def targets(self, r: int) -> np.ndarray:
        return self.tgt_items[self.tgt_ptr[r] : self.tgt_ptr[r + 1]]

    @property
    def hist_len(self) -> np.ndarray:
        return np.diff(self.hist_ptr)

    def subset(self, idx: np.ndarray) -> "EvalSet":
        idx = np.asarray(idx)
        hs = [self.hist(r) for r in idx]
        hts = [self.hist_times(r) for r in idx]
        ts = [self.targets(r) for r in idx]
        return EvalSet(
            self.stage,
            self.cutoff,
            self.users[idx],
            _ptr(hs),
            _cat(hs),
            _cat(hts),
            _ptr(ts),
            _cat(ts),
            self.heldout[idx],
            self.cold_item,
            self.avail,
        )

    def groups(self) -> dict[str, np.ndarray]:
        """Boolean request masks per result group (the cold-item group is handled at metric time)."""
        cold_user = self.hist_len <= COLD_USER_MAX
        return {
            "all": np.ones(len(self), bool),
            "warm": ~cold_user & ~self.heldout,
            "heldout_users": self.heldout & ~cold_user,
            "cold_users": cold_user,
        }


def _ptr(chunks) -> np.ndarray:
    return np.concatenate([[0], np.cumsum([len(c) for c in chunks])]).astype(np.int64)


def _cat(chunks, dtype=np.int64) -> np.ndarray:
    return np.concatenate(chunks).astype(dtype) if len(chunks) else np.zeros(0, dtype)


class Bundle:
    def __init__(self, name: str, root: Path | None = None):
        self.name = name
        self.root = root or ds_dir(name)
        meta = json.loads((self.root / "split.json").read_text())
        self.t_val, self.t_test = int(meta["t_val"]), int(meta["t_test"])
        self.inter = pd.read_parquet(self.root / "interactions.parquet")
        self.items = pd.read_parquet(self.root / "items.parquet")
        self.users = pd.read_parquet(self.root / "users.parquet")
        self.n_users, self.n_items = len(self.users), len(self.items)
        self.heldout = self.users.sort_values("user").heldout.to_numpy()
        self._eval: dict[str, EvalSet] = {}

    # ---------- training data ----------
    @cached_property
    def train(self) -> pd.DataFrame:
        i = self.inter
        return i[(i.ts < self.t_val) & ~self.heldout[i.user.to_numpy()]].reset_index(drop=True)

    @cached_property
    def train_item_mask(self) -> np.ndarray:
        m = np.zeros(self.n_items, bool)
        m[self.train.item.unique()] = True
        return m

    def train_sequences(self) -> list[np.ndarray]:
        """Chronological item sequence per training user (users with >= 2 train interactions)."""
        t = self.train.sort_values(["user", "ts"], kind="stable")
        u = t.user.to_numpy()
        cuts = np.flatnonzero(np.diff(u)) + 1
        seqs = np.split(t.item.to_numpy(), cuts)
        return [s for s in seqs if len(s) >= 2]

    def item_counts(self, cutoff: int, window_s: int | None = None) -> np.ndarray:
        """Interaction counts per item in the global log strictly before `cutoff` (optionally a trailing window)."""
        i = self.inter
        m = i.ts < cutoff
        if window_s:
            m &= i.ts >= cutoff - window_s
        return np.bincount(i.item[m].to_numpy(), minlength=self.n_items).astype(np.float32)

    @cached_property
    def first_seen(self) -> np.ndarray:
        """Timestamp of each item's first interaction in the global log (its observable launch)."""
        return self.inter.groupby("item").ts.min().reindex(range(self.n_items)).to_numpy(np.int64)

    def available(self, cutoff: int) -> np.ndarray:
        """Items that existed before `cutoff`: the only catalogue a system running at that moment could show."""
        return self.first_seen < cutoff

    # ---------- evaluation ----------
    def eval_set(self, stage: str) -> EvalSet:
        if stage not in self._eval:
            cutoff, end = (self.t_val, self.t_test) if stage == "val" else (self.t_test, None)
            avail = self.available(cutoff)
            es = build_eval_set(self.inter, stage, cutoff, end, self.heldout, avail)
            es.cold_item = ~self.train_item_mask
            es.avail = avail
            self._eval[stage] = es
        return self._eval[stage]


def build_eval_set(inter: pd.DataFrame, stage: str, cutoff: int, end: int | None, heldout: np.ndarray,
                   avail: np.ndarray | None = None) -> EvalSet:
    """Targets are the new items a user interacts with in the window, restricted to items that existed before
    the cutoff (`avail`): a snapshot taken at the cutoff cannot recommend a product launched later. Those
    later launches are counted in `n_unavailable_targets` and evaluated by the online replay instead."""
    t = inter.sort_values(["user", "ts"], kind="stable")
    past = t[t.ts < cutoff]
    win = t[(t.ts >= cutoff) & ((t.ts < end) if end is not None else True)]
    past_by_user = {u: g for u, g in past.groupby("user", sort=False)}
    users, hs, hts, tg = [], [], [], []
    dropped = 0
    for u, g in win.groupby("user", sort=True):
        p = past_by_user.get(u)
        h = p.item.to_numpy() if p is not None else np.zeros(0, np.int64)
        seen = set(h.tolist())
        tgt = list(dict.fromkeys(x for x in g.item.tolist() if x not in seen))
        if avail is not None:
            ok = [x for x in tgt if avail[x]]
            dropped += len(tgt) - len(ok)
            tgt = ok
        if not tgt:
            continue
        users.append(u)
        hs.append(h)
        hts.append(p.ts.to_numpy() if p is not None else np.zeros(0, np.int64))
        tg.append(np.array(tgt))
    users = np.array(users, dtype=np.int64)
    es = EvalSet(stage, cutoff, users, _ptr(hs), _cat(hs), _cat(hts), _ptr(tg), _cat(tg), heldout[users])
    es.n_unavailable_targets = dropped
    return es


def prepare(
    name: str,
    ratings: pd.DataFrame,
    meta: pd.DataFrame,
    q_val: float,
    q_test: float,
    heldout_frac: float = 0.10,
    seed: int = 0,
    out: Path | None = None,
) -> dict:
    """ratings: uid, asin, rating, ts.  meta: asin, title, store, category, text, image_url, price."""
    out = out or ds_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    r = ratings.sort_values("ts", kind="stable").drop_duplicates(["uid", "asin"], keep="first")
    asins = np.sort(r.asin.unique())
    uids = np.sort(r.uid.unique())
    item_of = pd.Series(np.arange(len(asins)), index=asins)
    user_of = pd.Series(np.arange(len(uids)), index=uids)
    inter = pd.DataFrame(
        {
            "user": user_of.loc[r.uid].to_numpy(),
            "item": item_of.loc[r.asin].to_numpy(),
            "ts": r.ts.to_numpy().astype(np.int64),
            "rating": r.rating.to_numpy().astype(np.float32),
        }
    ).sort_values(["ts", "user"], kind="stable")
    items = pd.DataFrame({"item": np.arange(len(asins)), "asin": asins}).merge(meta, on="asin", how="left")
    items["title"] = items.title.fillna("")
    items["text"] = items.text.fillna(items.title)
    for c in ("store", "category"):
        items[c] = items[c].fillna("")
    rng = np.random.default_rng(seed)
    users = pd.DataFrame({"user": np.arange(len(uids)), "uid": uids, "heldout": rng.random(len(uids)) < heldout_frac})
    t_val, t_test = (int(x) for x in np.quantile(inter.ts.to_numpy(), [q_val, q_test]))
    inter.to_parquet(out / "interactions.parquet", index=False)
    items.to_parquet(out / "items.parquet", index=False)
    users.to_parquet(out / "users.parquet", index=False)
    info = {
        "dataset": name,
        "n_users": len(uids),
        "n_items": len(asins),
        "n_interactions": len(inter),
        "t_val": t_val,
        "t_test": t_test,
        "q_val": q_val,
        "q_test": q_test,
        "heldout_frac": heldout_frac,
        "seed": seed,
        "n_heldout_users": int(users.heldout.sum()),
        "items_with_image_url": int(items.image_url.notna().sum()),
    }
    (out / "split.json").write_text(json.dumps(info, indent=2))
    return info
