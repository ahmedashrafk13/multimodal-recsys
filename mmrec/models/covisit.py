"""Item-to-item co-visitation: "users who bought A next bought B", with time decay.

For every user's chronological purchases strictly before the cutoff, each pair (a, b) where b comes 1-3
steps after a adds weight  decay(ts_b) / gap  to C[a, b], and half that to C[b, a]. decay halves every
`half_life_days`, so recent co-purchases dominate: on a catalogue driven by new releases, last quarter's
patterns predict next quarter better than 2015's.

A user is scored by summing the rows of C for their last `max_hist` items, weighted 1/recency-rank.
It is a counting statistic over the log as of the cutoff (like popularity), so it is rebuilt per cutoff
and never sees an interaction at or after it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from ..data.bundle import EvalSet

DAY = 86400


class CoVisit:
    def __init__(self, n_items: int, *, window: int = 3, half_life_days: float = 90.0, max_hist: int = 10,
                 backward: float = 0.5):
        self.n_items, self.window, self.half_life, self.max_hist, self.backward = (
            n_items, window, half_life_days * DAY, max_hist, backward)
        self.C: sp.csr_matrix | None = None
        self.cutoff: int | None = None

    def fit(self, inter: pd.DataFrame, cutoff: int) -> CoVisit:
        past = inter[inter.ts < cutoff].sort_values(["user", "ts"], kind="stable")
        u, it, ts = past.user.to_numpy(), past.item.to_numpy(), past.ts.to_numpy()
        rows, cols, vals = [], [], []
        for gap in range(1, self.window + 1):
            same = u[gap:] == u[:-gap]
            a, b = it[:-gap][same], it[gap:][same]
            w = 0.5 ** ((cutoff - ts[gap:][same]) / self.half_life) / gap
            rows += [a, b]
            cols += [b, a]
            vals += [w, self.backward * w]
        n = self.n_items
        if rows:
            C = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        else:
            C = sp.csr_matrix((n, n))
        C.sum_duplicates()
        C.setdiag(0)
        C.eliminate_zeros()
        self.C, self.cutoff = C.tocsr(), cutoff
        return self

    def _hist_matrix(self, hists: list[np.ndarray]) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for r, h in enumerate(hists):
            h = np.asarray(h)[-self.max_hist :]
            if len(h):
                rows.append(np.full(len(h), r))
                cols.append(h)
                vals.append(1.0 / np.arange(len(h), 0, -1))
        if not rows:
            return sp.csr_matrix((len(hists), self.n_items))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(hists), self.n_items))

    def score_hists(self, hists: list[np.ndarray]) -> np.ndarray:
        """(len(hists), n_items) dense scores; 0 where an item never co-occurs with the history."""
        return np.asarray((self._hist_matrix(hists) @ self.C).todense(), dtype=np.float32)

    def scorer(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        assert es.cutoff == self.cutoff, "co-visitation must be fitted at the eval set's cutoff"
        return torch.from_numpy(self.score_hists([es.hist(r) for r in idx]))
