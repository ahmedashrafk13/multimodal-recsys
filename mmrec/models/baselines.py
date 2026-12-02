"""Classical baselines, scored with the same protocol as the neural models.

* Popularity: interaction counts in the global log as of the eval cutoff (optionally a trailing window).
* iALS (Hu, Koren & Volinsky 2008): implicit-feedback ALS with confidence 1 + alpha, solved with a
  batched, matrix-free conjugate-gradient step per row (the formulation used by `implicit`). Users are
  always folded in from their history at eval time, so held-out users get factors without retraining.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data.bundle import Bundle, EvalSet


class Popularity:
    def __init__(self, bundle: Bundle, window_days: int | None = None):
        self.b, self.window = bundle, window_days
        self._cache: dict[int, torch.Tensor] = {}

    def scores(self, cutoff: int) -> torch.Tensor:
        if cutoff not in self._cache:
            w = self.window * 86400 if self.window else None
            c = self.b.item_counts(cutoff, w)
            # tie-break by all-time count so a short window does not leave thousands of zeros unordered
            c = c + 1e-6 * self.b.item_counts(cutoff)
            self._cache[cutoff] = torch.as_tensor(c)
        return self._cache[cutoff]

    def scorer(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        return self.scores(es.cutoff).expand(len(idx), -1).clone()


def _cg_solve(
    rows: torch.Tensor, cols: torch.Tensor, n_rows: int, Y: torch.Tensor, X0: torch.Tensor,
    alpha: float, reg: float, steps: int = 3,
) -> torch.Tensor:
    """Solve (YᵀY + alpha Σ_{j∈N(r)} y_j y_jᵀ + reg I) x_r = (1 + alpha) Σ_{j∈N(r)} y_j for every row r.

    rows/cols are the nonzeros (row index, column index). Matrix-free: A·v costs O(nnz · d).
    """
    YtY = Y.T @ Y + reg * torch.eye(Y.shape[1], device=Y.device)

    def Av(V: torch.Tensor) -> torch.Tensor:
        out = V @ YtY
        s = (V[rows] * Y[cols]).sum(1, keepdim=True)
        out.index_add_(0, rows, alpha * s * Y[cols])
        return out

    b = torch.zeros(n_rows, Y.shape[1], device=Y.device)
    b.index_add_(0, rows, (1 + alpha) * Y[cols])
    X = X0.clone()
    r = b - Av(X)
    p = r.clone()
    rs = (r * r).sum(1, keepdim=True)
    for _ in range(steps):
        Ap = Av(p)
        a = rs / (p * Ap).sum(1, keepdim=True).clamp_min(1e-12)
        X += a * p
        r -= a * Ap
        rs_new = (r * r).sum(1, keepdim=True)
        p = r + (rs_new / rs.clamp_min(1e-12)) * p
        rs = rs_new
    return X


class ALS:
    def __init__(self, n_items: int, factors: int = 64, reg: float = 0.1, alpha: float = 20.0, iters: int = 15,
                 device: str | torch.device = "cpu", seed: int = 0):
        self.n_items, self.d, self.reg, self.alpha, self.iters = n_items, factors, reg, alpha, iters
        self.dev = torch.device(device)
        self.seed = seed
        self.Y: torch.Tensor | None = None

    def fit(self, users: np.ndarray, items: np.ndarray, n_users: int) -> "ALS":
        g = torch.Generator().manual_seed(self.seed)
        u = torch.tensor(users, device=self.dev)
        i = torch.tensor(items, device=self.dev)
        X = (torch.randn(n_users, self.d, generator=g) * 0.01).to(self.dev)
        Y = (torch.randn(self.n_items, self.d, generator=g) * 0.01).to(self.dev)
        for _ in range(self.iters):
            X = _cg_solve(u, i, n_users, Y, X, self.alpha, self.reg)
            Y = _cg_solve(i, u, self.n_items, X, Y, self.alpha, self.reg)
        self.Y = Y
        return self

    def fold_in(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        rows = np.concatenate([np.full(es.hist_len[r], j) for j, r in enumerate(idx)]) if len(idx) else np.zeros(0)
        cols = np.concatenate([es.hist(r) for r in idx]) if len(idx) else np.zeros(0)
        rows = torch.as_tensor(rows, dtype=torch.long, device=self.dev)
        cols = torch.as_tensor(cols, dtype=torch.long, device=self.dev)
        X0 = torch.zeros(len(idx), self.d, device=self.dev)
        return _cg_solve(rows, cols, len(idx), self.Y, X0, self.alpha, self.reg, steps=8)

    def scorer(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        return self.fold_in(es, idx) @ self.Y.T
