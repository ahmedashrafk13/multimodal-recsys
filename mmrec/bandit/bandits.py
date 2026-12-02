"""Stage 4: exploration with contextual bandits, a click simulator, and off-policy evaluation.

Setting: each request shows ONE item in a featured slot, chosen among the re-ranker's top-N candidates
(arm 0 = the ranker's top-1). A policy "explores" whenever it shows anything other than arm 0.

Simulator (ground truth, hidden from every policy):
    p(click | r, a) = p_rel · 1[a ∈ user r's real test-window items]  +  p_noise · appeal(a)
appeal(a) ∈ [0, 1] is the item's popularity percentile *inside the test window* — a trend the ranker,
trained on the earlier window, can only partly anticipate. Because p is known exactly, the true value of
any policy is computable, which is what lets us check the off-policy estimators against the truth.

Off-policy evaluation: logs come from a stochastic logging policy with recorded propensities; target
policies are judged with IPS, self-normalised IPS, the direct method (reward model) and doubly robust.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Contexts:
    X: np.ndarray  # (R, N, d) arm features, arms ordered by ranker score (arm 0 = top-1)
    p: np.ndarray  # (R, N) true click probabilities (simulator only)
    items: np.ndarray  # (R, N) item ids

    @property
    def R(self):
        return self.X.shape[0]

    @property
    def N(self):
        return self.X.shape[1]

    def take(self, idx) -> "Contexts":
        return Contexts(self.X[idx], self.p[idx], self.items[idx])


def build_contexts(feat: np.ndarray, scores: np.ndarray, items: np.ndarray, future: list[set], appeal: np.ndarray,
                   p_rel: float = 0.5, p_noise: float = 0.05) -> Contexts:
    """feat: (R, N, f) standardised ranker features for the ranker's top-N; scores: (R, N) ranker scores."""
    R, N, _ = feat.shape
    rank = np.broadcast_to(1.0 / np.arange(1, N + 1), (R, N))[..., None]
    z = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-6)
    X = np.concatenate([np.ones((R, N, 1)), z[..., None], rank, feat], -1).astype(np.float32)
    rel = np.array([[it in f for it in row] for row, f in zip(items, future)], np.float32)
    p = p_rel * rel + p_noise * appeal[items]
    return Contexts(X, np.clip(p, 0, 1).astype(np.float32), items)


# ---------------------------------------------------------------- policies
class Policy:
    name = "policy"
    learns = False

    def probs(self, X: np.ndarray) -> np.ndarray:  # X: (N, d) -> (N,) distribution over arms
        raise NotImplementedError

    def update(self, x: np.ndarray, r: float) -> None:
        pass


class Greedy(Policy):
    name = "greedy (no exploration)"

    def probs(self, X):
        p = np.zeros(len(X))
        p[0] = 1.0
        return p


class EpsGreedyRanker(Policy):
    """Top-1 with probability 1-eps, otherwise a uniform pick among arms 1..N-1."""

    def __init__(self, eps: float):
        self.eps, self.name = eps, f"eps-greedy ranker (eps={eps})"

    def probs(self, X):
        N = len(X)
        p = np.full(N, self.eps / (N - 1))
        p[0] = 1 - self.eps
        return p


class SoftmaxRanker(Policy):
    """Stochastic logging policy: P(arm k) ∝ exp(-k / temperature); full support, known propensities."""

    def __init__(self, temperature: float = 3.0):
        self.t, self.name = temperature, f"softmax ranker (T={temperature})"

    def probs(self, X):
        w = np.exp(-np.arange(len(X)) / self.t)
        return w / w.sum()


class LinearBandit(Policy):
    """Shared-parameter linear reward model θ = A⁻¹b over arm features.

    mode="ucb":  pick argmax θᵀx + α·sqrt(xᵀA⁻¹x)        (LinUCB, Li et al. 2010)
    mode="eps":  pick argmax θᵀx w.p. 1-eps, else uniform   (linear epsilon-greedy)
    Ties are broken toward the ranker's order. A fitted policy can be frozen (learns=False) for OPE.
    """

    learns = True

    def __init__(self, d: int, mode: str = "ucb", alpha: float = 0.5, eps: float = 0.1, lam: float = 1.0):
        self.mode, self.alpha, self.eps = mode, alpha, eps
        self.A_inv = np.eye(d) / lam
        self.b = np.zeros(d)
        self.name = f"LinUCB (alpha={alpha})" if mode == "ucb" else f"linear eps-greedy (eps={eps})"

    @property
    def theta(self):
        return self.A_inv @ self.b

    def scores(self, X):
        s = X @ self.theta
        if self.mode == "ucb" and self.alpha > 0:
            s = s + self.alpha * np.sqrt(np.einsum("nd,de,ne->n", X, self.A_inv, X).clip(0))
        return s - 1e-9 * np.arange(len(X))

    def probs(self, X):
        p = np.zeros(len(X))
        p[int(np.argmax(self.scores(X)))] = 1.0
        if self.mode == "eps":
            p = (1 - self.eps) * p + self.eps / len(X)
        return p

    def update(self, x, r):
        Ax = self.A_inv @ x  # Sherman–Morrison rank-1 update of A⁻¹
        self.A_inv -= np.outer(Ax, Ax) / (1 + x @ Ax)
        self.b += r * x

    def frozen(self) -> "LinearBandit":
        f = LinearBandit(len(self.b), self.mode, self.alpha, self.eps)
        f.A_inv, f.b, f.learns = self.A_inv.copy(), self.b.copy(), False
        f.name = self.name + " [frozen]"
        return f


# ---------------------------------------------------------------- simulated A/B test
def run_policy(policy: Policy, ctx: Contexts, order: np.ndarray, rng: np.random.Generator) -> dict:
    shown, clicks, exp_r, explored = [], [], [], []
    for r in order:
        pr = policy.probs(ctx.X[r])
        a = int(rng.choice(ctx.N, p=pr))
        c = float(rng.random() < ctx.p[r, a])
        if policy.learns:
            policy.update(ctx.X[r, a].astype(np.float64), c)
        shown.append(ctx.items[r, a])
        clicks.append(c)
        exp_r.append(ctx.p[r, a])
        explored.append(a != 0)
    return {"ctr": float(np.mean(clicks)), "expected_ctr": float(np.mean(exp_r)),
            "explore_rate": float(np.mean(explored)), "unique_items_shown": int(len(set(shown))),
            "impressions": len(order)}


def ab_test(make_policies, ctx: Contexts, passes: int = 3, seeds=range(5)) -> dict:
    """Users are hash-assigned to one bucket per policy; each bucket's traffic visits `passes` times."""
    out: dict[str, list] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pols = make_policies()
        bucket = rng.integers(0, len(pols), ctx.R)
        for b, pol in enumerate(pols):
            users = np.flatnonzero(bucket == b)
            order = np.concatenate([rng.permutation(users) for _ in range(passes)])
            out.setdefault(pol.name, []).append(run_policy(pol, ctx, order, rng))
    summary = {}
    for name, runs in out.items():
        summary[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        for k in ("ctr", "expected_ctr"):
            v = np.array([r[k] for r in runs])
            summary[name][k + "_ci95"] = float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return summary


# ---------------------------------------------------------------- off-policy evaluation
def log_data(logger: Policy, ctx: Contexts, rng: np.random.Generator) -> dict:
    a = np.zeros(ctx.R, np.int64)
    prop = np.zeros(ctx.R)
    for r in range(ctx.R):
        pr = logger.probs(ctx.X[r])
        a[r] = rng.choice(ctx.N, p=pr)
        prop[r] = pr[a[r]]
    rew = (rng.random(ctx.R) < ctx.p[np.arange(ctx.R), a]).astype(np.float64)
    return {"a": a, "prop": prop, "r": rew}


def fit_reward_model(ctx: Contexts, logs: dict, lam: float = 1.0) -> np.ndarray:
    """Ridge regression r ≈ wᵀx on the logged (context, action) pairs — the DM/DR reward model."""
    x = ctx.X[np.arange(ctx.R), logs["a"]].astype(np.float64)
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ logs["r"])


def true_value(policy: Policy, ctx: Contexts) -> float:
    return float(np.mean([policy.probs(ctx.X[r]) @ ctx.p[r] for r in range(ctx.R)]))


def ope(policy: Policy, ctx: Contexts, logs: dict, w_reward: np.ndarray) -> dict[str, float]:
    R = ctx.R
    pi = np.stack([policy.probs(ctx.X[r]) for r in range(R)])  # (R, N)
    a, prop, rew = logs["a"], logs["prop"], logs["r"]
    w = pi[np.arange(R), a] / prop
    qhat = ctx.X.astype(np.float64) @ w_reward  # (R, N) model-predicted reward per arm
    dm = (pi * qhat).sum(1)
    q_a = qhat[np.arange(R), a]
    return {
        "IPS": float(np.mean(w * rew)),
        "SNIPS": float(np.sum(w * rew) / max(np.sum(w), 1e-12)),
        "DM": float(np.mean(dm)),
        "DR": float(np.mean(dm + w * (rew - q_a))),
        "max_weight": float(w.max()),
        "ess": float(w.sum() ** 2 / max((w**2).sum(), 1e-12)),
    }
