"""Two-tower neural retrieval with multimodal item features.

Item tower : [ID embedding (dropped for items unseen in training) ‖ proj(text) ‖ proj(image)] -> MLP -> unit vector
User tower : its *own* per-item encoder over the last L history items -> attention pooling + mean + last item
             -> MLP -> unit vector. Users are a function of their history, so held-out users need no retraining.
Score      : <u, v> / tau.  The item vectors go into a FAISS index for serving.

Training is sampled softmax: in-batch negatives with logQ correction (Yi et al. 2019) plus `n_extra` extra
negatives per example that are either uniform random or hard negatives mined from the current model's FAISS
neighbours (ranks [hard_lo, hard_hi), positive excluded), refreshed every epoch.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import index as faiss_index
from ..data.bundle import EvalSet


class ItemEncoder(nn.Module):
    def __init__(self, n_items: int, content_dims: list[int], d_id: int, d_out: int, use_id: bool, dropout: float):
        super().__init__()
        self.use_id = use_id
        self.id_emb = nn.Embedding(n_items, d_id) if use_id else None
        if use_id:
            nn.init.normal_(self.id_emb.weight, std=0.05)
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(c, d_id), nn.LayerNorm(d_id)) for c in content_dims)
        n_in = d_id * (int(use_id) + len(content_dims))
        self.mlp = nn.Sequential(nn.Linear(n_in, 2 * d_out), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * d_out, d_out))

    def forward(self, ids: torch.Tensor, feats: list[torch.Tensor], id_keep: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.use_id:
            parts.append(self.id_emb(ids) * id_keep[..., None])
        parts += [p(f[ids]) for p, f in zip(self.proj, feats)]
        return self.mlp(torch.cat(parts, -1))


class TwoTower(nn.Module):
    def __init__(self, n_items: int, content: dict[str, np.ndarray], train_item_mask: np.ndarray, *, d: int = 64,
                 d_id: int = 64, max_len: int = 50, use_id: bool = True, id_dropout: float = 0.1,
                 dropout: float = 0.1, tau: float = 0.05):
        super().__init__()
        self.n_items, self.max_len, self.tau, self.id_dropout = n_items, max_len, tau, id_dropout
        self.content_names = list(content)
        for k, v in content.items():
            self.register_buffer(f"feat_{k}", torch.as_tensor(v, dtype=torch.float32), persistent=False)
        self.register_buffer("seen", torch.as_tensor(train_item_mask), persistent=False)
        dims = [v.shape[1] for v in content.values()]
        self.item_enc = ItemEncoder(n_items, dims, d_id, d, use_id, dropout)
        self.hist_enc = ItemEncoder(n_items, dims, d_id, d, use_id, dropout)  # user tower's own parameters
        self.pos = nn.Embedding(max_len, d)
        self.att_q = nn.Parameter(torch.randn(d) * 0.05)
        self.empty = nn.Parameter(torch.zeros(d))
        self.user_mlp = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    @property
    def feats(self) -> list[torch.Tensor]:
        return [getattr(self, f"feat_{k}") for k in self.content_names]

    def _keep(self, ids: torch.Tensor) -> torch.Tensor:
        keep = self.seen[ids].float()
        if self.training and self.id_dropout > 0:
            keep = keep * (torch.rand_like(keep) >= self.id_dropout).float()
        return keep

    def items(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_enc(ids, self.feats, self._keep(ids)), dim=-1)

    def users(self, hist: torch.Tensor) -> torch.Tensor:
        """hist: (B, L) item ids left-padded with -1."""
        valid = hist >= 0
        ids = hist.clamp_min(0)
        h = self.hist_enc(ids, self.feats, self._keep(ids)) + self.pos(torch.arange(hist.shape[1], device=hist.device))
        m = valid.float()[..., None]
        n = m.sum(1)
        mean = (h * m).sum(1) / n.clamp_min(1)
        a = (h @ self.att_q).masked_fill(~valid, float("-inf"))
        a = torch.where(valid.any(1, keepdim=True), a, torch.zeros_like(a)).softmax(1)
        att = (a[..., None] * h * m).sum(1)
        last = h[:, -1] * m[:, -1]
        u = self.user_mlp(torch.cat([mean, att, last], -1))
        u = torch.where(n > 0, u, self.empty.expand_as(u))
        return F.normalize(u, dim=-1)

    @torch.no_grad()
    def all_items(self, batch: int = 8192) -> torch.Tensor:
        dev = self.att_q.device
        return torch.cat([self.items(torch.arange(s, min(s + batch, self.n_items), device=dev))
                          for s in range(0, self.n_items, batch)])

    def pad_hist(self, hists: list[np.ndarray]) -> torch.Tensor:
        x = np.full((len(hists), self.max_len), -1, np.int64)
        for j, h in enumerate(hists):
            h = h[-self.max_len :]
            if len(h):
                x[j, -len(h) :] = h
        return torch.as_tensor(x, device=self.att_q.device)

    @torch.no_grad()
    def user_vectors(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        return self.users(self.pad_hist([es.hist(r) for r in idx]))

    def scorer(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        if getattr(self, "_V", None) is None:
            self._V = self.all_items()
        return self.user_vectors(es, idx) @ self._V.T

    def invalidate(self):
        self._V = None


# ---------------- training ----------------
def make_pairs(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(sequence index, target position) for every next-item prediction inside the training sequences."""
    si = np.concatenate([np.full(len(s) - 1, j) for j, s in enumerate(seqs)])
    pos = np.concatenate([np.arange(1, len(s)) for s in seqs])
    return si, pos


def mine_hard(model: TwoTower, seqs, si, pos, n_extra: int, lo: int, hi: int, rng, batch: int = 4096,
              random_frac: float = 0.5) -> np.ndarray:
    """For each training pair pick negatives among the current model's top-[lo, hi) items.

    False-negative control: the nearest `lo` neighbours are skipped (on a small catalogue they are mostly
    items the user would also buy), any item from the user's own sequence is replaced, and `random_frac`
    of the negatives stay uniformly random so the model still sees the easy part of the distribution."""
    model.eval()
    V = model.all_items().cpu().numpy()
    hi = min(hi, len(V))
    lo = min(lo, hi - 1)
    idx = faiss_index.build_index(V, "flat")
    out = np.zeros((len(si), n_extra), np.int64)
    with torch.no_grad():
        for s in range(0, len(si), batch):
            sl = slice(s, s + batch)
            U = model.users(model.pad_hist([seqs[a][:b] for a, b in zip(si[sl], pos[sl])])).cpu().numpy()
            _, nn_ids = faiss_index.search(idx, U, hi)
            cand = nn_ids[:, lo:hi]
            tgt = np.array([seqs[a][b] for a, b in zip(si[sl], pos[sl])])
            pick = rng.integers(0, hi - lo, size=(len(cand), n_extra))
            neg = np.take_along_axis(cand, pick, 1)
            n_rand = int(round(random_frac * n_extra))
            if n_rand:
                neg[:, n_extra - n_rand :] = rng.integers(0, model.n_items, (len(neg), n_rand))
            own = np.array([np.isin(row, seqs[a]) for row, a in zip(neg, si[sl])])
            clash = (neg == tgt[:, None]) | own | (neg < 0)
            neg[clash] = rng.integers(0, model.n_items, clash.sum())
            out[sl] = neg
    model.train()
    return out


def train_two_tower(
    model: TwoTower,
    seqs: list[np.ndarray],
    item_freq: np.ndarray,
    val: EvalSet,
    quick_metric,
    *,
    negatives: str = "random",  # "random" | "hard" | "none"
    n_extra: int = 8,
    hard_lo: int = 20,
    hard_hi: int = 300,
    hard_warmup: int = 1,
    epochs: int = 30,
    batch: int = 1024,
    lr: float = 2e-3,
    wd: float = 1e-5,
    max_pairs_per_epoch: int = 2_000_000,
    patience: int = 3,
    seed: int = 0,
    max_minutes: float | None = None,
    ckpt=None,
    log=print,
) -> dict:
    """ckpt: optional path; training state is saved there every epoch and resumed from it if it exists."""
    from ..train import load_ckpt, save_ckpt

    dev = model.att_q.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    si_all, pos_all = make_pairs(seqs)
    logq = torch.as_tensor(np.log(np.maximum(item_freq, 1) / max(item_freq.sum(), 1)), dtype=torch.float32, device=dev)
    best, best_state, bad, hist, start, spent = -1.0, None, 0, [], 1, 0.0
    st = load_ckpt(ckpt, model, opt)
    if st:
        best, best_state, bad, hist, start, spent = (st["best"], st["best_state"], st["bad"], st["hist"],
                                                     st["epoch"] + 1, st["spent"])
        rng.bit_generator.state = st["rng"]
        log(f"  resumed from epoch {st['epoch']} (best val ndcg@10 {best:.4f})")
        if st.get("finished"):
            start = epochs + 1
    t0 = time.time() - spent
    for ep in range(start, epochs + 1):
        sel = rng.permutation(len(si_all))[:max_pairs_per_epoch]
        si, pos = si_all[sel], pos_all[sel]
        use_hard = negatives == "hard" and ep > hard_warmup
        hard = mine_hard(model, seqs, si, pos, n_extra, hard_lo, hard_hi, rng) if use_hard else None
        model.train()
        tot, nb = 0.0, 0
        for s in range(0, len(si), batch):
            sl = slice(s, s + batch)
            H = model.pad_hist([seqs[a][max(0, b - model.max_len) : b] for a, b in zip(si[sl], pos[sl])])
            tgt = torch.as_tensor(np.array([seqs[a][b] for a, b in zip(si[sl], pos[sl])]), device=dev)
            u = model.users(H)
            v = model.items(tgt)
            logits = (u @ v.T) / model.tau - logq[tgt][None, :]
            same = tgt[None, :] == tgt[:, None]
            logits = logits.masked_fill(same & ~torch.eye(len(tgt), dtype=torch.bool, device=dev), float("-inf"))
            if negatives != "none" and n_extra > 0:
                if hard is not None:
                    neg = torch.as_tensor(hard[sl], device=dev)
                else:
                    neg = torch.randint(0, model.n_items, (len(tgt), n_extra), device=dev)
                vn = model.items(neg)  # (B, n_extra, d)
                ln = torch.einsum("bd,bkd->bk", u, vn) / model.tau
                ln = ln.masked_fill(neg == tgt[:, None], float("-inf"))
                logits = torch.cat([logits, ln], 1)
            loss = F.cross_entropy(logits, torch.arange(len(tgt), device=dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        model.eval()
        model.invalidate()
        v = quick_metric(model.scorer, val, model.n_items)
        hist.append({"epoch": ep, "loss": tot / nb, "val_ndcg@10": v, "hard": use_hard})
        tag = " [hard]" if use_hard else ""
        log(f"  ep {ep:3d} loss {tot / nb:.4f} val ndcg@10 {v:.4f}{tag} ({time.time() - t0:.0f}s)")
        if v > best:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        stop = bad >= patience or bool(max_minutes and (time.time() - t0) / 60 > max_minutes)
        save_ckpt(ckpt, model, opt, epoch=ep, best=best, best_state=best_state, bad=bad, hist=hist,
                  spent=time.time() - t0, rng=rng.bit_generator.state, finished=stop or ep == epochs)
        if stop:
            log("  early stop" if bad >= patience else "  time budget reached")
            break
    model.load_state_dict(best_state, strict=False)
    model.eval()
    model.invalidate()
    return {"best_val_ndcg@10": best, "history": hist, "train_seconds": time.time() - t0}
