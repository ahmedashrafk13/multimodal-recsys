"""SASRec (Kang & McAuley 2018) and BERT4Rec (Sun et al. 2019), implemented from the attention block up.

Item ids are shifted by +1 so 0 is padding; BERT4Rec additionally uses n_items + 1 as the [MASK] token.
Sequences are left-padded to `max_len`, so the last position always holds the most recent item.

Losses:
  ce          full softmax over the catalog (on non-pad positions only)
  sampled_ce  softmax over the positive + `n_neg` shared uniformly sampled negatives
  bce         original SASRec: one sampled negative per position, binary cross-entropy
  bpr         one sampled negative per position, -log σ(s⁺ - s⁻)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.bundle import EvalSet


class SelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)  # (B, h, L, L)
        att = att.masked_fill(~allowed[:, None], float("-inf"))
        att = self.drop(att.softmax(-1))
        y = (att @ v).transpose(1, 2).reshape(B, L, d)
        return self.out(y)


class Block(nn.Module):
    """Pre-LN Transformer encoder block: x + Attn(LN(x)), x + FFN(LN(x))."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SelfAttention(d, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, allowed):
        x = x + self.drop(self.attn(self.ln1(x), allowed))
        return x + self.drop(self.ffn(self.ln2(x)))


class SeqRec(nn.Module):
    def __init__(self, n_items: int, max_len: int = 50, d: int = 64, layers: int = 2, heads: int = 2,
                 dropout: float = 0.2, causal: bool = True):
        super().__init__()
        self.n_items, self.max_len, self.causal = n_items, max_len, causal
        self.mask_id = n_items + 1
        self.item_emb = nn.Embedding(n_items + 2, d, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.out_bias = nn.Parameter(torch.zeros(n_items + 2))
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        B, L = seq.shape
        valid = seq > 0
        allowed = valid[:, None, :].expand(B, L, L)
        if self.causal:
            allowed = allowed & torch.ones(L, L, dtype=torch.bool, device=seq.device).tril()
        allowed = allowed | torch.eye(L, dtype=torch.bool, device=seq.device)  # pads attend to self: no NaN rows
        pos = torch.arange(L, device=seq.device)
        x = self.item_emb(seq) * math.sqrt(self.item_emb.embedding_dim) + self.pos_emb(pos)
        x = self.drop(x) * valid[..., None]
        for b in self.blocks:
            x = b(x, allowed)
        return self.ln(x)

    def item_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.item_emb.weight[1 : self.n_items + 1], self.out_bias[1 : self.n_items + 1]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        W, b = self.item_weights()
        return h @ W.T + b

    # ---------- training ----------
    def loss(self, h: torch.Tensor, pos: torch.Tensor, kind: str = "ce", n_neg: int = 256) -> torch.Tensor:
        """h: (N, d) hidden states at supervised positions, pos: (N,) 1-based target ids."""
        tgt = pos - 1
        if kind == "ce":
            return F.cross_entropy(self.logits(h), tgt)
        W, b = self.item_weights()
        if kind == "sampled_ce":
            neg = torch.randint(0, self.n_items, (n_neg,), device=h.device)
            s_pos = (h * W[tgt]).sum(1) + b[tgt]
            s_neg = h @ W[neg].T + b[neg]
            s_neg = s_neg.masked_fill(neg[None] == tgt[:, None], float("-inf"))
            return F.cross_entropy(torch.cat([s_pos[:, None], s_neg], 1), torch.zeros_like(tgt))
        neg = torch.randint(0, self.n_items, tgt.shape, device=h.device)
        s_pos = (h * W[tgt]).sum(1) + b[tgt]
        s_neg = (h * W[neg]).sum(1) + b[neg]
        if kind == "bce":
            return F.softplus(-s_pos).mean() + F.softplus(s_neg).mean()
        if kind == "bpr":
            return F.softplus(-(s_pos - s_neg)).mean()
        raise ValueError(kind)

    # ---------- inference ----------
    def last_hidden(self, seq: torch.Tensor) -> torch.Tensor:
        return self.encode(seq)[:, -1]

    def infer_input(self, hist: np.ndarray) -> np.ndarray:
        """Left-padded model input for one history (BERT4Rec appends [MASK] at the end)."""
        ids = hist + 1
        if not self.causal:
            ids = np.append(ids[-(self.max_len - 1) :], self.mask_id)
        ids = ids[-self.max_len :]
        out = np.zeros(self.max_len, np.int64)
        if len(ids):
            out[-len(ids) :] = ids
        return out

    def scorer(self, es: EvalSet, idx: np.ndarray) -> torch.Tensor:
        dev = self.item_emb.weight.device
        x = torch.as_tensor(np.stack([self.infer_input(es.hist(r)) for r in idx]), device=dev)
        return self.logits(self.last_hidden(x))


# ---------- batch construction ----------
def sasrec_batch(seqs: list[np.ndarray], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Shift-by-one targets: input s[:-1], target s[1:], both last `max_len`, left-padded."""
    B = len(seqs)
    x = np.zeros((B, max_len), np.int64)
    y = np.zeros((B, max_len), np.int64)
    for j, s in enumerate(seqs):
        s = s[-(max_len + 1) :] + 1
        n = len(s) - 1
        x[j, -n:] = s[:-1]
        y[j, -n:] = s[1:]
    return x, y


def bert4rec_batch(seqs: list[np.ndarray], max_len: int, mask_id: int, rng: np.random.Generator,
                   p: float = 0.2, p_last: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Cloze task: mask a fraction p of positions (at least one) and predict them. With probability p_last
    only the final item is masked, which matches the inference-time input exactly."""
    B = len(seqs)
    x = np.zeros((B, max_len), np.int64)
    y = np.zeros((B, max_len), np.int64)
    for j, s in enumerate(seqs):
        s = s[-max_len:] + 1
        n = len(s)
        x[j, -n:] = s
        if rng.random() < p_last:
            m = np.zeros(n, bool)
            m[-1] = True
        else:
            m = rng.random(n) < p
            if not m.any():
                m[rng.integers(n)] = True
        pos = np.flatnonzero(m) + (max_len - n)
        y[j, pos] = x[j, pos]
        x[j, pos] = mask_id
    return x, y
