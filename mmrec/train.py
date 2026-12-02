"""Training loops with early stopping on validation NDCG@10 (validation = the t_val..t_test window)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .data.bundle import Bundle, EvalSet
from .eval.evaluate import topk_from_scorer
from .eval.metrics import accuracy, hit_matrix
from .models.sequential import SeqRec, bert4rec_batch, sasrec_batch


def quick_metric(scorer, es: EvalSet, n_items: int, k: int = 10) -> float:
    top = topk_from_scorer(scorer, es, n_items, K=k)
    return accuracy(hit_matrix(top, es.tgt_ptr, es.tgt_items), np.diff(es.tgt_ptr), ks=(k,))[f"ndcg@{k}"]


def val_subset(bundle: Bundle, n: int = 4000, seed: int = 0) -> EvalSet:
    """Validation requests from non-held-out users only: held-out users stay unseen until the test."""
    es = bundle.eval_set("val")
    idx = np.flatnonzero(~es.heldout)
    rng = np.random.default_rng(seed)
    if len(idx) > n:
        idx = np.sort(rng.choice(idx, n, replace=False))
    return es.subset(idx)


def save_ckpt(path, model, opt, **state) -> None:
    """Atomic per-epoch training checkpoint (write to .tmp, then rename) so a kill mid-save cannot corrupt it."""
    if not path:
        return
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), **state}, tmp)
    tmp.replace(path)


def load_ckpt(path, model, opt) -> dict | None:
    from pathlib import Path

    if not path or not Path(path).exists():
        return None
    st = torch.load(path, map_location=next(model.parameters()).device, weights_only=False)
    model.load_state_dict(st.pop("model"), strict=False)
    opt.load_state_dict(st.pop("opt"))
    return st


def _crop(s: np.ndarray, L: int, rng: np.random.Generator) -> np.ndarray:
    if len(s) <= L or rng.random() < 0.5:
        return s[-L:]
    start = rng.integers(0, len(s) - L + 1)
    return s[start : start + L]


def train_sequential(
    model: SeqRec,
    seqs: list[np.ndarray],
    val: EvalSet,
    *,
    loss: str = "ce",
    epochs: int = 200,
    batch: int = 256,
    lr: float = 1e-3,
    wd: float = 0.0,
    patience: int = 5,
    eval_every: int = 2,
    seed: int = 0,
    max_minutes: float | None = None,
    ckpt=None,
    log=print,
) -> dict:
    """ckpt: optional path; training state is saved there every epoch and resumed from it if it exists."""
    dev = model.item_emb.weight.device
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bert = not model.causal
    L = model.max_len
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
        model.train()
        perm = rng.permutation(len(seqs))
        tot = 0.0
        for s in range(0, len(perm), batch):
            chunk = [_crop(seqs[i], L if bert else L + 1, rng) for i in perm[s : s + batch]]
            if bert:
                x, y = bert4rec_batch(chunk, L, model.mask_id, rng)
            else:
                x, y = sasrec_batch(chunk, L)
            x, y = torch.as_tensor(x, device=dev), torch.as_tensor(y, device=dev)
            h = model.encode(x)
            m = y > 0
            lo = model.loss(h[m], y[m], loss)
            opt.zero_grad(set_to_none=True)
            lo.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += lo.item()
        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            v = quick_metric(model.scorer, val, model.n_items)
            hist.append({"epoch": ep, "loss": tot / max(1, len(perm) // batch), "val_ndcg@10": v})
            log(f"  ep {ep:3d} loss {hist[-1]['loss']:.4f} val ndcg@10 {v:.4f} ({time.time() - t0:.0f}s)")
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
    model.load_state_dict(best_state)
    model.eval()
    return {"best_val_ndcg@10": best, "history": hist, "train_seconds": time.time() - t0}
