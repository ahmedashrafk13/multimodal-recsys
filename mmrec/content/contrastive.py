"""Image–text contrastive training and product-search evaluation (CNN vs ViT).

Every variant has the *same* text side (frozen MiniLM embedding -> MLP head) and the *same* symmetric InfoNCE
loss, temperature schedule, epochs and item split; only the image side changes:
  resnet_frozen    ImageNet ResNet-50 pooled features (frozen) -> MLP head
  resnet_finetune  ResNet-50 with layer4 unfrozen + MLP head, trained end-to-end (the CNN image encoder)
  clip_frozen      CLIP ViT-B/32 image embedding (frozen) -> MLP head
  clip_zeroshot    CLIP image tower vs CLIP's own text tower, no training (reference point)
The content split is over items (90/10) and uses catalog content only, never interactions.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .encoders import ItemImages, resnet50_trunk, resnet_transform


def head(i: int, d: int) -> nn.Module:
    return nn.Sequential(nn.Linear(i, 512), nn.GELU(), nn.Linear(512, d))


class DualHeads(nn.Module):
    def __init__(self, img_dim: int, txt_dim: int = 384, d: int = 256):
        super().__init__()
        self.img, self.txt = head(img_dim, d), head(txt_dim, d)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, fi, ft):
        return F.normalize(self.img(fi), dim=-1), F.normalize(self.txt(ft), dim=-1)


def info_nce(zi: torch.Tensor, zt: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    logits = logit_scale.clamp(max=math.log(100)).exp() * zi @ zt.T
    y = torch.arange(len(zi), device=zi.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def retrieval_metrics(q: np.ndarray, g: np.ndarray) -> dict[str, float]:
    """Query j's correct gallery entry is j. Both inputs L2-normalised."""
    sim = q @ g.T
    rank = (sim > sim[np.arange(len(q)), np.arange(len(q))][:, None]).sum(1) + 1
    return {
        "R@1": float((rank <= 1).mean()),
        "R@5": float((rank <= 5).mean()),
        "R@10": float((rank <= 10).mean()),
        "MRR": float((1 / rank).mean()),
        "median_rank": float(np.median(rank)),
    }


def search_eval(img_emb: np.ndarray, txt_emb: np.ndarray, idx: np.ndarray) -> dict:
    i, t = img_emb[idx], txt_emb[idx]
    return {"text_to_image": retrieval_metrics(t, i), "image_to_text": retrieval_metrics(i, t), "gallery": len(idx)}


def train_heads(img_feat, txt_feat, tr, va, *, epochs=30, batch=512, lr=1e-3, wd=0.05, d=256, seed=0,
                device="cpu", log=print) -> tuple[DualHeads, dict]:
    torch.manual_seed(seed)
    m = DualHeads(img_feat.shape[1], txt_feat.shape[1], d).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Fi, Ft = torch.as_tensor(img_feat, device=device), torch.as_tensor(txt_feat, device=device)
    rng = np.random.default_rng(seed)
    best, best_state = -1, None
    for _ep in range(epochs):
        m.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm) - batch + 1, batch):
            b = torch.as_tensor(perm[s : s + batch], device=device)
            loss = info_nce(*m(Fi[b], Ft[b]), m.logit_scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        zi, zt = embed_heads(m, img_feat[va], txt_feat[va], device)
        r = retrieval_metrics(zt, zi)["R@10"]
        if r > best:
            best, best_state = r, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    log(f"  heads best val t2i R@10 {best:.4f}")
    return m.eval(), {"best_val_t2i_R@10": best}


@torch.no_grad()
def embed_heads(m: DualHeads, fi: np.ndarray, ft: np.ndarray, device="cpu") -> tuple[np.ndarray, np.ndarray]:
    m.eval()
    zi, zt = m(torch.as_tensor(fi, device=device), torch.as_tensor(ft, device=device))
    return zi.cpu().numpy(), zt.cpu().numpy()


class ResNetContrastive(nn.Module):
    """ResNet-50 trunk (stages 1-3 frozen, layer4 trainable) + DualHeads."""

    def __init__(self, txt_dim=384, d=256, device="cpu"):
        super().__init__()
        self.trunk = resnet50_trunk(device)
        for n, p in self.trunk.named_parameters():
            p.requires_grad = n.startswith("layer4")
        self.heads = DualHeads(2048, txt_dim, d)

    def train(self, mode: bool = True):
        super().train(mode)
        for n, mod in self.trunk.named_children():  # keep frozen BN statistics frozen
            if n != "layer4":
                mod.eval()
        return self

    def image(self, x):
        return F.normalize(self.heads.img(self.trunk(x)), dim=-1)

    def text(self, t):
        return F.normalize(self.heads.txt(t), dim=-1)


def train_resnet_contrastive(img_dir: Path, txt_feat: np.ndarray, tr: np.ndarray, va: np.ndarray, *, epochs=6,
                             batch=96, lr_head=1e-3, lr_trunk=1e-4, seed=0, device="cpu", workers=4,
                             max_minutes=None, log=print) -> tuple[ResNetContrastive, dict]:
    torch.manual_seed(seed)
    m = ResNetContrastive(txt_feat.shape[1], device=device).to(device)
    opt = torch.optim.AdamW(
        [{"params": m.heads.parameters(), "lr": lr_head},
         {"params": [p for p in m.trunk.parameters() if p.requires_grad], "lr": lr_trunk}],
        weight_decay=0.05,
    )
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_head, lr_trunk], total_steps=max(steps, 1), pct_start=0.1)
    T = torch.as_tensor(txt_feat, device=device)
    dl = DataLoader(ItemImages(tr, img_dir, resnet_transform(train=True)), batch_size=batch, shuffle=True,
                    num_workers=workers, drop_last=True, persistent_workers=workers > 0)
    scaler = torch.amp.GradScaler(enabled=str(device).startswith("cuda"))
    best, best_state, t0, hist = -1, None, time.time(), []
    for ep in range(epochs):
        m.train()
        for x, ids, _ok in dl:
            x, ids = x.to(device, non_blocking=True), ids.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
                loss = info_nce(m.image(x), m.text(T[ids]), m.heads.logit_scale)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        zi = encode_items_resnet(m, img_dir, va, device, workers=workers)
        zt = m.text(T[torch.as_tensor(va, device=device)]).detach().float().cpu().numpy()
        r = retrieval_metrics(zt, zi)["R@10"]
        hist.append({"epoch": ep + 1, "loss": float(loss), "val_t2i_R@10": r})
        log(f"  resnet ep {ep + 1} loss {float(loss):.3f} val t2i R@10 {r:.4f} ({time.time() - t0:.0f}s)")
        if r > best:
            best, best_state = r, copy.deepcopy(m.state_dict())
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            break
    m.load_state_dict(best_state)
    return m.eval(), {"best_val_t2i_R@10": best, "history": hist, "train_seconds": time.time() - t0}


@torch.no_grad()
def encode_items_resnet(m: ResNetContrastive, img_dir: Path, items: np.ndarray, device="cpu", batch=128,
                        workers=4) -> np.ndarray:
    m.eval()
    dl = DataLoader(ItemImages(items, img_dir, resnet_transform()), batch_size=batch, num_workers=workers)
    out = []
    for x, _, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
            out.append(m.image(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)
