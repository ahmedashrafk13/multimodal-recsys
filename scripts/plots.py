"""README figures, rendered in a light and a dark variant: docs/img/<name>-{light,dark}.png

    python scripts/plots.py [--dataset amazon_video_games]

Palette: the first three slots of a validated categorical palette (colour-blind safe on all pairs, in both
modes). Light-mode orange/aqua sit under 3:1 contrast on white, so every bar carries a direct value label.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIN_MONTH_N = 100  # replay months with fewer scored events are left off the chart
OUT = ROOT / "docs" / "img"
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  s1="#257de0", s2="#f47230", s3="#00b894"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#2a2f36",
                 s1="#338ced", s2="#e76624", s3="#00a888"),
}


def _report():
    spec = importlib.util.spec_from_file_location("report", ROOT / "scripts" / "report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _style(ax, t):
    ax.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=10)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(t, w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    plt.rcParams["font.family"] = "DejaVu Sans"
    _style(ax, t)
    return fig, ax


def _title(fig, ax, t, title, sub):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=t["text"], pad=24)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=t["muted"], va="bottom")


def _save(fig, name, mode):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{mode}.png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def progression(rep, d, mode):
    t = THEMES[mode]
    M = d["models"]
    groups = {"Popularity (all-time)": "classical", "iALS (128 factors)": "classical",
              "Co-visitation (item-to-item)": "classical", "Popularity (last 30 days)": "classical",
              "Two-tower: ID + text": "neural", "BERT4Rec": "neural", "SASRec (full softmax CE)": "neural",
              "LightGBM re-ranker (all features)": "pipeline"}
    label = {"LightGBM re-ranker (all features)": "Full pipeline (LambdaMART re-ranker)",
             "Two-tower: ID + text": "Two-tower (ID + text)", "SASRec (full softmax CE)": "SASRec",
             "iALS (128 factors)": "iALS matrix factorisation", "Co-visitation (item-to-item)": "Co-visitation"}
    names = [n for n in groups if n in M]
    if not names:
        return
    vals = [[r["results"]["all"]["ndcg@10"] for r in rep.runs(M, n)] for n in names]
    mean = np.array([np.mean(v) for v in vals])
    sd = np.array([np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals])
    order = np.argsort(mean)
    color = {"classical": t["s3"], "neural": t["s1"], "pipeline": t["s2"]}
    fig, ax = _fig(t, 8.2, 0.42 * len(names) + 1.4)
    y = np.arange(len(names))
    for yi, i in zip(y, order):
        ax.barh(yi, mean[i], height=0.62, color=color[groups[names[i]]], zorder=2)
        if sd[i] > 0:
            ax.errorbar(mean[i], yi, xerr=sd[i], color=t["text"], elinewidth=1, capsize=3, zorder=3)
        ax.text(mean[i] + sd[i] + mean.max() * 0.012, yi, f"{mean[i]:.4f}", va="center", fontsize=9.5,
                color=t["text"])
    ax.set_yticks(y, [label.get(names[i], names[i]) for i in order], color=t["text"], fontsize=10)
    ax.set_xlim(0, mean.max() * 1.18)
    ax.set_xlabel("NDCG@10 on the test window (higher is better)", color=t["muted"], fontsize=9.5)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=color[k], label=v) for k, v in
                       (("classical", "Classical baseline"), ("neural", "Single neural model"),
                        ("pipeline", "Full pipeline"))], loc="lower right", frameon=False, fontsize=9,
              labelcolor=t["text"])
    n_seeds = max(len(v) for v in vals)
    _title(fig, ax, t, "Recent popularity beats every single model; the full pipeline edges past it",
           f"Amazon Video Games, {d['protocol']['test_requests']:,} test users"
           + (f"; mean ± sd over {n_seeds} training seeds" if n_seeds > 1 else "") if d.get("protocol") else "")
    _save(fig, "progression", mode)


def replay(rep, d, mode):
    t = THEMES[mode]
    rp = d.get("replay")
    if not rp:
        return
    fig, ax = _fig(t, 8.2, 3.8)
    ax.grid(axis="y", color=t["grid"], linewidth=0.8)
    ax.grid(axis="x", visible=False)
    series = [("streaming", "Full pipeline", "Full pipeline, streaming", t["s1"]),
              ("static", "Full pipeline", "Full pipeline, frozen at cutoff", t["s2"]),
              ("streaming", "Popularity (30-day, feature store)", "Recent popularity, streaming", t["s3"])]
    top = 0.0
    for m, sname, lbl, c in series:
        r = rp["modes"][m]["results"][sname]
        ys = np.array(r["hr@10_by_month"])
        # the 5-core data thins out at the end of the window: months with few scored events are noise, not signal
        keep = np.array(r.get("n_by_month", [MIN_MONTH_N] * len(ys))) >= MIN_MONTH_N
        x = np.arange(1, len(ys) + 1)[keep]
        ys = ys[keep]
        top = max(top, ys.max())
        ax.plot(x, ys, color=c, linewidth=2, marker="o", markersize=4, label=lbl, zorder=3)
        ax.text(x[-1] + 0.2, ys[-1], f"{ys[-1]:.3f}", color=t["text"], fontsize=9, va="center")
    ax.set_xlabel("Months after the cutoff", color=t["muted"], fontsize=9.5)
    ax.set_ylabel("HR@10 on the next purchase", color=t["muted"], fontsize=9.5)
    ax.set_ylim(0, top * 1.4)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=9, labelcolor=t["text"])
    shown = int(x[-1])
    _title(fig, ax, t, "A frozen model decays; the streaming system does not",
           f"Online replay of {rp['events']:,} post-cutoff events, scored at {rp['scored']:,} of them; "
           f"first {shown} months shown (later months have under {MIN_MONTH_N} scored events)")
    _save(fig, "replay", mode)


def encoders(rep, d, mode):
    t = THEMES[mode]
    s = d.get("search")
    if not s:
        return
    rows = [("clip_zeroshot", "CLIP ViT-B/32, zero-shot", "vit"), ("clip_frozen", "CLIP ViT + trained heads", "vit"),
            ("resnet_finetune", "ResNet-50, fine-tuned", "cnn"), ("resnet_frozen", "ResNet-50 + trained heads", "cnn")]
    rows = [r for r in rows if r[0] in s][::-1]
    fig, ax = _fig(t, 8.2, 0.5 * len(rows) + 1.3)
    color = {"vit": t["s1"], "cnn": t["s2"]}
    for yi, (k, _lbl, fam) in enumerate(rows):
        v = s[k]["text_to_image"]["R@10"]
        ax.barh(yi, v, height=0.62, color=color[fam], zorder=2)
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=9.5, color=t["text"])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=t["text"], fontsize=10)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Text→image Recall@10 on held-out products", color=t["muted"], fontsize=9.5)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=color["vit"], label="Vision Transformer"), Patch(color=color["cnn"], label="CNN")],
              loc="lower right", frameon=False, fontsize=9, labelcolor=t["text"])
    _title(fig, ax, t, "CLIP's ViT beats a fine-tuned ResNet for product search",
           f"Gallery of {s['split']['test']:,} products never seen in training")
    _save(fig, "encoders", mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="amazon_video_games")
    a = p.parse_args()
    rep = _report()
    res = ROOT / "results"
    d = rep.load(res, a.dataset)
    d["protocol"] = rep.protocol_stats(res, a.dataset) or d.get("protocol")
    for mode in THEMES:
        progression(rep, d, mode)
        replay(rep, d, mode)
        encoders(rep, d, mode)
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
