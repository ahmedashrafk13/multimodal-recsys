"""Turn the result files into markdown tables: results/RESULTS.md, and the README block between the markers.

    python scripts/report.py                 # default dataset amazon_video_games
    python scripts/report.py --dataset synth

Reads results/<ds>.jsonl (one record per model and training seed), results/per_request/<ds>/*.npz (per-request
metrics for the paired bootstrap tests), <ds>_search.json (CNN vs ViT), <ds>_bandit.json (A/B simulation and
off-policy evaluation), <ds>_serving.json (FAISS and API latency) and <ds>_replay.json (online replay).
Missing files are skipped, so it can be run after any subset of stages.

Numbers with "±" are mean ± standard deviation over training seeds. Significance tests are paired bootstraps
over test requests (same requests, both models), pooled over training seeds by a two-level bootstrap, plus
the count of seeds in which the difference has the same sign.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
PRIMARY = "amazon_video_games"  # owns RESULTS.md and the README results block

# the model progression, in the order the README discusses it
PROGRESSION = [
    "Popularity (all-time)",
    "iALS (128 factors)",
    "Co-visitation (item-to-item)",
    "Popularity (last 30 days)",
    "Two-tower: ID only",
    "Two-tower: ID + text",
    "SASRec (BCE, original paper)",
    "BERT4Rec",
    "SASRec (full softmax CE)",
    "LightGBM re-ranker (all features)",
]
GROUPS = [("all", "All"), ("warm", "Warm users"), ("heldout_users", "Held-out users"),
          ("cold_users", "Cold users (≤2 prior)"), ("cold_items", "Cold-item targets")]
# (label, model A, model B): is A better than B?
COMPARISONS = [
    ("Full pipeline vs recent popularity", "LightGBM re-ranker (all features)", "Popularity (last 30 days)"),
    ("Full pipeline vs SASRec alone", "LightGBM re-ranker (all features)", "SASRec (full softmax CE)"),
    ("Re-ranker vs SASRec order of the same pool", "LightGBM re-ranker (all features)",
     "Candidates ordered by SASRec score"),
    ("Multimodal features in the re-ranker", "LightGBM re-ranker (all features)",
     "LightGBM re-ranker (no multimodal features)"),
    ("Co-visitation features in the re-ranker", "LightGBM re-ranker (all features)",
     "LightGBM re-ranker (no co-visitation features)"),
    ("Hard vs random negatives (two-tower)", "Two-tower: ID + text + image, hard negatives",
     "Two-tower: ID + text + image"),
    ("Hard vs random negatives (two-tower, no images)", "Two-tower: ID + text, hard negatives",
     "Two-tower: ID + text"),
    ("Image features in the two-tower", "Two-tower: ID + text + image", "Two-tower: ID + text"),
    ("SASRec vs BERT4Rec", "SASRec (full softmax CE)", "BERT4Rec"),
    ("SASRec: full-softmax CE vs original BCE", "SASRec (full softmax CE)", "SASRec (BCE, original paper)"),
]


# ------------------------------------------------------------------------------------------------ helpers
def _table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


class Cell:
    """A table value: mean (for ranking/bolding) plus its rendered text."""

    def __init__(self, vals: list[float], nd: int = 4, std: bool = True):
        vals = [v for v in vals if v is not None]
        self.mean = float(np.mean(vals)) if vals else None
        self.n = len(vals)
        if self.mean is None:
            self.text = "–"
        elif std and self.n > 1:
            self.text = f"{self.mean:.{nd}f} ± {np.std(vals, ddof=1):.{nd}f}"
        else:
            self.text = f"{self.mean:.{nd}f}"

    def __str__(self):
        return self.text


def _bold_best(rows: list[list], cols: list[int], lower_better: set[int] = frozenset()) -> list[list]:
    """Bold the best mean in each column (ties all bolded). Cells may be Cell objects or plain strings."""
    def val(c):
        if isinstance(c, Cell):
            return c.mean
        if "(n=" in str(c):  # too few events to call a winner
            return None
        try:
            return float(str(c).split()[0])
        except ValueError:
            return None

    for c in cols:
        vals = [val(r[c]) for r in rows if val(r[c]) is not None]
        if not vals:
            continue
        best = min(vals) if c in lower_better else max(vals)
        for r in rows:
            if val(r[c]) is not None and abs(val(r[c]) - best) < 1e-12:
                r[c] = f"**{r[c]}**"
    return rows


# per-dataset wording: Amazon events are purchases of products, MovieLens events are ratings of movies
NOUNS = {"movielens": {"events": "ratings", "items": "movies", "new": "movies first rated", "act": "rate"}}
DEFAULT_NOUNS = {"events": "purchases", "items": "products", "new": "products launched", "act": "buy"}
SMALL_N = 50


def _pct(x: float) -> str:
    return f"{x:+.0%}" if abs(x) >= 0.01 else f"{x:+.1%}"


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def load(results: Path, ds: str) -> dict:
    out: dict = {"models": {}}
    p = results / f"{ds}.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out["models"].setdefault(r["model"], {})[r.get("seed", 0)] = r
    for k in ("search", "bandit", "serving", "replay", "protocol"):
        q = results / f"{ds}_{k}.json"
        out[k] = json.loads(q.read_text(encoding="utf-8")) if q.exists() else None
    return out


def runs(M: dict, name: str) -> list[dict]:
    return [M[name][s] for s in sorted(M.get(name, {}))]


def metric(M, name, *path, nd=4, std=True) -> Cell:
    vals = []
    for r in runs(M, name):
        v = r
        for k in path:
            v = v.get(k) if isinstance(v, dict) else None
        vals.append(v)
    return Cell(vals, nd, std)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Difference of means a - b over the same requests, with a 95% bootstrap CI and two-sided p-value."""
    rng = np.random.default_rng(seed)
    d = (a - b).astype(np.float64)
    boots = np.empty(n_boot)
    for s in range(0, n_boot, 200):
        idx = rng.integers(0, len(d), (min(200, n_boot - s), len(d)), dtype=np.int32)
        boots[s : s + len(idx)] = d[idx].mean(1)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))  # exact zeros sit in both tails
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "p": max(float(p), 1.0 / n_boot), "rel": float(d.mean() / max(b.mean(), 1e-12))}


def pooled_bootstrap(A: np.ndarray, B: np.ndarray, paired_seeds: bool, n_boot: int = 2000, seed: int = 0) -> dict:
    """Two-level bootstrap of mean(A) - mean(B) over training seeds and test requests.

    A is (seeds_a, requests), B is (seeds_b, requests); a deterministic model has one row. Each resample draws
    seeds with replacement (the same draw for both models when they were trained on the same seeds, since the
    seeds then share candidate pools and data order), averages every request over the drawn seeds, then
    resamples requests. The interval therefore covers training noise as well as which users were sampled."""
    rng = np.random.default_rng(seed)
    A, B = A.astype(np.float64), B.astype(np.float64)
    n = A.shape[1]
    boots = np.empty(n_boot)
    for k in range(n_boot):
        sa = rng.integers(0, len(A), len(A))
        sb = sa if paired_seeds else rng.integers(0, len(B), len(B))
        d = A[sa].mean(0) - B[sb].mean(0)
        boots[k] = d[rng.integers(0, n, n)].mean()
    diff = float(A.mean() - B.mean())
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))  # exact zeros sit in both tails
    return {"diff": diff, "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)),
            "p": max(float(p), 1.0 / n_boot), "rel": diff / max(float(B.mean()), 1e-12)}


def per_request(pdir: Path, name: str, seeds: list[int], key: str = "ndcg@10") -> np.ndarray | None:
    """(seeds, requests) matrix of one model's per-request metric; seed 0 files carry no suffix."""
    rows = []
    for s in seeds:
        f = pdir / f"{slug(name)}{'' if s == 0 else f'_s{s}'}.npz"
        if f.exists():
            rows.append(np.load(f)[key])
    if not rows or len({len(r) for r in rows}) != 1:
        return None
    return np.stack(rows)


def protocol_stats(results: Path, ds: str) -> dict | None:
    """Test-protocol facts (needs the processed data); cached to results/<ds>_protocol.json."""
    q = results / f"{ds}_protocol.json"
    if q.exists():
        return json.loads(q.read_text(encoding="utf-8"))
    try:
        import sys

        sys.path.insert(0, str(ROOT))
        from mmrec.data.bundle import Bundle

        b = Bundle(ds)
        es = b.eval_set("test")
        n_new = int((b.first_seen >= b.t_test).sum())
        info = {"test_requests": len(es), "test_targets": int(len(es.tgt_items)),
                "unavailable_targets": int(es.n_unavailable_targets),
                "window_days": float((b.inter.ts.max() - b.t_test) / 86400),
                "products_launched_after_cutoff": n_new, "n_items": int(b.n_items),
                "train_interactions": int(len(b.train)), "n_users": int(b.n_users)}
    except Exception:
        return None
    q.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ------------------------------------------------------------------------------------------------ render
def render(results: Path, ds: str) -> str:
    d = load(results, ds)
    M = d["models"]
    seeds = sorted({s for v in M.values() for s in v})
    pr = protocol_stats(results, ds) or d["protocol"]
    w = NOUNS.get(ds, DEFAULT_NOUNS)
    intro = (f"_Dataset: `{ds}`. Every metric is over the full catalogue that existed at the test cutoff (no "
             "sampled negatives), with items already in the user's history excluded. ")
    if len(seeds) > 1:
        intro += f"Values with ± are mean ± standard deviation over {len(seeds)} training seeds. "
    intro += "_"
    parts = [intro]
    if pr:
        tot = pr["test_targets"] + pr["unavailable_targets"]
        parts.append(
            f"**Protocol.** {pr['test_requests']:,} test users and {pr['test_targets']:,} target {w['events']} over "
            f"a {pr['window_days']:.0f}-day window after the cutoff. Another {pr['unavailable_targets']:,} "
            f"{w['events']} ({pr['unavailable_targets'] / max(tot, 1):.0%}) are of "
            f"{pr['products_launched_after_cutoff']:,} {w['new']} after the cutoff. A snapshot taken at the "
            "cutoff cannot recommend those, so they "
            "are left out of the static evaluation and scored by the online replay below.")

    # ---------------------------------------------------------------- 1. progression
    names = [n for n in PROGRESSION if n in M]
    if names:
        rows = [[n, metric(M, n, "results", "all", "recall@10"), metric(M, n, "results", "all", "recall@20"),
                 metric(M, n, "results", "all", "ndcg@10"), metric(M, n, "results", "all", "hr@10"),
                 metric(M, n, "results", "all", "mrr@100"), len(M[n])] for n in names]
        parts.append("### Model progression (all test users)\n\n" + _table(
            ["Model", "Recall@10", "Recall@20", "NDCG@10", "HR@10", "MRR@100", "Seeds"],
            _bold_best(rows, [1, 2, 3, 4, 5])))

    # ---------------------------------------------------------------- 2. significance
    pdir = results / "per_request" / ds
    sig = []
    n_seeds_max = 1
    for label, a, b in COMPARISONS:
        sa, sb = sorted(M.get(a, {})), sorted(M.get(b, {}))
        A, B = per_request(pdir, a, sa), per_request(pdir, b, sb)
        if A is None or B is None or A.shape[1] != B.shape[1]:
            continue
        n_seeds_max = max(n_seeds_max, len(A), len(B))
        t = pooled_bootstrap(A, B, paired_seeds=sa == sb and len(A) == len(B))
        # a deterministic model (one run) is compared with every seed of the other
        common = sa if len(sb) == 1 else sb if len(sa) == 1 else sorted(set(sa) & set(sb))

        def nd(m, s, own):
            return M[m][s if len(own) > 1 else own[0]]["results"]["all"]["ndcg@10"]

        wins = sum(nd(a, s, sa) > nd(b, s, sb) for s in common)
        verdict = "yes" if t["lo"] > 0 else ("worse" if t["hi"] < 0 else "no")
        sig.append([label, f"{t['diff']:+.4f} ({_pct(t['rel'])})", f"[{t['lo']:+.4f}, {t['hi']:+.4f}]",
                    "<0.001" if t["p"] <= 0.001 else f"{t['p']:.3f}", f"{wins}/{len(common)}", verdict])
    if sig:
        pooled = (f"Each of the 2,000 resamples first draws training seeds with replacement from the {n_seeds_max} "
                  "available (the same draw for both models when they share seeds) and averages every user's score "
                  "over them, then resamples the test users, so the interval covers training noise as well as "
                  "user sampling. Deterministic baselines have a single run. ") if n_seeds_max > 1 else ""
        parts.append("### Which differences are real?\n\nPaired bootstrap over the test users: mean NDCG@10 of the "
                     "first model minus the second, with its 95% interval. " + pooled + "\"Seeds\" counts "
                     "the training seeds in which the first model scored higher. A difference counts as significant "
                     "only when the interval excludes zero.\n\n" + _table(
                         ["Comparison", "Δ NDCG@10", "95% CI", "p", "Seeds", "Significant"], sig,
                         "lrrrrl"))

    if names:
        # ------------------------------------------------------------ 3. groups
        rows = [[n] + [metric(M, n, "results", g, "ndcg@10", std=False) for g, _ in GROUPS] for n in names]
        first = runs(M, names[0])[0]["results"]
        head = ["NDCG@10"] + [f"{lbl} (n={first[g]['n']:,})" if g in first else lbl for g, lbl in GROUPS]
        parts.append("### Result groups (NDCG@10)\n\nHeld-out users never appear in any training data; cold users "
                     "have at most 2 prior interactions; the cold-item column scores only targets that never "
                     "occur in training.\n\n" + _table(head, _bold_best(rows, list(range(1, len(GROUPS) + 1)))))

        # ------------------------------------------------------------ 4. beyond accuracy
        rows = [[n, metric(M, n, "results", "beyond", "coverage@10", std=False),
                 metric(M, n, "results", "beyond", "gini@10", nd=3, std=False),
                 metric(M, n, "results", "beyond", "head_share@10", nd=3, std=False),
                 metric(M, n, "results", "beyond", "novelty@10", nd=2, std=False),
                 metric(M, n, "results", "beyond", "ild@10", nd=3, std=False)] for n in names]
        parts.append("### Coverage and diversity (top-10 lists)\n\nCoverage = share of the catalogue shown to anyone; "
                     "Gini = exposure concentration (1 = everything to one item); head share = fraction of slots "
                     "taken by the 20% most popular items; novelty = mean self-information; ILD = intra-list "
                     "text-embedding diversity. A model that wins NDCG by recommending only best-sellers shows up "
                     "here.\n\n" + _table(["Model", "Coverage", "Gini ↓", "Head share ↓", "Novelty", "ILD"], rows))

    # ---------------------------------------------------------------- 5. two-tower ablation
    tt = [n for n in M if n.startswith("Two-tower")]
    if tt:
        rows = [[n.replace("Two-tower: ", ""), metric(M, n, "results", "all", "recall@50"),
                 metric(M, n, "results", "all", "ndcg@10"), metric(M, n, "results", "cold_items", "recall@50"),
                 metric(M, n, "best_val_ndcg@10", std=False),
                 f"{np.mean([r.get('train_seconds', 0) for r in runs(M, n)]) / 60:.1f}"] for n in tt]
        parts.append("### Two-tower retrieval: features and hard vs random negatives\n\nRecall@50 is the number that "
                     "matters for a retrieval stage (it feeds the re-ranker). Cold-item recall shows whether content "
                     "features let the tower retrieve items it never saw in training.\n\n" + _table(
                         ["Item tower", "Recall@50", "NDCG@10", "Cold-item Recall@50", "Val NDCG@10", "Train min"],
                         _bold_best(rows, [1, 2, 3, 4])))

    # ---------------------------------------------------------------- 6. re-ranker on/off
    rr = [n for n in ("Candidates ordered by SASRec score", "LightGBM re-ranker (no co-visitation features)",
                      "LightGBM re-ranker (no multimodal features)", "LightGBM re-ranker (all features)") if n in M]
    if rr:
        rows = [[n, metric(M, n, "results", "all", "ndcg@10"), metric(M, n, "results", "all", "recall@20"),
                 metric(M, n, "results", "all", "mrr@100")] for n in rr]
        cr = metric(M, "LightGBM re-ranker (all features)", "candidate_recall")
        txt = ("Every row ranks the same candidate pool (two-tower ∪ SASRec ∪ co-visitation ∪ recent popularity). "
               f"Its recall, the ceiling for any re-ranker, is {cr}.") if cr.mean is not None else ""
        parts.append("### Re-ranker on vs off\n\n" + txt + "\n\n" + _table(
            ["Ordering", "NDCG@10", "Recall@20", "MRR@100"], _bold_best(rows, [1, 2, 3])))
        gain = runs(M, "LightGBM re-ranker (all features)")[0].get("feature_gain") if \
            "LightGBM re-ranker (all features)" in M else None
        if gain:
            tot = sum(gain.values()) or 1
            top = sorted(gain.items(), key=lambda kv: -kv[1])[:10]
            parts.append("Top LambdaMART features by gain share (seed 0): " +
                         ", ".join(f"`{k}` {v / tot:.0%}" for k, v in top) + ".")

    # ---------------------------------------------------------------- 7. online replay
    rp = d["replay"]
    if rp:
        rows = []
        for mode in ("static", "streaming"):
            for sys_name, r in rp["modes"][mode]["results"].items():
                def g(k, m="hr@10", r=r):
                    v, n = r[k][m], r[k].get("n", SMALL_N)
                    return "–" if v is None else f"{v:.4f}" + (f" (n={n})" if n < SMALL_N else "")

                rows.append([sys_name, "frozen at cutoff" if mode == "static" else "streaming + daily batch",
                             g("all"), g("all", "ndcg@10"), g("existing products"), g("new launches"),
                             g("users with no history")])
        parts.append(
            "### Online replay: what the stream is worth\n\n"
            f"All {rp['events']:,} post-cutoff events ({rp['days']:.0f} days) are streamed in time order through "
            f"the serving system. Before each of {rp['scored']:,} evenly spaced events, the system's live top-10 "
            f"for that user is checked for the item they are about to {w['act']}. Frozen: the system as trained, "
            "with no new data. Streaming: every event updates user histories and item counters as it happens, new "
            f"{w['items']} enter the catalogue with their first event, and a nightly batch job re-materialises the "
            "feature store and refits co-visitation. Both modes use the same trained models. "
            f"{rp['new_launch_share']:.0%} of the events are on {w['new']} after the cutoff. Cells from fewer "
            f"than {SMALL_N} events show their count and are not compared.\n\n" + _table(
                ["System", "Data flow", "HR@10", "NDCG@10", f"HR@10 existing {w['items']}",
                 f"HR@10 new {w['items']}", "HR@10 users with no history"],
                _bold_best(rows, [2, 3, 4, 5, 6]), "llrrrrr"))
        pr = {m: pdir / f"replay_{m}.npz" for m in ("static", "streaming")}
        if all(f.exists() for f in pr.values()):
            R = {m: np.load(f)["R"] for m, f in pr.items()}
            if len(R["static"]) == len(R["streaming"]):
                hr = {("static", "pop"): R["static"][:, 3], ("static", "full"): R["static"][:, 6],
                      ("streaming", "pop"): R["streaming"][:, 3], ("streaming", "full"): R["streaming"][:, 6]}
                rng = np.random.default_rng(0)
                ci_rows = []
                for (m, sysk), v in hr.items():
                    boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
                    ci_rows.append(["Full pipeline" if sysk == "full" else "Popularity (30-day, feature store)",
                                    "frozen at cutoff" if m == "static" else "streaming + daily batch",
                                    f"{v.mean():.4f}",
                                    f"[{np.percentile(boots, 2.5):.4f}, {np.percentile(boots, 97.5):.4f}]"])
                tests = [("Full pipeline: streaming vs frozen", hr[("streaming", "full")], hr[("static", "full")]),
                         ("Streaming: full pipeline vs popularity", hr[("streaming", "full")],
                          hr[("streaming", "pop")]),
                         ("Frozen: full pipeline vs popularity", hr[("static", "full")], hr[("static", "pop")])]
                trow = []
                for label, x, y in tests:
                    t = pooled_bootstrap(x[None], y[None], paired_seeds=True)
                    trow.append([label, f"{t['diff']:+.4f} ({_pct(t['rel'])})", f"[{t['lo']:+.4f}, {t['hi']:+.4f}]",
                                 "<0.001" if t["p"] <= 0.001 else f"{t['p']:.3f}",
                                 "yes" if t["lo"] > 0 else ("worse" if t["hi"] < 0 else "no")])
                parts.append(f"HR@10 with 95% bootstrap intervals over the {len(R['static']):,} scored events, and "
                             "paired tests on the same events (seed-0 models, one replay):\n\n" +
                             _table(["System", "Data flow", "HR@10", "95% CI"], ci_rows, "llrr") + "\n\n" +
                             _table(["Comparison", "Δ HR@10", "95% CI", "p", "Significant"], trow, "lrrrl"))

    # ---------------------------------------------------------------- 8. image encoders
    s = d["search"]
    if s:
        lbl = {"clip_zeroshot": "CLIP ViT-B/32, zero-shot", "clip_frozen": "CLIP ViT (frozen) + trained heads",
               "resnet_frozen": "ResNet-50 (frozen) + trained heads",
               "resnet_finetune": "ResNet-50 layer4 fine-tuned, contrastive"}
        rows = []
        for k, name in lbl.items():
            if k in s:
                t2i, i2t = s[k]["text_to_image"], s[k]["image_to_text"]
                rows.append([name, f"{t2i['R@1']:.3f}", f"{t2i['R@10']:.3f}", f"{t2i['MRR']:.3f}",
                             f"{i2t['R@1']:.3f}", f"{i2t['R@10']:.3f}", f"{t2i['median_rank']:.0f}"])
        sp = s.get("split", {})
        parts.append("### Image encoders: CNN vs ViT for product search\n\n"
                     f"Held-out gallery of {sp.get('test', '?'):,} products the heads never trained on; each "
                     "product's text must retrieve its own image among all of them (and vice versa). Text side is "
                     "the same MiniLM encoder for every trained row.\n\n" + _table(
                         ["Image encoder", "T→I R@1", "T→I R@10", "T→I MRR", "I→T R@1", "I→T R@10",
                          "T→I median rank ↓"], _bold_best(rows, [1, 2, 3, 4, 5, 6], {6})))

    # ---------------------------------------------------------------- 9. bandit
    bd = d["bandit"]
    if bd:
        c = bd["contexts"]
        rows = [[k, f"{v['expected_ctr']:.4f} ± {v.get('expected_ctr_ci95', 0):.4f}", f"{v['explore_rate']:.2f}",
                 f"{v['unique_items_shown']:,.0f}"] for k, v in bd["ab_test"].items()]
        parts.append("### Exploration: simulated A/B test\n\n"
                     f"{c['requests']:,} test requests × {c['arms']} ranked candidates. Click probabilities come "
                     "from a simulator grounded in what users actually interacted with after the cutoff; the "
                     f"ranker's top-1 click rate is {c['ranker_top1_ctr']:.4f} and an oracle picking the best arm "
                     f"gets {c['oracle_ctr']:.4f}. Mean ± 95% CI over 5 seeds.\n\n" +
                     _table(["Policy", "Expected CTR", "Explore rate", "Unique items shown"], rows))
        EST = ("IPS", "SNIPS", "DM", "DR")

        def cell(v, e):
            if e + "_bias" in v:  # repeated log draws: systematic bias, then the typical error of one draw
                return f"{v[e + '_bias']:+.1%} ({v[e + '_mae']:.1%})"
            return f"{v[e]:.4f} ({abs(v[e] - v['true']) / max(v['true'], 1e-9):.1%})"

        first = next(iter(bd["ope"].values()))
        draws = first.get("draws", 1)
        rows = [[k, f"{v['true']:.4f}"] + [cell(v, e) for e in EST] + [f"{v.get('ess', 0):,.0f}"]
                for k, v in bd["ope"].items()]
        if draws > 1:
            how = (f"Each target policy is scored from {draws} independent draws of logs collected by a softmax "
                   "logging policy (T=3) on half the requests, and compared with its true value from the "
                   "simulator. Each cell gives the estimator's bias (its mean over the draws minus the true value, "
                   "relative to the true value) and, in brackets, the typical error of a single draw (mean "
                   "absolute relative error). Effective sample size is the mean over draws.")
            others = sorted(f.name for f in results.glob(f"{ds}_bandit_s*.json"))
            if others:
                how += (" Training seed 0 is shown; the other seeds are in " +
                        ", ".join(f"`results/{n}`" for n in others) + ".")
            heads = ["Target policy", "True value", "IPS bias (error)", "SNIPS bias (error)",
                     "Direct method bias (error)", "Doubly robust bias (error)", "Effective sample size"]
        else:
            how = ("Logs were collected by a softmax logging policy (T=3) on half the requests; each target policy "
                   "is scored from those logs only, then compared with its true value from the simulator "
                   "(relative error in brackets).")
            heads = ["Target policy", "True value", "IPS", "SNIPS", "Direct method", "Doubly robust",
                     "Effective sample size"]
        parts.append("### Off-policy evaluation\n\n" + how + "\n\n" + _table(heads, rows))
        sw = bd.get("ope_vs_logging")
        if sw:
            def err(x, e):
                return f"{x[e + '_mae']:.1%}" if e + "_mae" in x else f"{abs(x[e] - x['true']) / x['true']:.1%}"

            rows = [[f"{x['temperature']:g}", f"{x['logging_value']:.4f}", f"{x['ess']:,.0f}"]
                    + [err(x, e) for e in ("IPS", "SNIPS", "DR", "DM")] for x in sw]
            avg = f", averaged over {draws} log draws" if draws > 1 else ""
            parts.append("How much must the logging policy explore before LinUCB can be judged offline? The same "
                         "LinUCB policy, evaluated from logs collected at increasing softmax temperature (higher = "
                         "closer to uniform), with the click rate the logging policy itself earned. Errors are the "
                         f"typical relative error of one draw{avg}:\n\n" + _table(
                             ["Logging temperature", "Logging CTR", "Effective sample size", "IPS error",
                              "SNIPS error", "DR error", "DM error"], rows))

    # ---------------------------------------------------------------- 10. serving
    sv = d["serving"]
    if sv:
        rows = []
        for block in (sv["faiss"], sv.get("faiss_scaled")):
            if not block:
                continue
            n = block.get("n_items", sv["n_items"])
            for kind in ("flat", "hnsw", "ivf"):
                r = block[kind]
                rows.append(["HNSW" if kind == "hnsw" else kind.upper(), f"{n:,}", f"{r['build_seconds']:.1f}",
                             f"{r['p50_ms']:.3f}", f"{r['p99_ms']:.3f}", f"{r['batch_qps']:,.0f}",
                             f"{r['recall@10_vs_flat']:.3f}"])
        parts.append(f"### Serving: FAISS (d={sv['dim']}, {sv['n_queries']:,} real user queries, CPU)\n\n"
                     "The scaled rows replicate the real item vectors with noise to show how each index behaves "
                     "at catalogue sizes the dataset does not reach. Recall counts ties with the exact 10th score "
                     "as hits.\n\n" + _table(
                         ["Index", "Items", "Build s", "p50 ms", "p99 ms", "Batch q/s", "Recall@10 vs exact"], rows))
        rows = [[k, v["n"], f"{v['p50_ms']:.1f}", f"{v['p95_ms']:.1f}", f"{v['p99_ms']:.1f}"]
                for k, v in sv["api"].items()]
        st = sv.get("recommend_stage_p50_ms", {})
        parts.append("End-to-end API latency (in-process through the full ASGI stack, CPU, network excluded):\n\n" +
                     _table(["Endpoint", "Requests", "p50 ms", "p95 ms", "p99 ms"], rows) +
                     ("\n\n`/recommend` p50 by stage: " + ", ".join(f"{k.replace('_ms', '')} {v:.1f} ms"
                                                                  for k, v in st.items()) + "." if st else ""))
    return "\n\n".join(parts) + "\n"


def write_report(results: Path, ds: str) -> Path:
    md = render(results, ds)
    results.mkdir(exist_ok=True)
    # the main dataset owns RESULTS.md and the README block; any other dataset gets its own file only
    main = ds in (PRIMARY, "synth")
    out = results / ("RESULTS.md" if main else f"RESULTS_{ds}.md")
    out.write_text(f"# Results{'' if main else f': {ds}'}\n\n" + md, encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists() and ds == PRIMARY:
        t = readme.read_text(encoding="utf-8")
        if START in t and END in t:
            t = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: f"{START}\n{md}{END}", t, flags=re.S)
            readme.write_text(t, encoding="utf-8")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="amazon_video_games")
    a = p.parse_args()
    print(write_report(ROOT / "results", a.dataset))
