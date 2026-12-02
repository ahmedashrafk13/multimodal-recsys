"""Turn the result files into markdown tables: results/RESULTS.md, and the README block between the markers.

    python scripts/report.py                 # default dataset amazon_video_games
    python scripts/report.py --dataset synth

Reads results/<ds>.jsonl (one record per model), <ds>_search.json (CNN vs ViT image search),
<ds>_bandit.json (A/B simulation + off-policy evaluation) and <ds>_serving.json (FAISS + API latency).
Missing files are skipped, so it can be run after any subset of stages.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

# the model progression, in the order the README discusses it
PROGRESSION = [
    "Popularity (all-time)",
    "Popularity (last 30 days)",
    "iALS (128 factors)",
    "Two-tower: ID only",
    "Two-tower: ID + text + image, hard negatives",
    "SASRec (BCE, original paper)",
    "SASRec (full softmax CE)",
    "BERT4Rec",
    "LightGBM re-ranker (all features)",
]
GROUPS = [("all", "All"), ("warm", "Warm users"), ("heldout_users", "Held-out users"),
          ("cold_users", "Cold users (≤2 prior)"), ("cold_items", "Cold-item targets")]


def _f(x, nd=4):
    return "–" if x is None else f"{x:.{nd}f}"


def _table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _bold_best(rows: list[list], cols: list[int], lower_better: set[int] = frozenset()) -> list[list]:
    """Bold the best value in each numeric column (ties all bolded)."""
    for c in cols:
        vals = [float(r[c]) for r in rows if r[c] not in ("–", "")]
        if not vals:
            continue
        best = min(vals) if c in lower_better else max(vals)
        for r in rows:
            if r[c] not in ("–", "") and float(r[c]) == best:
                r[c] = f"**{r[c]}**"
    return rows


def load(results: Path, ds: str) -> dict:
    out = {"models": {}}
    p = results / f"{ds}.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out["models"][r["model"]] = r
    for k in ("search", "bandit", "serving"):
        q = results / f"{ds}_{k}.json"
        out[k] = json.loads(q.read_text(encoding="utf-8")) if q.exists() else None
    return out


def render(results: Path, ds: str) -> str:
    d = load(results, ds)
    M = d["models"]
    parts = [f"_Dataset: `{ds}`. Test window = interactions after the test cutoff; every metric is over the full "
             "catalogue (no sampled negatives), with items already in the user's history excluded._"]

    # ---------------------------------------------------------------- 1. progression
    names = [n for n in PROGRESSION if n in M]
    if names:
        rows = []
        for n in names:
            a = M[n]["results"]["all"]
            rows.append([n, _f(a.get("recall@10")), _f(a.get("recall@20")), _f(a.get("ndcg@10")),
                         _f(a.get("hr@10")), _f(a.get("mrr@100"))])
        parts.append("### Model progression (all test users)\n\n" + _table(
            ["Model", "Recall@10", "Recall@20", "NDCG@10", "HR@10", "MRR@100"], _bold_best(rows, [1, 2, 3, 4, 5])))

        # ------------------------------------------------------------ 2. groups
        rows = []
        for n in names:
            r = M[n]["results"]
            rows.append([n] + [_f(r[g]["ndcg@10"]) if g in r and "ndcg@10" in r[g] else "–" for g, _ in GROUPS])
        first = M[names[0]]["results"]
        head = ["NDCG@10"] + [f"{lbl} (n={first[g]['n']:,})" if g in first else lbl for g, lbl in GROUPS]
        parts.append("### Result groups (NDCG@10)\n\nHeld-out users never appear in any training data; cold users "
                     "have at most 2 prior interactions; the cold-item column scores only targets that never "
                     "occur in training.\n\n" + _table(head, _bold_best(rows, list(range(1, len(GROUPS) + 1)))))

        # ------------------------------------------------------------ 3. beyond accuracy
        rows = []
        for n in names:
            b = M[n]["results"].get("beyond", {})
            rows.append([n, _f(b.get("coverage@10")), _f(b.get("gini@10"), 3), _f(b.get("head_share@10"), 3),
                         _f(b.get("novelty@10"), 2), _f(b.get("ild@10"), 3)])
        parts.append("### Coverage and diversity (top-10 lists)\n\nCoverage = share of the catalogue shown to anyone; "
                     "Gini = exposure concentration (1 = everything to one item); head share = fraction of slots "
                     "taken by the 20% most popular items; novelty = mean self-information; ILD = intra-list "
                     "text-embedding diversity. A model that wins NDCG by recommending only best-sellers shows up "
                     "here.\n\n" + _table(["Model", "Coverage", "Gini ↓", "Head share ↓", "Novelty", "ILD"], rows))

    # ---------------------------------------------------------------- 4. two-tower ablation
    tt = [n for n in M if n.startswith("Two-tower")]
    if tt:
        rows = []
        for n in tt:
            r = M[n]
            a = r["results"]["all"]
            ci = r["results"].get("cold_items", {})
            rows.append([n.replace("Two-tower: ", ""), _f(a.get("recall@50")), _f(a.get("ndcg@10")),
                         _f(ci.get("recall@50")), _f(r.get("best_val_ndcg@10")),
                         f"{r.get('train_seconds', 0) / 60:.1f}"])
        parts.append("### Two-tower retrieval: features and hard vs random negatives\n\nRecall@50 is the number that "
                     "matters for a retrieval stage (it feeds the re-ranker). Cold-item recall shows whether content "
                     "features let the tower retrieve items it never saw in training.\n\n" + _table(
                         ["Item tower", "Recall@50", "NDCG@10", "Cold-item Recall@50", "Val NDCG@10", "Train min"],
                         _bold_best(rows, [1, 2, 3, 4])))

    # ---------------------------------------------------------------- 5. re-ranker on/off
    rr = [n for n in ("Candidates ordered by SASRec score", "LightGBM re-ranker (no multimodal features)",
                      "LightGBM re-ranker (all features)") if n in M]
    if rr:
        rows = []
        for n in rr:
            a = M[n]["results"]["all"]
            rows.append([n, _f(a.get("ndcg@10")), _f(a.get("recall@20")), _f(a.get("mrr@100"))])
        cr = M[rr[-1]].get("candidate_recall")
        txt = (f"All three rows rank the same candidate pool (two-tower ∪ SASRec ∪ recent popularity); its recall "
               f"— the ceiling for any re-ranker — is {_f(cr)}.") if cr is not None else ""
        gain = M.get("LightGBM re-ranker (all features)", {}).get("feature_gain")
        parts.append("### Re-ranker on vs off\n\n" + txt + "\n\n" + _table(
            ["Ordering", "NDCG@10", "Recall@20", "MRR@100"], _bold_best(rows, [1, 2, 3])))
        if gain:
            tot = sum(gain.values()) or 1
            top = sorted(gain.items(), key=lambda kv: -kv[1])[:10]
            parts.append("Top LambdaMART features by gain share: " +
                         ", ".join(f"`{k}` {v / tot:.0%}" for k, v in top) + ".")

    # ---------------------------------------------------------------- 6. image encoders
    s = d["search"]
    if s:
        lbl = {"clip_zeroshot": "CLIP ViT-B/32, zero-shot", "clip_frozen": "CLIP ViT (frozen) + trained heads",
               "resnet_frozen": "ResNet-50 (frozen) + trained heads",
               "resnet_finetune": "ResNet-50 layer4 fine-tuned, contrastive"}
        rows = []
        for k, name in lbl.items():
            if k in s:
                t2i, i2t = s[k]["text_to_image"], s[k]["image_to_text"]
                rows.append([name, _f(t2i["R@1"], 3), _f(t2i["R@10"], 3), _f(t2i["MRR"], 3),
                             _f(i2t["R@1"], 3), _f(i2t["R@10"], 3), f"{t2i['median_rank']:.0f}"])
        sp = s.get("split", {})
        parts.append("### Image encoders: CNN vs ViT for product search\n\n"
                     f"Held-out gallery of {sp.get('test', '?'):,} products the heads never trained on; each "
                     "product's text must retrieve its own image among all of them (and vice versa). Text side is "
                     "the same MiniLM encoder for every trained row.\n\n" + _table(
                         ["Image encoder", "T→I R@1", "T→I R@10", "T→I MRR", "I→T R@1", "I→T R@10",
                          "T→I median rank ↓"], _bold_best(rows, [1, 2, 3, 4, 5, 6], {6})))

    # ---------------------------------------------------------------- 7. bandit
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
        rows = []
        for k, v in bd["ope"].items():
            t = v["true"]
            rows.append([k, f"{t:.4f}"] + [f"{v[e]:.4f} ({abs(v[e] - t) / max(t, 1e-9):.1%})"
                                            for e in ("IPS", "SNIPS", "DM", "DR")] + [f"{v.get('ess', 0):,.0f}"])
        parts.append("### Off-policy evaluation\n\nLogs were collected by a softmax logging policy on half the "
                     "requests; each target policy is scored from those logs only, then compared with its true "
                     "value from the simulator (relative error in brackets).\n\n" + _table(
                         ["Target policy", "True value", "IPS", "SNIPS", "Direct method", "Doubly robust",
                          "Effective sample size"], rows))

    # ---------------------------------------------------------------- 8. serving
    sv = d["serving"]
    if sv:
        rows = []
        for scope, block in (("real", sv["faiss"]), ("scaled", sv.get("faiss_scaled"))):
            if not block:
                continue
            n = block.get("n_items", sv["n_items"])
            for kind in ("flat", "hnsw", "ivf"):
                r = block[kind]
                rows.append([f"{kind.upper() if kind != 'hnsw' else 'HNSW'}", f"{n:,}", f"{r['build_seconds']:.1f}",
                             f"{r['p50_ms']:.3f}", f"{r['p99_ms']:.3f}", f"{r['batch_qps']:,.0f}",
                             f"{r['recall@10_vs_flat']:.3f}"])
        parts.append(f"### Serving: FAISS (d={sv['dim']}, {sv['n_queries']:,} real user queries, CPU)\n\n"
                     "The scaled rows replicate the real item vectors with noise to show how each index behaves "
                     "at catalogue sizes the dataset does not reach.\n\n" + _table(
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
    out = results / "RESULTS.md"
    out.write_text("# Results\n\n" + md, encoding="utf-8")
    readme = ROOT / "README.md"
    if readme.exists() and ds != "synth":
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
