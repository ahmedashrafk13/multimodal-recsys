"""Amazon Reviews 2023 (McAuley Lab) loader: 5-core ratings + item metadata with product image URLs.

Files come from the Hugging Face dataset `McAuley-Lab/Amazon-Reviews-2023`:
  benchmark/5core/rating_only/<Cat>.csv   user_id,parent_asin,rating,timestamp(ms)
  raw/meta_categories/meta_<Cat>.jsonl    one JSON object per item
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import RAW

HF_BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"


def urls(category: str) -> dict[str, str]:
    return {
        f"{category}.csv": f"{HF_BASE}/benchmark/5core/rating_only/{category}.csv",
        f"meta_{category}.jsonl": f"{HF_BASE}/raw/meta_categories/meta_{category}.jsonl",
    }


def load_ratings(category: str, raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = raw_dir or RAW / "amazon"
    df = pd.read_csv(raw_dir / f"{category}.csv")
    df = df.rename(columns={"user_id": "uid", "parent_asin": "asin"})
    df["ts"] = (df["timestamp"] // 1000).astype("int64")
    return df[["uid", "asin", "rating", "ts"]]


def _main_image(images: list[dict]) -> str | None:
    if not images:
        return None
    main = [im for im in images if im.get("variant") == "MAIN"] or images
    im = main[0]
    return im.get("large") or im.get("hi_res") or im.get("thumb")


def _price(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def item_text(title: str, store: str, category: str, features: list[str], max_chars: int = 400) -> str:
    parts = [title or ""]
    if store:
        parts.append(f"by {store}")
    if category:
        parts.append(category)
    if features:
        parts.append(". ".join(f.strip() for f in features[:3]))
    return " | ".join(p for p in parts if p)[:max_chars]


def load_meta(category: str, keep_asins: set[str], raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = raw_dir or RAW / "amazon"
    rows = []
    with open(raw_dir / f"meta_{category}.jsonl", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            asin = m.get("parent_asin")
            if asin not in keep_asins:
                continue
            cats = m.get("categories") or []
            cat = cats[-1] if cats else (m.get("main_category") or "")
            title = (m.get("title") or "").strip()
            store = (m.get("store") or "").strip()
            rows.append(
                {
                    "asin": asin,
                    "title": title,
                    "store": store,
                    "category": cat,
                    "text": item_text(title, store, cat, m.get("features") or []),
                    "image_url": _main_image(m.get("images") or []),
                    "price": _price(m.get("price")),
                }
            )
    return pd.DataFrame(rows)
