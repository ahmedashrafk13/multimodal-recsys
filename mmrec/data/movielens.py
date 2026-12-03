"""MovieLens-25M loader. Behaviour-only (no images): the multimodal features fall back to title+genre text."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from ..config import RAW

URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"


def _open(raw_dir: Path, name: str):
    """Read from the official zip when present (it is the checksummed source); else an extracted copy."""
    z = raw_dir / "ml-25m.zip"
    if z.exists():
        return zipfile.ZipFile(z).open(f"ml-25m/{name}")
    return open(raw_dir / "ml-25m" / name, "rb")


def load_ratings(raw_dir: Path | None = None, min_rating: float = 0.0) -> pd.DataFrame:
    raw_dir = raw_dir or RAW / "movielens"
    with _open(raw_dir, "ratings.csv") as f:
        df = pd.read_csv(f, dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    if min_rating > 0:
        df = df[df.rating >= min_rating]
    df = df.rename(columns={"userId": "uid", "movieId": "asin", "timestamp": "ts"})
    df["uid"] = df["uid"].astype(str)
    df["asin"] = df["asin"].astype(str)
    return df[["uid", "asin", "rating", "ts"]]


def load_meta(keep: set[str], raw_dir: Path | None = None) -> pd.DataFrame:
    raw_dir = raw_dir or RAW / "movielens"
    with _open(raw_dir, "movies.csv") as f:
        m = pd.read_csv(f, dtype={"movieId": str})
    m = m[m.movieId.isin(keep)]
    genres = m.genres.str.replace("|", ", ", regex=False)
    return pd.DataFrame(
        {
            "asin": m.movieId,
            "title": m.title,
            "store": "",
            "category": m.genres.str.split("|").str[0],
            "text": m.title + " | " + genres,
            "image_url": None,
            "price": None,
        }
    )
