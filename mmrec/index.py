"""FAISS inner-product index over L2-normalised embeddings (exact, HNSW or IVF)."""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


def build_index(emb: np.ndarray, kind: str = "flat", *, M: int = 32, ef_search: int = 128, nlist: int = 256,
                nprobe: int = 16) -> faiss.Index:
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    d = emb.shape[1]
    if kind == "flat":
        idx = faiss.IndexFlatIP(d)
    elif kind == "hnsw":
        idx = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 200
        idx.hnsw.efSearch = ef_search
    elif kind == "ivf":
        q = faiss.IndexFlatIP(d)
        idx = faiss.IndexIVFFlat(q, d, min(nlist, max(1, len(emb) // 39)), faiss.METRIC_INNER_PRODUCT)
        idx.train(emb)
        idx.nprobe = nprobe
    else:
        raise ValueError(kind)
    idx.add(emb)
    return idx


def search(idx: faiss.Index, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return idx.search(np.ascontiguousarray(q, dtype=np.float32), k)


def save(idx: faiss.Index, path: Path) -> None:
    faiss.write_index(idx, str(path))


def load(path: Path) -> faiss.Index:
    return faiss.read_index(str(path))
