import numpy as np
import pandas as pd
import pytest

from mmrec.data.bundle import Bundle, prepare

N_ITEMS, N_USERS, N_CLUSTERS = 240, 400, 8


def synthetic_ratings(seed=0):
    """Users walk forward through one item cluster (strong sequential signal) with 15% random jumps."""
    rng = np.random.default_rng(seed)
    per = N_ITEMS // N_CLUSTERS
    rows = []
    for u in range(N_USERS):
        c = rng.integers(N_CLUSTERS)
        pos = rng.integers(per)
        t = rng.integers(0, 300) * 86400
        for _ in range(rng.integers(6, 20)):
            item = c * per + pos if rng.random() > 0.15 else rng.integers(N_ITEMS)
            rows.append((f"u{u}", f"i{item}", float(rng.integers(1, 6)), int(t)))
            pos = (pos + 1) % per
            t += int(rng.integers(1, 5) * 86400)
    return pd.DataFrame(rows, columns=["uid", "asin", "rating", "ts"])


def synthetic_meta():
    per = N_ITEMS // N_CLUSTERS
    i = np.arange(N_ITEMS)
    return pd.DataFrame({
        "asin": [f"i{x}" for x in i], "title": [f"item {x} of cluster {x // per}" for x in i],
        "store": [f"store{x // per}" for x in i], "category": [f"cat{(x // per) % 3}" for x in i],
        "text": [f"item {x} cluster {x // per}" for x in i], "image_url": None, "price": 10.0 + i % 7,
    })


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    prepare("synth", synthetic_ratings(), synthetic_meta(), q_val=0.8, q_test=0.9, out=root)
    return Bundle("synth", root=root)


@pytest.fixture(scope="session")
def content(bundle):
    """Fake content features that carry the cluster identity (like real text/image embeddings would)."""
    rng = np.random.default_rng(1)
    asin_num = bundle.items.asin.str[1:].astype(int).to_numpy()
    cl = asin_num // (N_ITEMS // N_CLUSTERS)
    centers = rng.normal(size=(N_CLUSTERS, 32))
    f = centers[cl] + 0.3 * rng.normal(size=(bundle.n_items, 32))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    return {"text": f.astype(np.float32)}
