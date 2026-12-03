"""Concurrent, resumable product-image downloader. Images are resized to 256px (short side) and stored as JPEG."""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm


def image_path(img_dir: Path, item: int) -> Path:
    return img_dir / f"{item // 1000:03d}" / f"{item}.jpg"


def _fetch(session: requests.Session, url: str, dest: Path, size: int) -> bool:
    r = session.get(url, timeout=20)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=88)
    tmp.replace(dest)
    return True


def download_images(items: list[tuple[int, str]], img_dir: Path, size: int = 256, workers: int = 32) -> dict:
    todo = [(i, u) for i, u in items if u and not image_path(img_dir, i).exists()]
    ok = fail = 0
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers, max_retries=2)
    session.mount("https://", adapter)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_fetch, session, u, image_path(img_dir, i), size): i for i, u in todo}
        for f in tqdm(as_completed(futs), total=len(futs), desc="images"):
            try:
                f.result()
                ok += 1
            except Exception:
                fail += 1
    return {"requested": len(todo), "ok": ok, "failed": fail, "already": len(items) - len(todo)}
