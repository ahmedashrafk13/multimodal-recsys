"""Item content encoders.

text  : all-MiniLM-L6-v2 sentence Transformer over title | store | category | features   (384-d)
clip  : open_clip ViT-B/32 (LAION-2B) image tower, and its text tower for zero-shot search (512-d)
resnet: torchvision ResNet-50 (ImageNet) pooled features (2048-d), the CNN backbone that
        `contrastive.py` trains against product text.
Items without an image get a zero vector and has_image = False.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..data.images import image_path

CLIP_ARCH, CLIP_TAG = "ViT-B-32", "laion2b_s34b_b79k"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def encode_text_minilm(texts: list[str], device="cpu", batch: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(TEXT_MODEL, device=str(device))
    return m.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


class ItemImages(Dataset):
    def __init__(self, items: np.ndarray, img_dir: Path, transform):
        self.items, self.dir, self.tf = items, img_dir, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        i = int(self.items[j])
        p = image_path(self.dir, i)
        try:
            im = Image.open(p).convert("RGB")
            return self.tf(im), i, True
        except Exception:
            return self.tf(Image.new("RGB", (224, 224))), i, False


def available_images(n_items: int, img_dir: Path) -> np.ndarray:
    return np.array([image_path(img_dir, i).exists() for i in range(n_items)])


def load_clip(device="cpu"):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_TAG, device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(CLIP_ARCH)


@torch.no_grad()
def encode_images(fn, transform, n_items: int, img_dir: Path, dim: int, device="cpu", batch: int = 128,
                  workers: int = 4) -> tuple[np.ndarray, np.ndarray]:
    has = available_images(n_items, img_dir)
    out = np.zeros((n_items, dim), np.float32)
    items = np.flatnonzero(has)
    dl = DataLoader(ItemImages(items, img_dir, transform), batch_size=batch, num_workers=workers)
    for x, ids, ok in tqdm(dl, desc="images"):
        e = fn(x.to(device)).float().cpu().numpy()
        out[ids.numpy()[ok.numpy()]] = e[ok.numpy()]
        has[ids.numpy()[~ok.numpy()]] = False
    return out, has


def encode_clip_images(n_items, img_dir, device="cpu", **kw):
    model, preprocess, _ = load_clip(device)
    e, has = encode_images(model.encode_image, preprocess, n_items, img_dir, 512, device, **kw)
    e[has] = l2n(e[has])
    return e, has


@torch.no_grad()
def encode_clip_text(texts: list[str], device="cpu", batch: int = 256) -> np.ndarray:
    model, _, tok = load_clip(device)
    out = []
    for s in tqdm(range(0, len(texts), batch), desc="clip text"):
        out.append(model.encode_text(tok(texts[s : s + batch]).to(device)).float().cpu().numpy())
    return l2n(np.concatenate(out))


def resnet50_trunk(device="cpu"):
    import torchvision

    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Identity()
    return m.to(device).eval()


def resnet_transform(train: bool = False):
    from torchvision import transforms as T

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    return T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])


def encode_resnet(n_items, img_dir, device="cpu", **kw):
    m = resnet50_trunk(device)
    return encode_images(m, resnet_transform(), n_items, img_dir, 2048, device, **kw)
