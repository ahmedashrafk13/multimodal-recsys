"""Stage and upload the live demo to a Hugging Face Space (Docker SDK).

    python scripts/deploy_space.py --space <hf-user>/multimodal-recsys [--dry-run]

Stages only what serving needs (code, processed data, content embeddings, the seed-0 models) into
build/hf_space/, then uploads that folder to the Space. Needs a Hugging Face token with write access
(`huggingface-cli login` or HF_TOKEN).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = "amazon_video_games"
STAGE = ROOT / "build" / "hf_space"

SPACE_README = """---
title: Multimodal Recommender
emoji: 🎮
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Two-tower, SASRec, LambdaMART and LinUCB, with CLIP vs CNN photo search
---

Live demo of [multimodal-recsys](https://github.com/{gh}/multimodal-recsys): upload a product photo and compare
CLIP (ViT) with a contrastively fine-tuned ResNet-50, search by description, or get recommendations for any
user of the Amazon Video Games dataset from the full four-stage pipeline. Runs on CPU. The first request after
the Space wakes up takes about a minute while the models load.
"""

CONTENT = ["text.npy", "clip_img.npy", "clip_txt.npy", "has_image.npy", "cnn_img.npy", "cnn_txt.npy",
           "resnet_contrastive.pt"]
MODELS = ["two_tower_best.pt", "two_tower_best.json", "sasrec.pt", "sasrec.json", "ranker.txt", "linucb.npz"]
PROCESSED = ["interactions.parquet", "items.parquet", "users.parquet", "split.json"]


def stage(gh_user: str) -> Path:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    shutil.copytree(ROOT / "mmrec", STAGE / "mmrec", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "requirements.txt", STAGE)
    shutil.copy(ROOT / "deploy" / "hf_space" / "Dockerfile", STAGE)
    (STAGE / "README.md").write_text(SPACE_README.replace("{gh}", gh_user), encoding="utf-8")
    groups = [(ROOT / "data" / "processed" / DS, STAGE / "data" / "processed" / DS, PROCESSED),
              (ROOT / "artifacts" / DS / "content", STAGE / "artifacts" / DS / "content", CONTENT),
              (ROOT / "artifacts" / DS / "models", STAGE / "artifacts" / DS / "models", MODELS)]
    for src, dst, names in groups:
        dst.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy(src / n, dst / n)
    size = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file())
    print(f"staged {STAGE} ({size / 2**20:.0f} MB)")
    return STAGE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space", required=True, help="<hf-user>/<space-name>")
    p.add_argument("--github-user", default="ahmedashrafk13")
    p.add_argument("--dry-run", action="store_true", help="stage only, do not upload")
    a = p.parse_args()
    folder = stage(a.github_user)
    if a.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(repo_id=a.space, repo_type="space", folder_path=str(folder),
                      commit_message="Deploy multimodal recommender demo")
    print(f"https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
