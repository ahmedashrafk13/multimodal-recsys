# Hugging Face Spaces image (Docker SDK). Same app as the root Dockerfile, with the trained artifacts baked in,
# the non-root user Spaces requires, and port 7860. Built from the staging folder made by scripts/deploy_space.py.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MMREC_DEVICE=cpu MMREC_DATA=/home/user/app/data MMREC_ARTIFACTS=/home/user/app/artifacts \
    HF_HOME=/home/user/.cache/hf TORCH_HOME=/home/user/.cache/torch
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements.txt

RUN python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')" \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && python -c "import torchvision; torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)"

COPY --chown=user . .

EXPOSE 7860
CMD ["uvicorn", "mmrec.serving.app:app", "--host", "0.0.0.0", "--port", "7860"]
