# Serving image (CPU). Training happens outside the container; this image only needs the trained artifacts,
# which are mounted at runtime:  ./data/processed -> /app/data/processed,  ./artifacts -> /app/artifacts
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MMREC_DEVICE=cpu HF_HOME=/app/.cache/hf TORCH_HOME=/app/.cache/torch
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# bake the pretrained weights the API loads lazily (CLIP for search, MiniLM for CNN-side text queries,
# ResNet-50 ImageNet trunk under the fine-tuned layer4), so the first request does not download anything
RUN python -c "import open_clip; open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')" \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && python -c "import torchvision; torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)"

COPY mmrec ./mmrec
COPY scripts ./scripts

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "mmrec.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
