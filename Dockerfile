FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
RUN apt-get update && apt-get install -y --no-install-recommends make fonts-dejavu-core libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt requirements-vlm.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-vlm.txt
COPY . .
# Weights for the frozen backbone are fetched at build time so inference can run with --network none.
RUN python -c "import timm; timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True)" || \
    echo "backbone download skipped (no network at build time)"
CMD ["make", "submit"]
