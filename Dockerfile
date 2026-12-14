FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/models \
    MODEL_FILE=onnx/model_int8.onnx

WORKDIR /app

COPY requirements-inference.txt ./
RUN pip install --no-cache-dir -r requirements-inference.txt

COPY bilge_onnx.py LICENSE NOTICE ./
COPY calibration/ ./calibration/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /app /models

USER appuser

VOLUME ["/models"]

CMD ["python", "-c", "import os; from bilge_onnx import BilgeOnnxEmbedder; e = BilgeOnnxEmbedder(os.environ['MODEL_DIR'], model_file=os.environ['MODEL_FILE']); emb = e.encode_query(['Bilge-embedding-1B ONNX kontrol']); print('Loaded:', e.model_path, 'shape:', emb.shape)"]
