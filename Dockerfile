# AI Growth Assistant: production image (CPU only).
# Works on Hugging Face Spaces (Docker), Render, Railway, Fly.io, Cloud Run.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache \
    PORT=7860

# Run as a non-root user (uid 1000 is what Hugging Face Spaces expects)
RUN useradd -m -u 1000 app
WORKDIR /app

# CPU-only torch first: about 200 MB instead of 2 GB+ with CUDA
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake both models into the image (PyTorch weights only, no TF/Flax copies) so a cold start downloads nothing.
# Done as the app user so no layer has to be re-owned (a recursive chown would copy 1 GB again).
RUN mkdir -p /app && chown app:app /app
USER app
RUN python -c "from huggingface_hub import snapshot_download as d; \
d('sentence-transformers/all-MiniLM-L6-v2', allow_patterns=['*.json','*.txt','model.safetensors','1_Pooling/*']); \
d('cardiffnlp/twitter-roberta-base-sentiment-latest', allow_patterns=['*.json','*.txt','pytorch_model.bin'])"
# Models are in the image now: never call the Hub at runtime (no slow retries if it's unreachable)
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY --chown=app:app . .

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}/_stcore/health')"

# GROQ_API_KEY comes from the host's secret settings, never from the image
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
