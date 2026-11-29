# Serves the AudioGuard API + UI. Mount a research-trained checkpoint; never bake data into the image.
#   docker build -t audioguard .
#   docker run -p 8000:8000 -v $PWD/experiments/expA:/models:ro -e AUDIOGUARD_CKPT=/models/best.pt audioguard
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only torch keeps the image small; remove the index flag if you need CUDA.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY backend ./backend
COPY frontend ./frontend
COPY configs ./configs
RUN useradd -m app && chown -R app /app
USER app
ENV AUDIOGUARD_CKPT=/models/best.pt
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["python", "-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
