"""AudioGuard FastAPI service.

  AUDIOGUARD_CKPT=experiments/expA/best.pt uvicorn backend.app:app --port 8000

Env: AUDIOGUARD_CKPT, AUDIOGUARD_MAX_MB (20), AUDIOGUARD_MAX_SECONDS (120),
     AUDIOGUARD_MAX_CONCURRENT (2), AUDIOGUARD_DEVICE (cpu).
Uploads are decoded in memory (never written to disk or executed); the container is identified by
magic bytes, not the filename; size and duration are limited before heavy processing.
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.inference import Detector, InputError, SUPPORTED_FORMATS

ROOT = Path(__file__).resolve().parents[1]
CKPT = os.environ.get("AUDIOGUARD_CKPT", str(ROOT / "experiments" / "best.pt"))
MAX_BYTES = int(float(os.environ.get("AUDIOGUARD_MAX_MB", "20")) * 1024 * 1024)
MAX_SECONDS = float(os.environ.get("AUDIOGUARD_MAX_SECONDS", "120"))
MAX_CONCURRENT = int(os.environ.get("AUDIOGUARD_MAX_CONCURRENT", "2"))
DEVICE = os.environ.get("AUDIOGUARD_DEVICE", "cpu")

@asynccontextmanager
async def lifespan(_app):
    _load()
    yield


app = FastAPI(title="AudioGuard", version="0.1.0", lifespan=lifespan,
              description="Audio deepfake / voice-cloning detection research prototype. "
                          "Scores are statistical estimates, not forensic proof.")
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
_state: dict = {"detector": None, "error": None}


def _load() -> None:
    try:
        _state["detector"] = Detector(CKPT, DEVICE, MAX_SECONDS)  # model loaded ONCE
        _state["error"] = None
    except Exception as e:  # noqa: BLE001
        _state["detector"], _state["error"] = None, f"{type(e).__name__}: {e}"


def _detector() -> Detector:
    d = _state["detector"]
    if d is None:
        raise HTTPException(503, detail={"code": "model_unavailable", "message": _state["error"] or "model not loaded"})
    return d


@app.exception_handler(InputError)
async def input_error_handler(_, exc: InputError):
    return JSONResponse(status_code=exc.status, content={"detail": {"code": exc.code, "message": exc.message}})


async def _read_upload(file: UploadFile) -> bytes:
    buf = bytearray()
    while chunk := await file.read(1 << 20):
        buf += chunk
        if len(buf) > MAX_BYTES:
            raise InputError("too_large", f"file exceeds {MAX_BYTES // (1024 * 1024)} MB limit", 413)
    if not buf:
        raise InputError("empty_file", "uploaded file is empty")
    return bytes(buf)


def _run_sync(fn):
    if not _slots.acquire(timeout=5):
        raise HTTPException(503, detail={"code": "busy", "message": "server busy, retry shortly"})
    try:
        return fn()
    except InputError:
        raise
    except Exception as e:  # noqa: BLE001 - model failures must not leak internals
        raise HTTPException(500, detail={"code": "inference_failed", "message": type(e).__name__}) from e
    finally:
        _slots.release()


async def _run(fn):
    """Run blocking decode / inference off the event loop so /health stays responsive under load."""
    return await run_in_threadpool(_run_sync, fn)


@app.get("/health")
def health():
    ok = _state["detector"] is not None
    return {"status": "ok" if ok else "degraded", "model_loaded": ok, "error": _state["error"]}


@app.get("/model-info")
def model_info():
    return _detector().info()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Recording-level prediction."""
    d = _detector()
    data = await _read_upload(file)

    def work():
        wav, meta = d.decode(data)
        return {**meta, **d.predict(wav), "model_version": d.version}
    return await _run(work)


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), explain: bool = Query(False, description="add Grad-CAM (CNN models)")):
    """Detailed analysis: window scores, waveform peaks, spectrogram, attention (+ Grad-CAM)."""
    d = _detector()
    data = await _read_upload(file)

    def work():
        wav, meta = d.decode(data)
        return {**meta, **d.analyze(wav, explain=explain), "model_version": d.version}
    return await _run(work)


FRONTEND = ROOT / "frontend"
if FRONTEND.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")
