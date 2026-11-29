import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import backend.app as appmod


def wav_bytes(seconds=2.0, sr=16000, fmt="WAV", subtype="PCM_16", channels=1, seed=0):
    x = (np.random.default_rng(seed).standard_normal((int(seconds * sr), channels)) * 0.1).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, x if channels > 1 else x[:, 0], sr, format=fmt, subtype=subtype)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(trained):
    out, _ = trained
    appmod.CKPT = str(out / "best.pt")
    appmod.MAX_BYTES = 2 * 1024 * 1024
    appmod.MAX_SECONDS = 20.0
    with TestClient(appmod.app) as c:
        yield c


def post(client, path, data, name="a.wav"):
    return client.post(path, files={"file": (name, data, "application/octet-stream")})


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "error": None}
    info = client.get("/model-info").json()
    assert info["expected_sample_rate"] == 16000 and "wav" in info["supported_formats"]
    assert info["calibrated"] is True and "forensic" in info["notice"]


def test_predict_valid_wav(client):
    r = post(client, "/predict", wav_bytes())
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["label"] in ("bonafide", "spoof") and 0 <= j["spoof_probability"] <= 1
    assert j["format"] == "wav" and abs(j["duration_seconds"] - 2.0) < 0.01
    assert len(j["windows"]) >= 1 and j["probability_is_calibrated"] is True


def test_predict_accepts_other_rates_channels_and_flac(client):
    assert post(client, "/predict", wav_bytes(sr=44100, channels=2)).status_code == 200
    assert post(client, "/predict", wav_bytes(fmt="FLAC")).json()["format"] == "flac"
    assert post(client, "/predict", wav_bytes(seconds=0.3)).status_code == 200  # shorter than a window


def test_filename_extension_is_not_trusted(client):
    assert post(client, "/predict", wav_bytes(), name="evil.exe").status_code == 200
    r = post(client, "/predict", b"MZ\x90\x00 this is not audio", name="song.wav")
    assert r.status_code == 415 and r.json()["detail"]["code"] == "unsupported_format"


def test_corrupt_audio_rejected(client):
    r = post(client, "/predict", wav_bytes()[:30])
    assert r.status_code == 400 and r.json()["detail"]["code"] == "corrupt_audio"
    r = post(client, "/predict", b"RIFF" + b"\x00" * 200)
    assert r.status_code == 400


def test_empty_oversize_and_too_long(client):
    assert post(client, "/predict", b"").status_code == 400
    r = post(client, "/predict", wav_bytes(seconds=40, sr=16000))  # > 2 MB and > 20 s
    assert r.status_code == 413
    small_but_long = wav_bytes(seconds=30, sr=4000, subtype="PCM_16")  # ~240 KB, 30 s
    r = post(client, "/predict", small_but_long)
    assert r.status_code == 413 and r.json()["detail"]["code"] == "too_long"


def test_analyze_payload(client):
    r = post(client, "/analyze?explain=true", wav_bytes(seconds=3))
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["waveform_peaks"]) > 10
    s = j["spectrogram"]
    assert len(s["data"]) == s["n_freq"] and len(s["data"][0]) == s["n_cols"]
    assert j["attention"] and abs(sum(j["attention"][0]["weights"]) - 1) < 1e-3
    assert "gradcam" in j and any("not" in n.lower() for n in j["notes"])
    gc = j["gradcam"]  # regression: n_cols used to describe the un-downsampled map, not the data sent
    assert len(gc["data"]) == gc["n_freq"] and all(len(r) == gc["n_cols"] for r in gc["data"])
    assert gc["window_seconds"] > 0


def test_missing_file_field_is_422(client):
    assert client.post("/predict").status_code == 422


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "AudioGuard" in r.text


def test_503_when_model_missing(tmp_path):
    old = appmod.CKPT
    appmod.CKPT = str(tmp_path / "nope.pt")
    try:
        with TestClient(appmod.app) as c:
            assert c.get("/health").json()["status"] == "degraded"
            assert post(c, "/predict", wav_bytes()).status_code == 503
    finally:
        appmod.CKPT = old
