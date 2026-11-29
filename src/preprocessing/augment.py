"""Waveform corruptions.

Two uses, deliberately kept separate (framework sec. 3): ``random_augment`` is applied to
TRAINING audio only; ``ROBUST_CONDITIONS`` define fixed corruptions used to build separate
robustness *test* copies. If a corruption type is used in both, the robustness result for
that type is no longer an "unseen condition" test - the default training ops therefore
exclude resample / lowpass / mu-law / mp3.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from .audio import resample


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean().sqrt().clamp(min=1e-8)


def add_noise(wav, sr, rng, snr_db: float, color: str = "white"):
    n = rng.standard_normal(wav.numel()).astype(np.float32)
    if color == "pink":
        spec = np.fft.rfft(n)
        f = np.maximum(np.arange(len(spec)), 1)
        n = np.fft.irfft(spec / np.sqrt(f), n=wav.numel()).astype(np.float32)
    noise = torch.from_numpy(n)
    noise = noise / _rms(noise) * _rms(wav) / (10 ** (snr_db / 20))
    return wav + noise


def reverb(wav, sr, rng, rt60: float = 0.4):
    n = max(int(rt60 * sr), 16)
    t = torch.arange(n, dtype=torch.float32)
    rir = torch.from_numpy(rng.standard_normal(n).astype(np.float32)) * torch.exp(-6.9 * t / n)
    rir[0] = 1.0
    rir = rir / rir.norm()
    out = AF.fftconvolve(wav, rir)[: wav.numel()]
    return out / _rms(out) * _rms(wav)


def gain(wav, sr, rng, db: float = 0.0):
    return (wav * 10 ** (db / 20)).clamp(-1, 1)


def lowpass(wav, sr, rng, cutoff: float = 4000.0):
    return AF.lowpass_biquad(AF.lowpass_biquad(wav, sr, cutoff), sr, cutoff)


def resample_roundtrip(wav, sr, rng, via_sr: int = 8000):
    return resample(resample(wav, sr, via_sr), via_sr, sr)[: wav.numel()]


def mulaw(wav, sr, rng, channels: int = 256):
    x = wav.clamp(-1, 1)
    return AF.mu_law_decoding(AF.mu_law_encoding(x, channels), channels)


def mp3(wav, sr, rng, bitrate: str = "64k"):
    """MP3 round-trip through ffmpeg (returns None if ffmpeg is unavailable)."""
    if shutil.which("ffmpeg") is None:
        return None
    with tempfile.TemporaryDirectory() as d:
        a, b, c = Path(d, "a.wav"), Path(d, "b.mp3"), Path(d, "c.wav")
        sf.write(str(a), wav.numpy(), sr, subtype="PCM_16")
        run = lambda *args: subprocess.run(args, check=True, capture_output=True)  # noqa: E731
        run("ffmpeg", "-y", "-i", str(a), "-b:a", bitrate, str(b))
        run("ffmpeg", "-y", "-i", str(b), "-ar", str(sr), str(c))
        out, _ = sf.read(str(c), dtype="float32")
        out = torch.from_numpy(out if out.ndim == 1 else out.mean(1))
    out = out[: wav.numel()]
    if out.numel() < wav.numel():
        out = torch.nn.functional.pad(out, (0, wav.numel() - out.numel()))
    return out


# --- training-time random augmentation (training data only) ---------------------------------
def _train_ops(snr_range):
    return {
        "noise": lambda w, sr, rng: add_noise(w, sr, rng, float(rng.uniform(*snr_range)),
                                              str(rng.choice(["white", "pink"]))),
        "reverb": lambda w, sr, rng: reverb(w, sr, rng, float(rng.uniform(0.2, 0.7))),
        "gain": lambda w, sr, rng: gain(w, sr, rng, float(rng.uniform(-12, 6))),
        "lowpass": lambda w, sr, rng: lowpass(w, sr, rng, float(rng.uniform(3500, 7000))),
        "resample": lambda w, sr, rng: resample_roundtrip(w, sr, rng, int(rng.choice([8000, 11025, 12000]))),
        "mulaw": lambda w, sr, rng: mulaw(w, sr, rng),
    }


def random_augment(wav, sr, rng, acfg: dict):
    if not acfg.get("enabled", False) or rng.random() >= acfg.get("p", 0.5):
        return wav
    ops = _train_ops(acfg.get("snr_db", [10, 30]))
    name = str(rng.choice(acfg.get("ops", ["noise"])))
    return ops[name](wav, sr, rng)


# --- fixed robustness-test conditions -------------------------------------------------------
ROBUST_CONDITIONS = {
    "noise_snr20": lambda w, sr, rng: add_noise(w, sr, rng, 20.0),
    "noise_snr10": lambda w, sr, rng: add_noise(w, sr, rng, 10.0),
    "noise_snr0": lambda w, sr, rng: add_noise(w, sr, rng, 0.0),
    "resample_8k": lambda w, sr, rng: resample_roundtrip(w, sr, rng, 8000),
    "lowpass_4k": lambda w, sr, rng: lowpass(w, sr, rng, 4000.0),
    "mulaw_8bit": lambda w, sr, rng: mulaw(w, sr, rng),
    "reverb_rt60_0.4": lambda w, sr, rng: reverb(w, sr, rng, 0.4),
    "mp3_64k": lambda w, sr, rng: mp3(w, sr, rng, "64k"),
}


def available_conditions() -> list[str]:
    return [k for k in ROBUST_CONDITIONS if k != "mp3_64k" or shutil.which("ffmpeg")]
