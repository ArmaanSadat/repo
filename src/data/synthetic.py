"""Synthetic stand-in corpus for smoke tests and CI.

This is NOT speech and NOT a research dataset. It exists only so every stage of the
pipeline (manifest -> splits -> training -> evaluation -> robustness -> API) can be run and
unit-tested without downloading ASVspoof / WaveFake. Each "source utterance" has one
bona fide clip and one fake per synthetic generator (gen_a, gen_b, gen_c), mimicking
WaveFake's structure. The generators leave deliberately different artefacts so a
held-out-generator experiment is non-trivial. Results on it say nothing about real speech.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .manifest import make_frame
from .splits import generator_holdout_split

SR = 16000
GENERATORS = ("gen_a", "gen_b", "gen_c")


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, mode="same")


def _bandpass_noise(rng, n: int, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    sos = signal.butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, rng.standard_normal(n))


def make_bonafide(seed: int, dur: float, f0: float, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Speech-like signal: vibrato harmonic source, syllabic envelope, breath noise.
    Returns (signal, envelope) so artefacts can follow the same envelope."""
    rng = np.random.default_rng(seed)
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * rng.uniform(0.5, 1.5) * t + rng.uniform(0, 6.28))
              + 0.1 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6.28)))
    phase = 2 * np.pi * np.cumsum(f) / sr
    sig = np.zeros(n)
    k = 1
    while k * f0 * 1.3 < sr / 2 - 500 and k <= 40:
        sig += k ** -1.1 * np.sin(k * phase + rng.uniform(0, 6.28))
        k += 1
    rate = rng.uniform(3, 5)
    env = np.clip(np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28)) + 0.3, 0, None)
    env = _smooth(env / env.max(), 400)
    sig = sig / np.abs(sig).max() * env
    breath = _bandpass_noise(rng, n, 1000, 7000) * 0.03 * (0.3 + env)
    return (0.5 * sig + breath).astype(np.float32), env.astype(np.float32)


def apply_generator(x: np.ndarray, env: np.ndarray, gen: str, seed: int, sr: int = SR) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / sr
    if gen == "gen_a":     # vocoder buzz at ~6.5 kHz, cleaner (less breath) signal
        buzz = 0.02 * np.sin(2 * np.pi * rng.uniform(6300, 6700) * t) * (0.3 + env)
        y = 0.97 * x + buzz
    elif gen == "gen_b":   # band-limited vocoder with soft compression
        sos = signal.butter(6, 5000, btype="low", fs=sr, output="sos")
        y = np.tanh(2.0 * signal.sosfilt(sos, x)) / 2.0
    elif gen == "gen_c":   # coarse quantisation + spectral notch (held-out in experiment C)
        y = np.round(x * 2 ** 6) / 2 ** 6
        sos = signal.butter(2, [2800, 3200], btype="bandstop", fs=sr, output="sos")
        y = signal.sosfilt(sos, y)
    else:
        raise ValueError(gen)
    return y.astype(np.float32)


def _write(path: Path, x: np.ndarray, sr: int = SR) -> None:
    x = x / (np.abs(x).max() + 1e-9) * 0.7  # peak-normalise: no loudness shortcut
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr, subtype="PCM_16")


def build_synthetic_corpus(root: str | Path, n_sources: int = 60, seed: int = 0, holdout=("gen_c",)):
    """Write wav files under ``root`` and return a manifest with generator-held-out partitions."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_sources):
        dur = float(rng.uniform(2.5, 4.5))
        spk = f"spk{i % 10}"
        f0 = 90 + 12 * (i % 10)
        sid = f"syn:{i:04d}"
        x, env = make_bonafide(seed * 100000 + i, dur, f0)
        p = root / "bonafide" / f"{i:04d}.wav"
        _write(p, x)
        rows.append(dict(audio_path=str(p), dataset="Synthetic", label="bonafide", original_label="real",
                         speaker_id=spk, source_id=sid, generator_id="", language="en",
                         partition="unassigned", license="n/a (synthetic)", provenance="src.data.synthetic"))
        for g in GENERATORS:
            y = apply_generator(x, env, g, seed * 100000 + i + 7)
            p = root / g / f"{i:04d}.wav"
            _write(p, y)
            rows.append(dict(audio_path=str(p), dataset="Synthetic", label="spoof", original_label="generated",
                             speaker_id=spk, source_id=sid, generator_id=g, language="en",
                             partition="unassigned", license="n/a (synthetic)", provenance="src.data.synthetic"))
    df = make_frame(rows)
    return generator_holdout_split(df, list(holdout), seed=seed + 1)


def main() -> None:
    import argparse
    from .manifest import add_audio_info, save_manifest

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/synthetic")
    ap.add_argument("--n-sources", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic_manifest.csv")
    a = ap.parse_args()
    df = add_audio_info(build_synthetic_corpus(a.root, a.n_sources, a.seed))
    save_manifest(df, a.out)
    print(df.groupby(["partition", "label"]).size())


if __name__ == "__main__":
    main()
