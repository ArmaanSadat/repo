import numpy as np
import pytest
import soundfile as sf
import torch

from src.preprocessing.audio import (AudioLoadError, fix_length, load_audio, window_starts,
                                     windows_from_wave)
from src.preprocessing.augment import ROBUST_CONDITIONS, available_conditions, random_augment
from src.preprocessing.features import Frontend
from src.utils import load_config


def test_load_resamples_and_mixes_to_mono(tmp_path):
    x = np.random.default_rng(0).standard_normal((8000, 2)).astype("float32") * 0.1
    sf.write(tmp_path / "a.wav", x, 8000)
    wav, sr = load_audio(tmp_path / "a.wav", 16000)
    assert sr == 8000 and wav.ndim == 1 and abs(wav.numel() - 16000) <= 2


def test_load_errors(tmp_path):
    (tmp_path / "bad.wav").write_bytes(b"not audio at all")
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "bad.wav", 16000)
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "missing.wav", 16000)


def test_fix_length_modes():
    w = torch.arange(100.0)
    assert fix_length(w, 40, "start").tolist() == list(range(40))
    assert fix_length(w, 40, "center")[0] == 30
    r = fix_length(w, 40, "random", np.random.default_rng(0))
    assert r.numel() == 40 and (r[1:] - r[:-1] == 1).all()
    short = fix_length(torch.arange(3.0), 10)
    assert short.numel() == 10 and short[3] == 0  # tiled


def test_windows_cover_recording_and_are_capped():
    assert window_starts(100, 200, 8) == [0]
    s = window_starts(1000, 100, 4)
    assert len(s) == 4 and s[0] == 0 and s[-1] == 900
    w, starts = windows_from_wave(torch.randn(50), 100, 4)
    assert w.shape == (1, 100)


@pytest.mark.parametrize("kind", ["logmel", "lfcc"])
def test_frontend_shapes_and_gain_invariance(kind):
    cfg = load_config()
    cfg["features"]["type"] = kind
    fe = Frontend(cfg["features"], 16000)
    x = torch.randn(2, 32000)
    y = fe(x)
    assert y.shape[0] == 2 and y.shape[1] == 1 and y.shape[2] == fe.n_freq and y.shape[3] == 201
    assert torch.isfinite(y).all()
    # utterance normalisation removes overall gain as a cue
    assert torch.allclose(fe(x), fe(x * 0.1), atol=1e-3)


def test_augmentations_keep_length_and_finite():
    rng = np.random.default_rng(0)
    w = torch.randn(16000) * 0.1
    for name in available_conditions():
        out = ROBUST_CONDITIONS[name](w, 16000, rng)
        assert out.shape == w.shape and torch.isfinite(out).all(), name
    cfg = {"enabled": True, "p": 1.0, "ops": ["noise", "reverb", "gain", "lowpass", "resample", "mulaw"]}
    for _ in range(12):
        assert random_augment(w, 16000, rng, cfg).shape == w.shape
    assert torch.equal(random_augment(w, 16000, rng, {"enabled": False}), w)


def test_noise_snr_is_accurate():
    rng = np.random.default_rng(0)
    w = torch.randn(64000) * 0.1
    noisy = ROBUST_CONDITIONS["noise_snr10"](w, 16000, rng)
    snr = 10 * torch.log10(w.pow(2).mean() / (noisy - w).pow(2).mean())
    assert abs(snr.item() - 10) < 0.3
