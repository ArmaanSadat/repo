"""Regression tests for the review fixes and additions (augmentation RNG, bootstrap CI, report,
WaveFake Common Voice folder, non-blocking API, unreadable training files)."""
import io
import threading
import time
import warnings

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from src.data import adapters
from src.evaluation.report import collect, to_markdown
from src.preprocessing.audio import AudioLoadError
from src.training.dataset import ClipDataset
from src.training.metrics import bootstrap_eer_ci, compute_eer
from src.utils import load_config


def _train_ds(corpus, p=1.0):
    cfg = load_config()
    cfg["augmentation"].update(enabled=True, p=p)
    return ClipDataset(corpus[corpus["partition"] == "train"].reset_index(drop=True), cfg, train=True)


@pytest.mark.parametrize("workers", [0, 2])
def test_training_crops_and_augmentation_change_between_epochs(corpus, workers):
    """Regression: with num_workers=0 the RNG used to be identical every epoch."""
    dl = DataLoader(_train_ds(corpus), batch_size=4, shuffle=False, num_workers=workers)
    a, b = next(iter(dl))[0], next(iter(dl))[0]
    assert not torch.equal(a, b)


def test_training_is_reproducible_under_global_seed(corpus):
    ds = _train_ds(corpus)
    torch.manual_seed(5)
    a = ds[0][0]
    torch.manual_seed(5)
    b = ds[0][0]
    assert torch.equal(a, b)


def test_unreadable_training_file_is_skipped_but_eval_fails_loudly(corpus, tmp_path):
    df = corpus[corpus["partition"] == "train"].reset_index(drop=True).copy()
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    df.loc[0, "audio_path"] = str(bad)
    cfg = load_config()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        wav, _ = ClipDataset(df, cfg, train=True)[0]
    assert wav.numel() > 0 and any("unreadable" in str(x.message) for x in w)
    with pytest.raises(AudioLoadError):
        ClipDataset(df, cfg, train=False)[0]


def test_bootstrap_ci_brackets_point_estimate_and_is_seeded():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    s = y + rng.standard_normal(600)
    eer = compute_eer(y, s)[0]
    lo, hi = bootstrap_eer_ci(y, s, 100, seed=1)
    assert lo <= eer <= hi and hi - lo > 0
    assert (lo, hi) == bootstrap_eer_ci(y, s, 100, seed=1)
    assert np.isnan(bootstrap_eer_ci([1, 1], [0.1, 0.2])[0])


def test_results_report_flags_synthetic_runs(trained, tmp_path):
    out, _ = trained
    df = collect(out.parent)
    assert len(df) >= 2 and df["SYNTHETIC"].all() and (df["EER_95CI"] != "—").all()
    md = to_markdown(df, out.parent)
    assert "SYNTHETIC" in md and "plumbing only" in md
    assert "No results.json" in to_markdown(collect(tmp_path), tmp_path)


def test_wavefake_common_voice_folder_does_not_share_ljspeech_groups(tmp_path):
    for d, stem in (("ljspeech_melgan", "LJ001-0001_gen"), ("common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech", "LJ001-0001_gen")):
        (tmp_path / d).mkdir()
        sf.write(str(tmp_path / d / f"{stem}.wav"), np.zeros(1600, dtype="float32"), 16000)
    df = adapters.wavefake_generated(tmp_path)
    ids = dict(zip(df["generator_id"], df["source_id"]))
    assert ids["ljspeech_melgan"] == "ljspeech:LJ001-0001"
    assert ids["common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech"].startswith("commonvoice:")


def test_health_stays_responsive_while_inference_is_running(trained, monkeypatch):
    """Regression: inference used to run on the event loop and block every other request."""
    import backend.app as appmod
    from fastapi.testclient import TestClient
    out, _ = trained
    monkeypatch.setattr(appmod, "CKPT", str(out / "best.pt"))
    buf = io.BytesIO()
    sf.write(buf, np.random.default_rng(0).standard_normal(16000).astype("float32") * 0.1, 16000, format="WAV")
    with TestClient(appmod.app) as c:
        d = appmod._state["detector"]
        real = d.predict
        monkeypatch.setattr(d, "predict", lambda wav: (time.sleep(1.0), real(wav))[1])
        res = {}
        t = threading.Thread(target=lambda: res.update(r=c.post("/predict", files={"file": ("a.wav", buf.getvalue())})))
        t.start()
        time.sleep(0.3)
        t0 = time.time()
        assert c.get("/health").status_code == 200
        assert time.time() - t0 < 0.5
        t.join()
        assert res["r"].status_code == 200
