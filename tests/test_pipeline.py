import copy
import json

import pandas as pd
import pytest
import torch

from src.evaluation.robustness import make_corrupted_copies, run_robustness
from src.models.checkpoint import load_checkpoint
from src.training.dataset import score_manifest
from src.training.train import run_experiment


def test_training_produces_frozen_threshold_and_reports(trained):
    out, res = trained
    for f in ("best.pt", "results.json", "train_log.csv", "config.snapshot.yaml", "env.json"):
        assert (out / f).exists(), f
    model, ckpt = load_checkpoint(out / "best.pt")
    assert ckpt["threshold"] is not None and ckpt["cfg"]["model"]["name"] == "cnn_bilstm_attn"
    assert set(res["tests"]) == {"seen_generators", "unseen_generator"}
    for m in res["tests"].values():
        assert 0 <= m["accuracy"] <= 1 and m["threshold"] == pytest.approx(ckpt["threshold"])
    assert (out / "scores_seen_generators.csv").exists()


def test_scoring_is_deterministic_and_matches_batched_windows(trained, corpus):
    out, _ = trained
    model, ckpt = load_checkpoint(out / "best.pt")
    df = corpus[corpus["partition"] == "test_seen"]
    a = score_manifest(model, df, ckpt["cfg"], "cpu")
    b = score_manifest(model, df, ckpt["cfg"], "cpu", batch_size=3)
    assert a["score"].tolist() == pytest.approx(b["score"].tolist(), abs=1e-4)
    assert (a["n_windows"] >= 1).all()


def test_external_corpus_cannot_be_used_for_training(corpus, tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["data"]["never_train"] = ["Synthetic"]
    with pytest.raises(ValueError, match="reserved for external evaluation"):
        run_experiment(cfg, corpus, tmp_path / "x", log=lambda *_: None)


def test_train_dev_overlap_is_rejected(corpus, tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["experiment"]["dev"] = cfg["experiment"]["train"]
    with pytest.raises(ValueError, match="both train and dev"):
        run_experiment(cfg, corpus, tmp_path / "y", log=lambda *_: None)


def test_same_seed_reproduces_training(corpus, tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["training"]["epochs"] = 1
    cfg["augmentation"]["enabled"] = False
    a = run_experiment(cfg, corpus, tmp_path / "a", log=lambda *_: None)
    b = run_experiment(cfg, corpus, tmp_path / "b", log=lambda *_: None)
    assert a["dev"]["eer"] == b["dev"]["eer"]
    sa = pd.read_csv(tmp_path / "a" / "scores_seen_generators.csv")["score"]
    sb = pd.read_csv(tmp_path / "b" / "scores_seen_generators.csv")["score"]
    assert sa.tolist() == pytest.approx(sb.tolist(), abs=1e-4)


def test_robustness_makes_copies_and_leaves_originals_alone(trained, corpus, tmp_path):
    out, _ = trained
    model, ckpt = load_checkpoint(out / "best.pt")
    df = corpus[corpus["partition"] == "test_seen"].reset_index(drop=True)
    before = [open(p, "rb").read() for p in df["audio_path"][:3]]
    cor = make_corrupted_copies(df, "noise_snr10", tmp_path / "w", 16000)
    assert (cor["audio_path"] != df["audio_path"]).all() and (cor["original_audio_path"] == df["audio_path"]).all()
    assert [open(p, "rb").read() for p in df["audio_path"][:3]] == before
    tab = run_robustness(model, ckpt, df, "cpu", tmp_path / "w2", tmp_path / "rob", ["noise_snr0", "lowpass_4k"])
    assert list(tab["condition"]) == ["clean", "noise_snr0", "lowpass_4k"]
    assert (tmp_path / "rob" / "robustness_eer.png").exists()
