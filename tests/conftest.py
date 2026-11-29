import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.manifest import add_audio_info, load_manifest, save_manifest  # noqa: E402
from src.data.synthetic import build_synthetic_corpus  # noqa: E402
from src.training.train import run_experiment  # noqa: E402
from src.utils import load_config  # noqa: E402


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("syn")
    df = add_audio_info(build_synthetic_corpus(root / "wav", n_sources=24, seed=0))
    save_manifest(df, root / "manifest.csv")
    return load_manifest(root / "manifest.csv")


@pytest.fixture(scope="session")
def tiny_cfg():
    cfg = load_config(REPO / "configs" / "experiments" / "smoke_synthetic.yaml")
    cfg["training"].update(epochs=2, batch_size=8, patience=2)
    cfg["audio"].update(clip_seconds=1.5, max_windows=2)
    cfg["model"]["channels"] = [8, 8, 16, 16]
    cfg["model"]["lstm_hidden"] = 16
    return cfg


@pytest.fixture(scope="session")
def trained(corpus, tiny_cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    results = run_experiment(tiny_cfg, corpus, out, log=lambda *_: None)
    return out, results
