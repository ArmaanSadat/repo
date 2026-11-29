"""Ablation: CNN vs CNN+BiLSTM vs CNN+BiLSTM+attention under identical data, preprocessing,
training budget and evaluation protocol (framework sec. 6). Multiple seeds give a spread, so a
difference smaller than seed noise is not reported as an improvement.

  python -m src.evaluation.ablation --config configs/experiments/expA_official.yaml \
      --manifest data/manifest.csv --out experiments/ablation_A --seeds 1337 2024 7
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd

from ..data.manifest import load_manifest
from ..training.train import run_experiment
from ..utils import load_config

MODELS = ("cnn", "cnn_bilstm", "cnn_bilstm_attn")


def run_ablation(cfg: dict, manifest: pd.DataFrame, out_dir, seeds=(1337,), models=MODELS, log=print) -> pd.DataFrame:
    out_dir = Path(out_dir)
    rows = []
    for model in models:
        for seed in seeds:
            c = copy.deepcopy(cfg)
            c["model"]["name"] = model
            c["training"]["seed"] = seed
            res = run_experiment(c, manifest, out_dir / f"{model}_seed{seed}", log=log)
            row = {"model": model, "seed": seed, "params": res["params"]["trainable"],
                   "dev_eer": res["dev"]["eer"], "train_seconds": res["train_seconds"]}
            for name, m in res["tests"].items():
                row[f"{name}_eer"] = m.get("eer")
                row[f"{name}_auc"] = m.get("roc_auc")
                row[f"{name}_f1"] = m.get("f1")
                row[f"{name}_ece"] = m.get("ece")
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "ablation_runs.csv", index=False)
    metric_cols = [c for c in tab.columns if c not in ("model", "seed")]
    agg = tab.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(out_dir / "ablation_summary.csv")
    (out_dir / "ablation_summary.md").write_text(agg.round(4).to_markdown() if _has_tabulate() else agg.round(4).to_string())
    return agg


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1337])
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    agg = run_ablation(load_config(a.config, a.set), load_manifest(a.manifest), a.out, a.seeds, a.models)
    print(agg.round(4).to_string())
    print("\nIf a more complex model does not beat the baseline by more than seed-to-seed spread, "
          "report that result rather than the fancier model (framework sec. 6).")


if __name__ == "__main__":
    main()
