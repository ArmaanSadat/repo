"""Evaluate a trained checkpoint on any manifest slice, using the checkpoint's frozen
dev-chosen threshold (the test set is never used to pick a threshold).

  python -m src.evaluation.evaluate --ckpt experiments/expA/best.pt --manifest data/manifest.csv \
      --filter dataset=InTheWild --name itw --out experiments/expA/external
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data.manifest import load_manifest
from ..models.checkpoint import load_checkpoint
from ..training.train import evaluate_sets, pick_device
from ..utils import to_builtin


def parse_filter(items: list[str]) -> dict:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = v.split(",")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--filter", nargs="*", default=[], help="col=val[,val] conditions")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = pick_device()
    model, ckpt = load_checkpoint(a.ckpt, device)
    if ckpt.get("threshold") is None:
        raise SystemExit("checkpoint has no dev-chosen threshold; train with src.training.train first")
    df = load_manifest(a.manifest)
    res = evaluate_sets(model, a.ckpt, {a.name: parse_filter(a.filter)}, df, ckpt["cfg"], device,
                        Path(a.out), ckpt["threshold"], ckpt.get("calibration"))
    Path(a.out, f"results_{a.name}.json").write_text(json.dumps(to_builtin(res), indent=2))
    print(json.dumps(to_builtin(res), indent=2))


if __name__ == "__main__":
    main()
