"""Training loop + post-training protocol.

Protocol (framework sections 3-6):
  1. train on ``experiment.train``; early-stop on DEV EER (``experiment.dev``);
  2. choose the decision threshold and Platt calibration on DEV data only;
  3. evaluate every ``experiment.tests`` set ONCE with that frozen threshold.

Usage:
  python -m src.training.train --config configs/experiments/expA_official.yaml \
      --manifest data/manifest.csv --out experiments/expA_cnn_bilstm_attn \
      [--set model.name=cnn training.epochs=10]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from ..models.checkpoint import load_checkpoint, save_checkpoint, update_checkpoint
from ..models.networks import build_model, count_parameters
from ..utils import env_info, load_config, seed_everything, to_builtin
from ..data.manifest import load_manifest, select
from .dataset import ClipDataset, score_manifest
from .metrics import bootstrap_eer_ci, compute_eer, error_table, fit_platt, full_metrics


def pick_device(name: str | None = None) -> torch.device:
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def evaluate_sets(model, ckpt_path, tests: dict, df: pd.DataFrame, cfg: dict, device, out_dir: Path,
                  threshold: float, calibration: dict | None, num_workers: int = 0) -> dict:
    """Score each named test set with a frozen threshold; write scores, error tables, plots."""
    from ..evaluation.plots import plot_confusion, plot_roc, plot_score_hist

    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, filt in tests.items():
        sub = select(df, filt)
        if sub.empty:
            results[name] = {"error": "no rows match filter", "filter": filt}
            continue
        scored = score_manifest(model, sub, cfg, device, num_workers=num_workers)
        scored.drop(columns=["y"], errors="ignore").assign(y=sub["y"].to_numpy()).to_csv(
            out_dir / f"scores_{name}.csv", index=False)
        m = full_metrics(scored["y"], scored["score"], threshold, calibration)
        n_boot = int(cfg.get("evaluation", {}).get("bootstrap", 0))
        if n_boot:
            m["eer_ci95"] = list(bootstrap_eer_ci(scored["y"], scored["score"], n_boot))
        results[name] = m
        for col in ("generator_id", "language", "dataset"):
            if scored[col].nunique() > 1 or (scored[col] != "").any():
                tab = error_table(scored, threshold, [col])
                tab.to_csv(out_dir / f"errors_{name}_by_{col}.csv", index=False)
        plot_roc(scored["y"], scored["score"], out_dir / f"roc_{name}.png", title=f"{name} (EER={m['eer']:.3f})")
        plot_confusion(m, out_dir / f"confusion_{name}.png", title=name)
        plot_score_hist(scored["y"], scored["score"], threshold, out_dir / f"scores_hist_{name}.png", title=name)
    return results


def run_experiment(cfg: dict, manifest: pd.DataFrame, out_dir: str | Path, device=None, log=print) -> dict:
    exp = cfg.get("experiment")
    if not exp or "train" not in exp or "dev" not in exp:
        raise ValueError("config needs experiment.train and experiment.dev filters")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = cfg["training"]
    device = device or pick_device()
    seed_everything(t["seed"], t.get("deterministic", False))
    (out_dir / "config.snapshot.yaml").write_text(yaml.safe_dump(to_builtin(cfg), sort_keys=False))
    (out_dir / "env.json").write_text(json.dumps(to_builtin(env_info()), indent=2))

    train_df = select(manifest, exp["train"])
    dev_df = select(manifest, exp["dev"])
    forbidden = set(train_df["dataset"]) & set(cfg["data"].get("never_train", [])) \
        | set(dev_df["dataset"]) & set(cfg["data"].get("never_train", []))
    if forbidden:
        raise ValueError(f"datasets {sorted(forbidden)} are reserved for external evaluation and "
                         f"must not be used for training or model selection")
    if train_df.empty or dev_df.empty:
        raise ValueError("train or dev selection is empty - check experiment filters / manifest")
    leak = set(train_df["audio_path"]) & set(dev_df["audio_path"])
    if leak:
        raise ValueError(f"{len(leak)} files appear in both train and dev")
    log(f"train: {len(train_df)} files ({train_df['y'].mean():.1%} spoof) | "
        f"dev: {len(dev_df)} files ({dev_df['y'].mean():.1%} spoof) | device={device}")

    model = build_model(cfg).to(device)
    params = count_parameters(model)
    log(f"model={cfg['model']['name']} params={params}")
    pos_weight = None
    n_pos, n_neg = int(train_df["y"].sum()), int((train_df["y"] == 0).sum())
    if t.get("class_weight") == "auto" and n_pos and n_neg:
        pos_weight = torch.tensor([n_neg / n_pos], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"]) if t["scheduler"] == "cosine" else None
    use_amp = bool(t.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    g = torch.Generator().manual_seed(t["seed"])
    dl = DataLoader(ClipDataset(train_df, cfg, train=True), batch_size=t["batch_size"], shuffle=True,
                    num_workers=t["num_workers"], drop_last=len(train_df) > t["batch_size"], generator=g)

    best_path = out_dir / "best.pt"
    best_eer, bad_epochs, history = float("inf"), 0, []
    t0 = time.time()
    # --- optional resume (for low-resource machines that must train in short chunks) ----------
    state_path = out_dir / "last_state.pt"
    start_epoch, ran = 1, 0
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        if sched and st.get("sched"):
            sched.load_state_dict(st["sched"])
        best_eer, bad_epochs, history, start_epoch = st["best_eer"], st["bad_epochs"], st["history"], st["epoch"] + 1
        torch.manual_seed(t["seed"] + st["epoch"])
        log(f"resumed after epoch {st['epoch']}")
    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        losses = []
        for wav, y in dl:
            wav, y = wav.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = loss_fn(model(wav).float(), y)
            scaler.scale(loss).backward()
            if t.get("grad_clip"):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        if sched:
            sched.step()
        dev = score_manifest(model, dev_df, cfg, device, num_workers=t["num_workers"],
                             max_windows=t.get("dev_max_windows", 1))
        eer, _ = compute_eer(dev["y"], dev["score"])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_eer": eer,
               "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}
        history.append(row)
        log(json.dumps(row))
        if eer < best_eer - 1e-6:
            best_eer, bad_epochs = eer, 0
            save_checkpoint(best_path, model, cfg, {"epoch": epoch, "dev_eer_training": eer})
        else:
            bad_epochs += 1
            if bad_epochs >= t["patience"]:
                log(f"early stopping at epoch {epoch}")
                break
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict() if sched else None,
                    "epoch": epoch, "best_eer": best_eer, "bad_epochs": bad_epochs, "history": history}, state_path)
        ran += 1
        if t.get("stop_after_epochs") and ran >= t["stop_after_epochs"] and epoch < t["epochs"]:
            log(f"PAUSED after epoch {epoch}; re-run the same command to continue")
            return None
    pd.DataFrame(history).to_csv(out_dir / "train_log.csv", index=False)

    # --- freeze threshold + calibration on DEV only --------------------------------------
    model, _ = load_checkpoint(best_path, device)
    dev = score_manifest(model, dev_df, cfg, device, num_workers=t["num_workers"])
    dev_eer, thr = compute_eer(dev["y"], dev["score"])
    calib = fit_platt(dev["y"], dev["score"])
    update_checkpoint(best_path, threshold=thr, calibration=calib, dev_eer_final=dev_eer,
                      train_counts={"spoof": n_pos, "bonafide": n_neg})
    log(f"dev EER (all windows) = {dev_eer:.4f}, threshold = {thr:.4f}")

    results = {
        "experiment": exp.get("name", out_dir.name), "model": cfg["model"]["name"], "seed": t["seed"],
        "params": params, "train_seconds": round(time.time() - t0, 1),
        "dev": full_metrics(dev["y"], dev["score"], thr, calib),
        "tests": evaluate_sets(model, best_path, exp.get("tests", {}), manifest, cfg, device, out_dir,
                               thr, calib, t["num_workers"]),
    }
    (out_dir / "results.json").write_text(json.dumps(to_builtin(results), indent=2))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--out")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. model.name=cnn")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    manifest = load_manifest(a.manifest or cfg["paths"]["manifest"])
    res = run_experiment(cfg, manifest, a.out or cfg["paths"]["output_dir"])
    if res is None:
        return
    for name, m in res["tests"].items():
        if "eer" in m:
            print(f"{name}: EER={m['eer']:.4f} AUC={m['roc_auc']:.4f} acc={m['accuracy']:.4f} f1={m['f1']:.4f}")


if __name__ == "__main__":
    main()
