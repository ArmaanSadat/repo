# AudioGuard – work split into three parts

Each part is self-contained, has its own tests, and hands a clear output to the next part.
Replace `Member 1/2/3` with the student names.

## Part 1 – Data & Preprocessing  (Member 1)
Goal: turn raw datasets into clean, leakage-safe, model-ready inputs.

| Area | Files |
|---|---|
| Dataset adapters, manifest, splits, audit | `src/data/adapters.py`, `manifest.py`, `build_manifest.py`, `splits.py`, `audit.py`, `synthetic.py` |
| Audio loading, log-Mel features, augmentation | `src/preprocessing/audio.py`, `features.py`, `augment.py` |
| Dataset download scripts | `scripts/fetch_asvspoof_hf.py`, `fetch_itw_sample.py`, `fetch_ljspeech.sh`, `fetch_wavefake.sh`, `make_attack_split.py` |
| Tests | `tests/test_data.py`, `test_audit.py`, `test_preprocessing.py` |
| Docs | `docs/DATASETS.md` |

Report sections: Dataset description, preprocessing, data audit, train/dev/test protocol.
Output handed on: `data/manifest.csv` and the audit report.

## Part 2 – Models & Training  (Member 2)
Goal: define the architectures and train them reproducibly.

| Area | Files |
|---|---|
| Networks (CNN, CNN-BiLSTM, +attention, wav2vec2/WavLM) | `src/models/networks.py`, `checkpoint.py` |
| Training loop, resume, dataset loader, metrics | `src/training/train.py`, `dataset.py`, `metrics.py`, `src/utils.py` |
| Experiment configs and runner | `configs/default.yaml`, `configs/experiments/*.yaml`, `scripts/run_all.sh`, `notebooks/AudioGuard_GPU_run.ipynb` |
| Tests | `tests/test_models.py`, `test_metrics.py`, `test_pipeline.py`, `test_improvements.py` |

Report sections: Model architecture, training setup, loss/optimiser, ablation design.
Output handed on: `experiments/*/best.pt` and `results.json`.

## Part 3 – Evaluation, Explainability & Deployment  (Member 3)
Goal: measure the models honestly and ship a usable demo.

| Area | Files |
|---|---|
| Evaluation: EER/AUC/F1/ECE, ablation summary, robustness, plots, report | `src/evaluation/evaluate.py`, `ablation.py`, `robustness.py`, `plots.py`, `report.py` |
| Explainability | `src/explainability/gradcam.py` |
| Inference service and web app | `src/inference.py`, `backend/app.py`, `frontend/index.html` |
| Packaging | `Dockerfile`, `Makefile` |
| Tests | `tests/test_api.py` |
| Docs | `docs/COMPLETION_STATUS.md`, `README.md`, the project report and slides |

Report sections: Results, cross-corpus and unseen-attack analysis, robustness, Grad-CAM, deployment, conclusion.
Input needed: checkpoints from Part 2.

## Rough size
Part 1 ≈ 1,270 lines of code, Part 2 ≈ 740, Part 3 ≈ 910 plus the report and slides (balances out).
