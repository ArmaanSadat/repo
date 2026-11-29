# Review log - 20 November 2026

Review of the 9 Nov handoff (`audioguard_updated_files.zip`). The flat zip was re-assembled into the layout the code
imports (`src/…`, `backend/`, `frontend/`, `configs/`, `tests/`, `docs/`, `reports/`). Baseline before changes: 50 passed, 2 skipped (reproduced).
After: **58 passed, 2 skipped** (`transformers` not installed).

## Bugs fixed
| # | Problem | Evidence | Fix |
|---|---|---|---|
| 1 | **Training augmentation/crops were identical every epoch when `num_workers=0`** (the smoke config, and any CPU run). RNG was seeded from `torch.initial_seed()+i`, which is constant without workers. | Reproduced: epoch1 batch == epoch2 batch. | Seed from torch's global RNG (deterministic under `seed_everything`, varies per epoch/worker). Tests for 0 and 2 workers + reproducibility. |
| 2 | **API inference ran on the event loop**, so one upload blocked `/health` and every other request. | Test fails on old code (verified), passes now. | `run_in_threadpool`; concurrency semaphore kept. |
| 3 | **Grad-CAM payload inconsistent**: `n_cols` described the full map but data was 4x downsampled. The UI also never displayed Grad-CAM at all. | Found by rendering the page in a browser. | Payload fixed + test; new UI panel aligned to the recording's time axis. |
| 4 | One unreadable training file crashed a long run. | - | Training skips (with a warning) up to 5 consecutive bad files; evaluation still fails loudly. |
| 5 | WaveFake `common_voices…` folder would be mis-assigned to LJSpeech source groups (wrong language + false group keys). | Unit test. | Separate `commonvoice` group. **Folder name is unverified - check the real archive.** |
| 6 | UI: Analyse enabled with no model loaded; drop zone not keyboard-accessible. | - | Disabled/explained; Enter/Space opens picker; `aria-live` status. |
| 7 | `ablation` Markdown table silently needs `tabulate`. | - | Added to `requirements.txt`. |

## Added
- `src/evaluation/report.py` / `make report`: collects every `results.json` and ablation table into `reports/results_summary.md`; synthetic runs are flagged.
- Bootstrap 95% CI on EER for every test set (`evaluation.bootstrap`, default 200; `eer_ci95` in `results.json`).
- `Dockerfile`, `.dockerignore`, GitHub Actions CI (`tests` + synthetic smoke), `pyproject.toml` (pytest config), `make docker`.
- `tests/test_improvements.py` (8 regression tests).

## Not done - needs things only you can provide (unchanged from COMPLETION_STATUS.md)
ASVspoof 2019 LA registration/download; finishing WaveFake + LJSpeech; all real-data training, ablation, Exp B/C/D;
pretrained Wav2Vec2/WavLM runs; official t-DCF (needs ASV scores + the organisers' scorer - I did not re-implement it
from memory because an unverifiable metric is worse than none); AASIST/RawNet2 (use a trusted reference implementation).
The Dockerfile and CI workflow were written but not executed here (no Docker / GitHub in this sandbox).
