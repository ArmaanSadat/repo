# AudioGuard

Deep-learning detection of AI-generated / voice-cloned speech. This repo implements the project framework
(CNN baseline -> CNN-BiLSTM -> +attention -> optional Wav2Vec2/WavLM), a leakage-safe data pipeline, EER-centred
evaluation, robustness tests, Grad-CAM, and a FastAPI + web UI.

## What was actually run and verified
| Verified here (synthetic stand-in audio) | NOT verified here |
|---|---|
| Test suite: 58 passed, 2 skipped (optional `transformers` tests) on Linux/CPU after the 20 Nov review (50/2 on Windows before); covers metrics, synthetic adapters/splits, preprocessing, CNN models, training protocol, reproducibility, robustness, audit and API upload validation | No real-corpus training/evaluation results yet. WaveFake download is in progress; ASVspoof awaits organizer registration. |
| Synthetic manifest and CPU smoke model trained; local API health/model-info and one WAV prediction returned successfully; upload UI opened in a browser | No full research evaluation, robustness campaign, multi-seed ablation, or pretrained-model comparison yet. |
| Frontend JS syntax-checked; In-the-Wild archive extracted and all 31,779 WAVs indexed in `data/in_the_wild_manifest.csv` (19,963 bona fide; 11,816 spoof; external partition); audit found no decode errors or exact duplicates | Archive layouts for ASVspoof and WaveFake still need verification after access/download. |
Synthetic-data numbers prove the plumbing only; they say nothing about real-speech performance. The current In-the-Wild manifest is external-only and must not be used for fitting or model selection.

## Not implemented (by design / honesty)
- **AASIST / RawNet2**: listed in the framework as references; not re-implemented. Use a trusted implementation and document protocol differences.
- **t-DCF**: needs ASV scores + the official ASVspoof scoring package. EER, AUC, accuracy, precision, recall, F1, ECE are implemented.
- **Pretrained Wav2Vec2/WavLM**: code path tested with a tiny random-init model; real weights download from Hugging Face on first use and were not run.
- **Segment localisation**: window scores / attention / Grad-CAM are shown as *aids* with explicit caveats; no localisation claim without time-aligned labels.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # + transformers for the pretrained models
make test                                  # all tests
make smoke                                 # synthetic end-to-end run -> experiments/smoke/best.pt
make serve                                 # http://localhost:8000  (UI)  /docs (API)
```

### Windows (PowerShell)

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.data.synthetic --root data/synthetic --n-sources 60 --out data/synthetic_manifest.csv
python -m src.training.train --config configs/experiments/smoke_synthetic.yaml --manifest data/synthetic_manifest.csv --out experiments/smoke
$env:AUDIOGUARD_CKPT = "experiments/smoke/best.pt"
python -m uvicorn backend.app:app --port 8000
```

The smoke run uses generated stand-in audio only. It is for checking the software path, not for reporting model quality.

## Real research workflow (maps to framework phases)
1. **Data (Ph. 3)** - see `docs/DATASETS.md`, then
   `python -m src.data.build_manifest --asvspoof .../LA --wavefake .../generated_audio --ljspeech .../wavs --itw .../release_in_the_wild --audio-info`
   and `python -m src.data.audit --manifest data/manifest.csv --hash` (includes duplicate + shortcut probes).
2. **Exp A** official benchmark: `python -m src.training.train --config configs/experiments/expA_official.yaml --manifest data/manifest.csv --out experiments/expA`
3. **Ablation** (Ph. 6): `python -m src.evaluation.ablation --config configs/experiments/expA_official.yaml --manifest data/manifest.csv --out experiments/ablation_A --seeds 1337 2024 7`
4. **Exp B** cross-corpus (In-the-Wild only evaluated, never trained on): `configs/experiments/expB_cross_corpus.yaml`
5. **Exp C** held-out generator: build the split with `python -m src.data.splits ...` (see config header), then train with `expC_generator_holdout.yaml`
6. **Exp D** robustness: `python -m src.evaluation.robustness --ckpt experiments/expA/best.pt --manifest data/manifest.csv --filter dataset=ASVspoof2019_LA partition=eval --max-files 2000 --out experiments/expA/robustness`
7. **Pretrained comparison** (Ph. 7): `--set model.name=wavlm` (or `wav2vec2`).
8. **Serve** (Ph. 10): `AUDIOGUARD_CKPT=experiments/expA/best.pt uvicorn backend.app:app`

## Design decisions that protect the science
- Splits are by **source-utterance group**, seeded and order-independent; `check_leakage` is run at build time and tests prove it catches overlap.
- Threshold + Platt calibration are fitted on **dev only**, frozen in the checkpoint; test sets never pick thresholds. Natural class balance is reported.
- `data.never_train` blocks In-the-Wild from train/dev; train/dev file overlap is rejected.
- Feature extraction lives **inside the model** and the checkpoint stores its config -> training/inference parity by construction. Per-clip normalisation removes gain as a cue (tested for log-Mel and LFCC).
- Training augmentation (noise/reverb/gain) is disjoint from robustness conditions (resample/lowpass/mu-law/mp3/...), so those stay "unseen".
- Ablation variants share an identical conv stack, but parameter counts differ a lot (CNN ~60k vs hybrids ~520-540k) - report this and use multiple seeds.

## API
`GET /health`, `GET /model-info`, `POST /predict` (recording-level), `POST /analyze?explain=bool` (window scores, waveform, spectrogram, attention, optional Grad-CAM). Uploads are decoded in memory, identified by magic bytes, limited by size/duration/concurrency (`AUDIOGUARD_MAX_MB`, `AUDIOGUARD_MAX_SECONDS`, `AUDIOGUARD_MAX_CONCURRENT`). Outputs are statistical estimates, not forensic proof.

## Results aggregation
`make report` (or `python -m src.evaluation.report`) collects all `results.json` files and ablation tables into `reports/results_summary.md`, with bootstrap EER intervals; synthetic runs are flagged. See `CHANGES.md` for the 20 Nov review (bugs fixed, additions).

## Docker
`docker build -t audioguard .` then mount a checkpoint at `/models/best.pt` (see the Dockerfile header). Not yet executed in CI.

## Planning docs
`docs/PROPOSAL.md` (scope, RQs, hypotheses) · `docs/RESEARCH_PLAN.md` (14-week plan and gates) · `reports/LITERATURE_REVIEW.md` (annotated review and research gap) · `reports/literature_matrix.csv` (11 papers with findings, limitations and source links) · `reports/REPORT_TEMPLATE.md` (final report scaffold).

## Layout
`configs/` `src/{data,preprocessing,models,training,evaluation,explainability}` `backend/` `frontend/` `tests/` `docs/` `reports/` `experiments/` (see framework section 7).

## Completing the real-data work (GPU box)
```bash
bash scripts/fetch_ljspeech.sh ~/datasets          # works anywhere with internet
bash scripts/fetch_wavefake.sh ~/datasets          # needs Zenodo access (~29 GB)
# ASVspoof 2019 LA: register with the organisers, extract LA outside this repo
pip install transformers
ASV=~/datasets/LA WF=~/datasets/generated_audio LJ=~/datasets/LJSpeech-1.1/wavs ITW=~/datasets/release_in_the_wild \
  bash scripts/run_all.sh                          # manifest, audit, Exp A-D, ablation, pretrained, report
```
**No WaveFake / no ASVspoof registration?** Skip `fetch_wavefake.sh` and get ASVspoof from the Hugging Face mirror instead:
```bash
python scripts/fetch_asvspoof_hf.py --out ~/datasets/ASVspoof2019   # ~7.5 GB, keeps official train/dev/eval + attack ids
ASV=~/datasets/ASVspoof2019/LA ITW=~/datasets/release_in_the_wild bash scripts/run_all.sh
```
Exp B becomes ASVspoof -> In-the-Wild and Exp C becomes seen (A16, A19) vs unseen (A07-A15, A17, A18) attacks. The mirror is third-party: cite it and its licence (ODC-By) in the report.

Stages are resumable. Check `ls $WF` and set `HOLDOUT=` to real generator folder names before Exp C.
