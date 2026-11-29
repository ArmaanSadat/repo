# AudioGuard completion status

Checked 9 November 2026. This is the handoff checklist for taking the supplied prototype to a defensible research submission.

## Update 20 Nov 2026
Code review pass: 7 bugs fixed (notably frozen training augmentation with `num_workers=0`, event-loop-blocking API, broken Grad-CAM payload), report aggregation, EER bootstrap CIs, Docker/CI added. Details in `CHANGES.md`. The data/experiment gates below are unchanged.

## Completed in this workspace

- Extracted the supplied project, created its Git repository and Windows virtual environment, and installed the declared dependencies.
- Ran the existing test suite: 50 passed, 2 skipped because optional `transformers` tests were unavailable.
- Completed an 11-paper primary-source literature matrix and annotated review.
- Downloaded/extracted the In-the-Wild archive and indexed all 31,779 files in `data/in_the_wild_manifest.csv`. All are marked `external` (19,963 bona fide; 11,816 spoof).
- Ran the synthetic-data CLI smoke training on CPU. Started the local app with that smoke checkpoint; health/model-info endpoints, one WAV prediction, and the upload UI worked.
- Completed the full In-the-Wild file/hash audit: no manifest errors, unreadable files, or exact duplicate files; 16 kHz throughout; all speaker/source/language fields present; duration/silence shortcut probe has modest label cues. Results are in `reports/audit/in_the_wild/audit_report.md`.
- Started the 28.9 GB WaveFake audio archive download outside the project/Git repository. It was still downloading at about 8.0/26.9 GiB (29%; several hours remaining) when this status was written.

Synthetic audio and its metrics verify only software plumbing; they are not model-quality or research results.

## Remaining gates

1. **ASVspoof 2019 LA access:** the challenge requires the project owner to register and receive the download URIs. Complete that official access step and place the authorized LA release somewhere outside this Git repository. No registration email has been sent.
2. **Finish WaveFake and obtain real counterparts:** the WaveFake release contains generated audio; obtain LJSpeech and/or JSUT separately and record their terms and provenance.
3. **Finish data integrity checks:** review the In-the-Wild audit, compare counts with the source paper, and audit the combined manifest for corrupt files, exact duplicates, source leakage, speaker overlap, and shortcut cues. Keep In-the-Wild out of all training, calibration, and model selection.
4. **Run research experiments on real data:** build one versioned manifest; run the official LA baseline and CNN-BiLSTM/attention variants; freeze thresholds on dev only; evaluate on the required held-out partitions; report EER and class-sensitive metrics. Then run the external In-the-Wild evaluation, held-out-generator experiment, robustness tests, and at least a three-seed ablation.
5. **Complete advanced comparison and submission:** optional Wav2Vec2/WavLM runs need `transformers` and pretrained weights; t-DCF requires official ASV scores/scoring tools. Finish error analysis, model card, final report, reproducibility bundle, and demo check using a research-trained checkpoint.

## Practical constraints and caveats

- The current machine has no CUDA GPU available. CPU smoke training is quick; full multi-model training may take substantial time. The pretrained comparisons were not run.
- The In-the-Wild archive is hosted under a repository license statement that conflicts with the Fraunhofer dataset page. This project follows CC-BY-SA-4.0 for the downloaded archive and does not redistribute it pending clarification.
- The API output is a statistical estimate from the loaded checkpoint. The smoke checkpoint is synthetic-only and must not be shown as a validated detector.

## Next commands after the data gates are cleared

Run from the project root after replacing the example paths with the actual local folders:

```powershell
python -m src.data.build_manifest --asvspoof <LA-folder> --wavefake <generated_audio-folder> --ljspeech <LJSpeech-wavs> --itw <release_in_the_wild-folder> --audio-info --out data/manifest.csv
python -m src.data.audit --manifest data/manifest.csv --out reports/audit/combined --hash
python -m src.training.train --config configs/experiments/expA_official.yaml --manifest data/manifest.csv --out experiments/expA
```

Then follow the held-out evaluation and robustness commands in `README.md`. Do not fit or select a model using the external In-the-Wild partition.
