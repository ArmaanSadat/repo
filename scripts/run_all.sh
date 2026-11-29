#!/usr/bin/env bash
# Runs every missing experiment in order. Needs: GPU recommended, datasets fetched, ASVspoof LA extracted.
# Usage (full):          ASV=/path/LA WF=/path/generated_audio LJ=/path/LJSpeech-1.1/wavs ITW=/path/release_in_the_wild bash scripts/run_all.sh
# Usage (no WaveFake):   ASV=/path/LA ITW=/path/release_in_the_wild bash scripts/run_all.sh   (Exp B = ASVspoof->ITW, Exp C = unseen attacks)
# Get ASV without registration: python scripts/fetch_asvspoof_hf.py --out ~/datasets/ASVspoof2019  (then ASV=~/datasets/ASVspoof2019/LA)
# Each stage skips itself if its output exists, so it is resumable. In-the-Wild is evaluation-only.
set -euo pipefail
: "${ASV:?}" "${ITW:?}"
WF=${WF:-}; LJ=${LJ:-}
HOLDOUT=${HOLDOUT:-ljspeech_melgan_large,ljspeech_full_band_melgan}
SEEDS=${SEEDS:-"1337 2024 7"}
PY=${PY:-python}
M=data/manifest.csv
stage(){ local out=$1; shift; if [ -e "$out" ]; then echo "[skip] $out"; else echo "[run] $*"; "$@"; fi; }

# 1. data + audit
WFARGS=(); [ -n "$WF" ] && WFARGS=(--wavefake "$WF" --ljspeech "$LJ")
stage $M $PY -m src.data.build_manifest --asvspoof "$ASV" "${WFARGS[@]}" --itw "$ITW" --audio-info --out $M
stage reports/audit/combined/audit_report.md $PY -m src.data.audit --manifest $M --out reports/audit/combined --hash
# 2. Exp A: official benchmark, one run per architecture
for m in cnn cnn_bilstm cnn_bilstm_attn; do
  stage experiments/expA_$m/results.json $PY -m src.training.train --config configs/experiments/expA_official.yaml --manifest $M --out experiments/expA_$m --set model.name=$m
done
# 3. 3-seed ablation
stage experiments/ablation_A/ablation_summary.md $PY -m src.evaluation.ablation --config configs/experiments/expA_official.yaml --manifest $M --out experiments/ablation_A --seeds $SEEDS
# 4/5. Exp B (cross-corpus) and Exp C (held-out generators/attacks)
if [ -n "$WF" ]; then
  stage experiments/expB/results.json $PY -m src.training.train --config configs/experiments/expB_cross_corpus.yaml --manifest $M --out experiments/expB
  stage data/manifest_holdout.csv $PY -m src.data.splits --manifest $M --dataset WaveFake --holdout "$HOLDOUT" --out data/manifest_holdout.csv
  stage experiments/expC/results.json $PY -m src.training.train --config configs/experiments/expC_generator_holdout.yaml --manifest data/manifest_holdout.csv --out experiments/expC
else
  stage experiments/expB/results.json $PY -m src.training.train --config configs/experiments/expB_asvspoof_to_itw.yaml --manifest $M --out experiments/expB
  stage data/manifest_attacks.csv $PY scripts/make_attack_split.py --manifest $M --out data/manifest_attacks.csv
  stage experiments/expC/results.json $PY -m src.training.train --config configs/experiments/expC_unseen_attacks.yaml --manifest data/manifest_attacks.csv --out experiments/expC
fi
# 6. Exp D: robustness of the best Exp A model
stage experiments/expA_cnn_bilstm_attn/robustness $PY -m src.evaluation.robustness --ckpt experiments/expA_cnn_bilstm_attn/best.pt --manifest $M --filter dataset=ASVspoof2019_LA partition=eval --max-files 2000 --out experiments/expA_cnn_bilstm_attn/robustness
# 7. Pretrained comparison (needs: pip install transformers)
for m in wav2vec2 wavlm; do
  stage experiments/expA_$m/results.json $PY -m src.training.train --config configs/experiments/expA_official.yaml --manifest $M --out experiments/expA_$m --set model.name=$m
done
# 8. Aggregate
$PY -m src.evaluation.report --root experiments --out reports/results_summary.md
echo "Done -> reports/results_summary.md. Send experiments/*/results.json + reports/ back for the write-up."
