#!/usr/bin/env bash
# Download LJSpeech 1.1 (public domain real-speech counterpart for WaveFake). Run from project root.
set -euo pipefail
DEST=${1:-$HOME/datasets}
mkdir -p "$DEST"; cd "$DEST"
[ -d LJSpeech-1.1/wavs ] || { curl -L -O https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2; tar xjf LJSpeech-1.1.tar.bz2; }
echo "LJSpeech wavs: $DEST/LJSpeech-1.1/wavs ($(ls LJSpeech-1.1/wavs | wc -l) files, expect 13100)"
