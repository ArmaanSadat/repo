#!/usr/bin/env bash
# WaveFake (Frank & Schönherr) generated audio is hosted on Zenodo (record 5642694). ~28.9 GB.
set -euo pipefail
DEST=${1:-$HOME/datasets}
mkdir -p "$DEST"; cd "$DEST"
curl -L -C - -o generated_audio.zip "https://zenodo.org/records/5642694/files/generated_audio.zip?download=1"
unzip -q -n generated_audio.zip
echo "Now run: ls $DEST/generated_audio  # confirm folder names (esp. the common_voices* one, see CHANGES.md #5)"
