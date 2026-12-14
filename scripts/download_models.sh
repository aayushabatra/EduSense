#!/usr/bin/env bash
# Downloads the FER+ emotion recognition model (ONNX, ~34 MB) from the ONNX Model Zoo.
# The model is licensed under MIT by its authors; it is not stored in this repository.
set -euo pipefail

MODEL_DIR="${1:-models}"
URL="https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
OUT="$MODEL_DIR/emotion-ferplus-8.onnx"

mkdir -p "$MODEL_DIR"
if [[ -s "$OUT" ]]; then
  echo "Already downloaded: $OUT"
  exit 0
fi
echo "Downloading FER+ model to $OUT ..."
curl -fL --retry 3 -o "$OUT" "$URL"
echo "Done."
