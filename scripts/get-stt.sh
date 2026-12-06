#!/usr/bin/env bash
# Speech-to-text and speaker verification models:
#  - Parakeet TDT 0.6B v3 (NVIDIA, CC-BY-4.0), int8 ONNX export by istupakov: 25 European
#    languages with automatic language detection.
#  - WeSpeaker CAM++ (VoxCeleb, large-margin fine-tuned; CC-BY-4.0): 192-d voice embeddings.
set -euo pipefail
cd "$(dirname "$0")/.."
get() { # url dest
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
hf=https://huggingface.co
p=models/parakeet-tdt-0.6b-v3
for f in encoder-model.int8.onnx decoder_joint-model.int8.onnx vocab.txt config.json; do
  get "$hf/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/$f" "$p/$f"
done
get "$hf/csukuangfj/speaker-embedding-models/resolve/main/wespeaker_en_voxceleb_CAM%2B%2B_LM.onnx" \
  models/speaker_campplus_lm.onnx
ls -la "$p" models/speaker_campplus_lm.onnx
