#!/usr/bin/env bash
# Download Silero VAD v5 (MIT licence) to models/silero_vad.onnx.
set -euo pipefail
cd "$(dirname "$0")/.."
curl -sSLf -o models/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
ls -la models/silero_vad.onnx
