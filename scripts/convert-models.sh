#!/usr/bin/env bash
# Rebuild models/*.onnx from Google's MediaPipe Face Landmarker bundle.
# Needs uv; pulls TensorFlow (~1.3 GB) into a throwaway environment, which is deleted at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -sSLf -o "$work/face_landmarker.task" \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
unzip -q -o "$work/face_landmarker.task" face_detector.tflite face_landmarks_detector.tflite -d "$work"

mkdir -p models
for m in face_detector face_landmarks_detector; do
  uv run -q --python 3.11 --with "tensorflow==2.15.1" --with "tf2onnx==1.16.1" --with "numpy<2" \
    python -m tf2onnx.convert --tflite "$work/$m.tflite" --output "models/$m.onnx" --opset 17
done
ls -la models
