#!/usr/bin/env bash
# Download UniGaze-B (ViT-B/16, joint datasets) and convert it to a compiled CoreML model,
# models/unigaze_b16.mlmodelc (ML program, float16 weights and compute).
# Weights: https://huggingface.co/UniGaze/UniGaze-models, licence ModelGo MG-NC-RAI-2.0
# (non-commercial). Needs uv and Xcode's coremlcompiler; PyTorch is pulled into a throwaway
# environment.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -sSLf -o "$work/w.safetensors" \
  https://huggingface.co/UniGaze/UniGaze-models/resolve/main/unigaze_b16_joint.safetensors
(cd "$work" && uv run -q --with pip python -m pip download -q --no-deps --no-binary :all: unigaze==0.1.3 -d . && tar xzf unigaze-0.1.3.tar.gz)
cat > "$work/export.py" <<PY
import sys, numpy as np, torch, coremltools as ct
sys.path.insert(0, "$work/unigaze-0.1.3/src")
from unigaze.models.mae_gaze import MAE_Gaze
m = MAE_Gaze(model_type="vit_b_16"); m.load_unigaze_weights("$work/w.safetensors"); m.eval()
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return s.m(x)["pred_gaze"]
w = Wrap(m).eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    traced = torch.jit.trace(w, x)
    ref = w(x).numpy()
ml = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 3, 224, 224), dtype=np.float32)],
                outputs=[ct.TensorType(name="pitchyaw", dtype=np.float32)],
                convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS14)
ml.save("$work/unigaze_b16.mlpackage")
out = ml.predict({"image": x.numpy()})["pitchyaw"]
err = np.degrees(np.abs(out - ref)).max()
print(f"CoreML vs PyTorch: max difference {err:.3f} deg")
assert err < 0.5, "conversion changed the model's output"
PY
uv run -q --python 3.12 --with "torch==2.5.1" --with "torchvision==0.20.1" --with timm==0.9.16 \
  --with safetensors --with "coremltools==8.3.0" --with "numpy<2" python "$work/export.py"
rm -rf models/unigaze_b16.mlmodelc
xcrun coremlcompiler compile "$work/unigaze_b16.mlpackage" models/ >/dev/null
du -sh models/unigaze_b16.mlmodelc
