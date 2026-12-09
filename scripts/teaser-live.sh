#!/bin/sh
# Live Depth Pro 2 depth from the camera, with the teaser's look (teaser/look.json).
# Changes made with the keys while it runs are saved back to that file.
# Needs ~/fun/ml-depth-pro-2 on its live-look branch, with the Core ML exports in exports/.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
dp2=${DEPTH_PRO_2:-$HOME/fun/ml-depth-pro-2}
cd "$dp2"
exec ./demo/run.sh exports/depthpro2-s_w4.mlpackage --resolution 854x480 --look "$repo/teaser/look.json" "$@"
