#!/bin/sh
# Turn a --teaser recording into take.mp4 (video + microphone audio, in sync).
# Usage: scripts/teaser-media.sh DIR
set -eu
dir=${1:?usage: teaser-media.sh DIR}
rate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rate"])' "$dir/audio.json")
t0=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["t0"])' "$dir/audio.json")
# First video frame's time: the audio is shifted so both start on the same clock.
v0=$(head -1 "$dir/frames.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["t"])')
offset=$(python3 -c "print(round($v0 - $t0, 3))")
ffmpeg -hide_banner -loglevel error -y -f f32le -ar "$rate" -ac 1 -i "$dir/audio.f32" "$dir/audio.wav"
ffmpeg -hide_banner -loglevel error -y -i "$dir/video.mp4" -ss "$offset" -i "$dir/audio.wav" \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest "$dir/take.mp4"
frames=$(wc -l < "$dir/frames.jsonl" | tr -d ' ')
span=$(tail -1 "$dir/frames.jsonl" | python3 -c "import json,sys; print(json.load(sys.stdin)['t'] - $v0)")
echo "take.mp4: $frames frames over ${span}s ($(python3 -c "print(round(($frames-1)/$span,1))") fps real), audio offset ${offset}s"
