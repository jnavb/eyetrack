#!/bin/sh
# Turn a --teaser recording into take.mp4 (camera at its real speed + microphone audio, in sync).
# Usage: scripts/teaser-media.sh DIR
set -eu
dir=${1:?usage: teaser-media.sh DIR}
rate=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rate"])' "$dir/audio.json")
t0=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["t0"])' "$dir/audio.json")
# First video frame's time: the audio is shifted so both start on the same clock.
v0=$(head -1 "$dir/frames.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["t"])')
offset=$(python3 -c "print(round($v0 - $t0, 3))")
ffmpeg -hide_banner -loglevel error -y -f f32le -ar "$rate" -ac 1 -i "$dir/audio.f32" "$dir/audio.wav"
# The camera video at its real speed (the camera may deliver fewer frames than the nominal rate).
python3 "$(dirname "$0")/teaser-retime.py" "$dir" 30
ffmpeg -hide_banner -loglevel error -y -i "$dir/video-cfr.mp4" -ss "$offset" -i "$dir/audio.wav" \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -shortest "$dir/take.mp4"
frames=$(wc -l < "$dir/frames.jsonl" | tr -d ' ')
span=$(tail -1 "$dir/frames.jsonl" | python3 -c "import json,sys; print(json.load(sys.stdin)['t'] - $v0)")
echo "take.mp4: $frames frames over ${span}s ($(python3 -c "print(round(($frames-1)/$span,1))") fps real), audio offset ${offset}s"
# Screen: its first frame on the take's clock, from ffmpeg's uptime timestamp and clock.json.
if [ -f "$dir/screen.mp4" ] && [ -f "$dir/clock.json" ]; then
    s0=$(sed -n 's/.*Duration: N\/A, start: \([0-9.]*\).*/\1/p' "$dir/screen.log" | head -1)
    up=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["uptime_at_start"])' "$dir/clock.json")
    screen_t0=$(python3 -c "print(round($s0 - $up, 3))")
    python3 -c "import json; json.dump({'camera_t0': $v0, 'audio_t0': $t0, 'screen_t0': $screen_t0}, open('$dir/sync.json', 'w'))"
    echo "screen.mp4 starts at ${screen_t0}s on the take's clock (camera at ${v0}s): sync.json"
fi
