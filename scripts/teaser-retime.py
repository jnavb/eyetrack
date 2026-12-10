"""Rebuild a --teaser take's camera video at a true constant frame rate.

video.mp4 holds one frame per processed camera frame, written at a nominal rate (30 fps), but the
camera delivers fewer in dim light (about 20 fps), so the file plays too fast. frames.jsonl has
each frame's real time: this writes video-cfr.mp4 at FPS, where output frame k shows the newest
camera frame captured by time t0 + k / FPS (t0: the first frame's time). Audio and screen line up
with it through sync.json's camera_t0.

python3 scripts/teaser-retime.py DIR [FPS [IN OUT]]

IN and OUT (default video.mp4, video-cfr.mp4, in DIR) retime any video that has one frame per line
of frames.jsonl, such as a depth render.
"""

import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    d = Path(sys.argv[1])
    fps = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    src = d / (sys.argv[3] if len(sys.argv) > 3 else "video.mp4")
    dst = d / (sys.argv[4] if len(sys.argv) > 4 else "video-cfr.mp4")
    times = [json.loads(line)["t"] for line in (d / "frames.jsonl").read_text().splitlines()]
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(","))
    size = w * h * 3 // 2  # yuv420p
    dec = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src),
         "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "40M",
         str(dst)], stdin=subprocess.PIPE)
    t0, end = times[0], times[-1]
    current = dec.stdout.read(size)
    i, written, k = 0, 0, 0
    nxt = dec.stdout.read(size)
    while True:
        tk = t0 + k / fps
        if tk > end:
            break
        # Advance to the newest camera frame captured by tk.
        while i + 1 < len(times) and times[i + 1] <= tk and len(nxt) == size:
            current, nxt, i = nxt, dec.stdout.read(size), i + 1
        enc.stdin.write(current)
        written += 1
        k += 1
    enc.stdin.close()
    enc.wait()
    dec.stdout.close()
    dec.wait()
    print(f"{dst.name}: {written} frames at {fps:g} fps ({written / fps:.1f} s) from {len(times)} camera frames "
          f"over {end - t0:.1f} s")


if __name__ == "__main__":
    main()
