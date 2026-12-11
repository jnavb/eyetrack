# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Assemble the teaser from a take's layers: the terminal (screen.mp4) on the left, you on the right,
side by side with rounded corners, the cuts from teaser/final.json applied to every layer at once.

uv run scripts/teaser-assemble.py [OUT.mp4] [--face FILE] [--split 0.6] [--size 1920x1080]

--face: the right-hand layer, one of the take's real-speed videos: depth-face-cfr.mp4 (default, your
depth in the saved look) or video-cfr.mp4 (the raw webcam). Raw files are only read.
"""
import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def rounded_mask(w: int, h: int, r: int, path: Path) -> None:
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r - 1, h - 1), 255, -1)
    cv2.rectangle(m, (0, r), (w - 1, h - r - 1), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    cv2.imwrite(str(path), m)


def keep_segments(cuts: list[list[float]], start: float, end: float) -> list[tuple[float, float]]:
    """Take-clock spans to keep between start and end, given spans to cut."""
    keep, t = [], start
    for a, b in sorted(cuts):
        if a > t:
            keep.append((t, min(a, end)))
        t = max(t, b)
    if t < end:
        keep.append((t, end))
    return keep


def main() -> None:
    final = json.loads((REPO / "teaser/final.json").read_text())
    take = REPO / final["take"]
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path, default=take / "teaser-6040.mp4")
    ap.add_argument("--face", default="depth-face-cfr.mp4")
    ap.add_argument("--split", type=float, default=0.6, help="terminal's share of the width")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--pad", type=int, default=32, help="margin around and between the panels")
    ap.add_argument("--radius", type=int, default=18)
    ap.add_argument("--bg", default="0x0b0b10")
    a = ap.parse_args()

    W, H = (int(v) for v in a.size.split("x"))
    sync = json.loads((take / "sync.json").read_text())
    cam_t0, scr_t0 = sync["camera_t0"], sync["screen_t0"]

    # Panel sizes: the terminal keeps its 16:9; you get the same height.
    inner = W - 3 * a.pad
    lw = round(inner * a.split) // 2 * 2
    lh = round(lw * 9 / 16) // 2 * 2
    rw = (inner - lw) // 2 * 2
    y = (H - lh) // 2
    lx, rx = a.pad, 2 * a.pad + lw

    # Crop of the camera around your face, at the right panel's shape.
    xs = [json.loads(l)["face"][1][0] for l in (take / "frames.jsonl").read_text().splitlines()
          if json.loads(l).get("face")]
    cw = round(1080 * rw / lh) // 2 * 2
    cx = min(max(statistics.median(xs) - cw / 2, 0), 1920 - cw)

    # The cut, on each layer's own clock (both start near camera_t0).
    frames = (take / "frames.jsonl").read_text().splitlines()
    end = json.loads(frames[-1])["t"]
    spans = keep_segments(final.get("cuts", []), cam_t0, end)

    with tempfile.TemporaryDirectory() as tmp:
        lm, rm = Path(tmp) / "l.png", Path(tmp) / "r.png"
        rounded_mask(lw, lh, a.radius, lm)
        rounded_mask(rw, lh, a.radius, rm)

        def cut(label: str, src: str, t0: float, audio: bool = False) -> str:
            trim, setpts = ("atrim", "asetpts") if audio else ("trim", "setpts")
            parts = "".join(f"[{src}{i}]{trim}={s - t0:.3f}:{e - t0:.3f},{setpts}=PTS-STARTPTS[{label}{i}];"
                            for i, (s, e) in enumerate(spans))
            split = f"[{src}]{'asplit' if audio else 'split'}={len(spans)}" + "".join(f"[{src}{i}]" for i in range(len(spans))) + ";"
            concat = "".join(f"[{label}{i}]" for i in range(len(spans))) + \
                f"concat=n={len(spans)}:v={0 if audio else 1}:a={1 if audio else 0}[{label}];"
            return split + parts + concat

        fc = (
            f"[0:v]scale={lw}:{lh}:flags=lanczos,format=rgba[sv];[sv][2:v]alphamerge[scr];"
            f"[1:v]crop={cw}:1080:{cx:.0f}:0,scale={rw}:{lh}:flags=lanczos,format=rgba[fv];[fv][3:v]alphamerge[face];"
            + "[4:a]anull[mic];"
            + cut("S", "scr", scr_t0) + cut("F", "face", cam_t0) + cut("A", "mic", cam_t0, audio=True)
            + f"color=c={a.bg}:s={W}x{H}:r=30[bg];[bg][S]overlay={lx}:{y}:shortest=1[b1];"
            f"[b1][F]overlay={rx}:{y}:shortest=1,format=yuv420p[v]"
        )
        face = take / a.face
        # Audio comes with the camera's timing: take.mp4 is camera video + mic, in sync.
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(take / "screen.mp4"), "-i", str(face), "-loop", "1", "-i", str(lm), "-loop", "1", "-i", str(rm),
               "-i", str(take / "take.mp4"),
               "-filter_complex", fc,
               "-map", "[v]", "-map", "[A]", "-c:v", "h264_videotoolbox", "-b:v", "20M", "-c:a", "aac", "-b:a", "192k",
               str(a.out)]
        subprocess.run(cmd, check=True)
    kept = sum(e - s for s, e in spans)
    print(f"{a.out}: {W}x{H}, terminal {lw}x{lh} at ({lx},{y}), you {rw}x{lh} at ({rx},{y}), "
          f"{kept:.1f} s after {len(spans) - 1} cut(s)")


if __name__ == "__main__":
    main()
