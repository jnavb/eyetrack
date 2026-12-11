# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Assemble the teaser from a take's layers, the cuts from teaser/final.json applied to every layer.

--layout pip (default): the terminal (screen.mp4) fills the frame; you in a rounded square in the
  top-right corner, with a soft shadow and a thin edge.
--layout side: terminal and you side by side (--split of the width), rounded corners.

uv run scripts/teaser-assemble.py [OUT.mp4] [--layout pip|side] [--face FILE] [--pip 360]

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
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--layout", choices=["pip", "side"], default="pip")
    ap.add_argument("--audio", action=argparse.BooleanOptionalAction, default=final.get("audio", True),
                    help="keep your voice (default: teaser/final.json's \"audio\", else yes)")
    ap.add_argument("--pip", type=int, default=360, help="size of your square in pip, pixels")
    ap.add_argument("--overlay", help="transparent video for the corner window, on the cut timeline "
                    "(e.g. captions.mov from scripts/teaser-captions.py)")
    ap.add_argument("--face", default="depth-face-cfr.mp4")
    ap.add_argument("--split", type=float, default=0.6, help="terminal's share of the width")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--pad", type=int, default=32, help="margin around and between the panels")
    ap.add_argument("--radius", type=int, default=18)
    ap.add_argument("--bg", default="0x0b0b10")
    a = ap.parse_args()
    a.out = a.out or take / ("teaser-pip.mp4" if a.layout == "pip" else f"teaser-side-{round(a.split * 100)}.mp4")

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

    if a.layout == "pip":
        return assemble_pip(a, take, W, H, xs, spans, cam_t0, scr_t0)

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
            + cut("S", "scr", scr_t0) + cut("F", "face", cam_t0)
            + ("[4:a]anull[mic];" + cut("A", "mic", cam_t0, audio=True) if a.audio else "")
            + f"color=c={a.bg}:s={W}x{H}:r=30[bg];[bg][S]overlay={lx}:{y}:shortest=1[b1];"
            f"[b1][F]overlay={rx}:{y}:shortest=1,format=yuv420p[v]"
        )
        face = take / a.face
        # Audio comes with the camera's timing: take.mp4 is camera video + mic, in sync.
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(take / "screen.mp4"), "-i", str(face), "-loop", "1", "-i", str(lm), "-loop", "1", "-i", str(rm),
               "-i", str(take / "take.mp4"),
               "-filter_complex", fc,
               "-map", "[v]", *(["-map", "[A]", "-c:a", "aac", "-b:a", "192k"] if a.audio else ["-an"]),
               "-c:v", "h264_videotoolbox", "-b:v", "20M", str(a.out)]
        subprocess.run(cmd, check=True)
    kept = sum(e - s for s, e in spans)
    print(f"{a.out}: {W}x{H}, terminal {lw}x{lh} at ({lx},{y}), you {rw}x{lh} at ({rx},{y}), "
          f"{kept:.1f} s after {len(spans) - 1} cut(s)")


def cut_filter(spans, label: str, src: str, t0: float, audio: bool = False) -> str:
    trim, setpts = ("atrim", "asetpts") if audio else ("trim", "setpts")
    n = len(spans)
    split = f"[{src}]{'asplit' if audio else 'split'}={n}" + "".join(f"[{src}{i}]" for i in range(n)) + ";"
    parts = "".join(f"[{src}{i}]{trim}={s - t0:.3f}:{e - t0:.3f},{setpts}=PTS-STARTPTS[{label}{i}];"
                    for i, (s, e) in enumerate(spans))
    concat = "".join(f"[{label}{i}]" for i in range(n)) + f"concat=n={n}:v={0 if audio else 1}:a={1 if audio else 0}[{label}];"
    return split + parts + concat


def assemble_pip(a, take: Path, W: int, H: int, xs: list[float], spans, cam_t0: float, scr_t0: float) -> None:
    p, m, r, blur = a.pip // 2 * 2, a.pad, 28, 24
    x, y = W - p - m, m
    # Square crop of the camera around your face, a little zoomed in.
    side = 1000
    cx = min(max(statistics.median(xs) - side / 2, 0), 1920 - side)
    with tempfile.TemporaryDirectory() as tmp:
        mask, shadow, edge = Path(tmp) / "m.png", Path(tmp) / "s.png", Path(tmp) / "e.png"
        rounded_mask(p, p, r, mask)
        mk = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        # Shadow: the square's shape, blurred, black at 55%, offset down a little.
        big = np.zeros((p + 4 * blur, p + 4 * blur), np.uint8)
        big[2 * blur:2 * blur + p, 2 * blur:2 * blur + p] = mk
        alpha = cv2.GaussianBlur(big.astype(np.float32), (0, 0), blur) * 0.55
        cv2.imwrite(str(shadow), np.dstack([np.zeros_like(big)] * 3 + [alpha.astype(np.uint8)]))
        # Edge: a 2 px light line along the rounded square, 35% opaque.
        ring = cv2.subtract(mk, cv2.erode(mk, np.ones((5, 5), np.uint8)))
        cv2.imwrite(str(edge), np.dstack([np.full_like(mk, 240)] * 3 + [(ring * 0.35).astype(np.uint8)]))
        fc = (
            f"[0:v]scale={W}:{H}:flags=lanczos[scr];"
            f"[1:v]crop={side}:{side}:{cx:.0f}:40,scale={p}:{p}:flags=lanczos,format=rgba[fv];[fv][2:v]alphamerge[face];"
            + cut_filter(spans, "S", "scr", scr_t0) + cut_filter(spans, "F", "face", cam_t0)
            + ("[5:a]anull[mic];" + cut_filter(spans, "A", "mic", cam_t0, audio=True) if a.audio else "")
            + f"[S][3:v]overlay={x - 2 * blur}:{y - 2 * blur + 12}:shortest=1[b0];"
            f"[b0][F]overlay={x}:{y}:shortest=1[b1];"
            + (f"[b1][6:v]overlay={x}:{y}:eof_action=pass[b2];" if a.overlay else "[b1]null[b2];")
            + f"[b2][4:v]overlay={x}:{y}:shortest=1,format=yuv420p[v]"
        )
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(take / "screen.mp4"), "-i", str(take / a.face),
               "-loop", "1", "-i", str(mask), "-loop", "1", "-i", str(shadow), "-loop", "1", "-i", str(edge),
               "-i", str(take / "take.mp4"), *(["-i", str(take / a.overlay)] if a.overlay else []),
               "-filter_complex", fc,
               "-map", "[v]", *(["-map", "[A]", "-c:a", "aac", "-b:a", "192k"] if a.audio else ["-an"]),
               "-c:v", "h264_videotoolbox", "-b:v", "20M", str(a.out)]
        subprocess.run(cmd, check=True)
    kept = sum(e - s for s, e in spans)
    print(f"{a.out}: {W}x{H}, terminal full frame, you {p}x{p} at ({x},{y}), {kept:.1f} s after {len(spans) - 1} cut(s)")


if __name__ == "__main__":
    main()
