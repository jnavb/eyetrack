# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "matplotlib"]
# ///
"""Composite a --teaser take: footage blended with its Depth Pro 2 depth, plus the tracker's
detections (green boxes on the eyes, red on the mouth). No text on screen.

uv run scripts/teaser-render.py TAKE_DIR CLIP.mp4 DEPTH16_DIR START_FRAME OUT.mp4 --metres-scale S
    [--look teaser/look.json] [--no-boxes] [--stills N]

START_FRAME: the clip's first frame as a line number (0-based) of TAKE_DIR/frames.jsonl.
--metres-scale: Depth Pro 2 prints it per video ("16-bit PNG: depth in meters = S / value").
--look: the live app's saved look (palette, curve, range, gamma, shading, view), with the colour
range fitted as the app fits it: 5th to 95th percentile of the scene's depth over the first second,
times the look's near and far scales.

One output frame per camera frame, written at the clip's nominal rate: run
scripts/teaser-retime.py on the result for real speed.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from matplotlib import colormaps

LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EYES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
]
MAGMA = (colormaps["magma"](np.linspace(0, 1, 256))[:, :3][:, ::-1] * 255).astype(np.uint8)  # BGR


METRES_SCALE = 32096.44  # replaced by --metres-scale


def metres_of(png16: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.where(png16 > 0, METRES_SCALE / png16.astype(np.float32), np.inf)


def scene_range(png16: np.ndarray) -> tuple[float, float]:
    """5th and 95th percentile of the depth, sampled every 8 pixels (as the live app does)."""
    m = metres_of(png16[::8, ::8])
    m = m[np.isfinite(m)]
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def look_colour(metres: np.ndarray, look: dict, near: float, far: float) -> np.ndarray:
    """The live app's colouring (Render.swift), in BGR."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if look["curve"] == "inverse":
            t = (1 / metres - 1 / far) / (1 / near - 1 / far)
        elif look["curve"] == "linear":
            t = 1 - (metres - near) / (far - near)
        else:
            t = 1 - np.log(metres / near) / np.log(far / near)
    t = np.clip(np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0), 0, 1)
    if look.get("invert"):
        t = 1 - t
    t = t ** look.get("gamma", 1)
    name = {"grey": "gray"}.get(look["palette"], look["palette"])
    lut = (colormaps[name](np.linspace(0, 1, 256))[:, :3][:, ::-1] * 255).astype(np.uint8)
    return lut[(t * 255).astype(np.uint8)]


def depth_colour(png16: np.ndarray, near: float, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse depth (16-bit) → magma image and depth in metres. The scale is linear in inverse
    depth, like the model's own output: the face gets most of the colours, the room stays dim."""
    metres = metres_of(png16)
    with np.errstate(divide="ignore"):
        k = (1 / metres - 1 / far) / (1 / near - 1 / far)
    k = np.clip(k, 0, 1) ** 1.3
    return MAGMA[(k * 255).astype(np.uint8)], metres


GREEN, RED = (0, 255, 0), (0, 0, 255)  # BGR


def box(img: np.ndarray, pts: np.ndarray, pad_x: float, pad_y: float, colour, label: str) -> None:
    """Detector-style box around `pts` with its class name in a filled tag at the top left."""
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    dx, dy = (x1 - x0) * pad_x, (y1 - y0) * pad_y
    x0, y0, x1, y1 = int(x0 - dx), int(y0 - dy), int(x1 + dx), int(y1 + dy)
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2, cv2.LINE_AA)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
    (tw, th), base = cv2.getTextSize(label, font, scale, thick)
    ty = y0 - th - base - 6 if y0 - th - base - 6 >= 0 else y0  # above the box, else inside
    cv2.rectangle(img, (x0 - 1, ty), (x0 + tw + 10, ty + th + base + 6), colour, -1)
    ink = (0, 0, 0) if colour == GREEN else (255, 255, 255)
    cv2.putText(img, label, (x0 + 5, ty + th + 3), font, scale, ink, thick, cv2.LINE_AA)


def shade(colour: np.ndarray, metres: np.ndarray, f_px: float) -> np.ndarray:
    """Light the depth surface from the upper left, so the face reads as a sculpted shape."""
    # Millimetre ripples in the depth would turn into moving waves once lit: light a smoothed
    # surface (bilateral keeps the outline sharp).
    z = np.where(np.isfinite(metres), metres, 0).astype(np.float32)
    z = cv2.bilateralFilter(z, 0, 0.03, 9)
    z = cv2.GaussianBlur(z, (0, 0), 5)
    # Surface slope per pixel, in metres per metre sideways.
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8 * f_px / np.maximum(z, 1e-3)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8 * f_px / np.maximum(z, 1e-3)
    n = np.dstack([-gx, -gy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.45, -0.55, 0.7], dtype=np.float32)
    light /= np.linalg.norm(light)
    lambert = np.clip(n @ light, 0, 1)
    k = (0.55 + 0.55 * lambert)[..., None]
    return np.clip(colour.astype(np.float32) * k, 0, 255).astype(np.uint8)


def draw(over: np.ndarray, info: dict) -> np.ndarray:
    """Boxes drawn straight onto the picture, in pure green and red."""
    pts = info.get("face")
    if not pts:
        return over
    p = np.array(pts, dtype=np.float32)
    for eye in EYES:
        box(over, p[eye], 0.25, 0.9, GREEN, "eye")
    box(over, p[LIPS_OUTER], 0.15, 0.3, RED, "mouth")
    return over


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("take", type=Path)
    ap.add_argument("clip", type=Path)
    ap.add_argument("depth", type=Path)
    ap.add_argument("start", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mix", type=float, default=1.0, help="0 = footage only, 1 = depth only")
    ap.add_argument("--range", type=float, default=2.5, help="metres behind the nose where the colours reach black")
    ap.add_argument("--no-shade", dest="shade", action="store_false", help="flat depth colours")
    ap.add_argument("--stills", type=int, default=0, help="only save N stills as PNG")
    ap.add_argument("--metres-scale", type=float, required=True, help="S in Depth Pro 2's 'depth in meters = S / value'")
    ap.add_argument("--look", type=Path, help="the live app's look.json")
    ap.add_argument("--no-boxes", dest="boxes", action="store_false", help="depth only, no eye and mouth boxes")
    a = ap.parse_args()
    global METRES_SCALE
    METRES_SCALE = a.metres_scale
    look = json.loads(a.look.read_text()) if a.look else None

    lines = (a.take / "frames.jsonl").read_text().splitlines()
    depths = sorted(a.depth.glob("*.png"))
    cap = cv2.VideoCapture(str(a.clip))
    n = len(depths)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    still_at = set(np.linspace(0, n - 1, a.stills).astype(int)) if a.stills else set()
    enc = None
    if not a.stills:
        w, h = int(cap.get(3)), int(cap.get(4))
        enc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p",
             str(a.out)],
            stdin=subprocess.PIPE,
        )
    ref, smooth = 0.65, None
    if look:
        # The app's calibration: percentile range over the first second, averaged in log space.
        ranges = [scene_range(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)) for p in depths[: int(fps)]]
        near0, far0 = (float(np.exp(np.mean(np.log(v)))) for v in zip(*ranges))
        far_l = max(far0 * look["farScale"], near0 * look["nearScale"] * 1.01)
        near_l = min(near0 * look["nearScale"], far_l / 1.01)
        print(f"look: scene {near0:.2f}–{far0:.2f} m → colours {near_l:.2f}–{far_l:.2f} m, "
              f"{look['palette']}, {look['curve']}")
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if a.stills and i not in still_at:
            continue
        info = json.loads(lines[a.start + i]) if a.start + i < len(lines) else {}
        png = cv2.imread(str(depths[i]), cv2.IMREAD_UNCHANGED)
        if png.shape[:2] != frame.shape[:2]:
            png = cv2.resize(png, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        # Colour range around the face: nose tip brightest, ~0.6 m behind it dark.
        nose = None
        if info.get("face"):
            x, y = (int(v) for v in info["face"][1])
            if 0 <= y < png.shape[0] and 0 <= x < png.shape[1] and png[y, x] > 0:
                nose = METRES_SCALE / float(png[y, x])
        ref = nose if nose else (ref if i else 0.65)
        if look:
            metres = metres_of(png)
            colour = look_colour(metres, look, near_l, far_l)
            a.shade = look.get("shading", 0) > 0
            a.mix = look["blend"] if look["view"] == "blend" else 1.0
        else:
            colour, metres = depth_colour(png, ref - 0.03, ref + a.range)
        if a.shade:
            m = np.where(np.isfinite(metres), metres, 0).astype(np.float32)
            smooth = m if smooth is None else cv2.addWeighted(smooth, 0.6, m, 0.4, 0)
            colour = shade(colour, smooth, 1451.6 * frame.shape[1] / 1920)
        base = cv2.addWeighted(frame, 1 - a.mix, colour, a.mix, 0)
        out = draw(base.copy(), info) if a.boxes else base
        if a.stills:
            cv2.imwrite(str(a.out.with_name(f"{a.out.stem}-{i:03d}.png")), out)
        else:
            enc.stdin.write(out.tobytes())
    if enc:
        enc.stdin.close()
        enc.wait()


if __name__ == "__main__":
    main()
