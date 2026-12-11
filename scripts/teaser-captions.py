# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Captions and the mouth detection box for the corner window of the PiP teaser, as a transparent
video on the final (cut) timeline: overlay it on the window in scripts/teaser-assemble.py.

- Whenever your face is tracked: a green box around each eye, tagged "eye".
- While you speak: a red box around your mouth (from the recorded lip landmarks), tagged
  "mouth · speaking".
- From each utterance's start until 0.8 s after its end: the transcript, centred on a dark
  rounded pill at the bottom of the window; a "send" shows as "send ⏎".

Timing: utterance start and end from events.jsonl (speech detector), text as typed into the pane.

uv run scripts/teaser-captions.py [OUT.mov] [--pip 360]
"""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
FPS = 30
HOLD, FADE_IN, FADE_OUT = 0.8, 0.15, 0.25
RED, GREEN = (255, 40, 40), (0, 230, 0)
SF = "/System/Library/Fonts/SFNS.ttf"
MONO = "/System/Library/Fonts/SFNSMono.ttf"
LIPS = (61, 291, 0, 17)  # mouth corners, upper and lower lip centre
EYES = (  # eye contours (subject's right eye, then left)
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
)


def font(path: str, size: int, style: bytes) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size)
    try:
        f.set_variation_by_name(style)  # by name: SF's first axis is width, not weight
    except Exception:
        pass
    return f


def keep_segments(cuts, start, end):
    keep, t = [], start
    for a, b in sorted(cuts):
        if a > t:
            keep.append((t, min(a, end)))
        t = max(t, b)
    if t < end:
        keep.append((t, end))
    return keep


def utterances(take: Path) -> list[tuple[float, float, str]]:
    """(start, end, text) on the take's clock, text as typed (or "send ⏎" for an Enter)."""
    ev = [json.loads(l) for l in (take / "events.jsonl").read_text().splitlines()]
    starts = [e["t"] for e in ev if e["kind"] == "speech_start"]
    ends = [e["t"] for e in ev if e["kind"] == "speech_end"]
    out = []
    for s, e in zip(starts, ends):
        text = None
        for x in ev:
            if x["kind"] == "typed" and abs(x["t"] - x["onset_ago"] - s) < 0.3:
                text = x["text"].strip()
            elif x["kind"] == "enter" and s <= x["t"] <= e + 2.5 and text is None:
                text = "send ⏎"
        if text:
            out.append((s, e, text))
    return out


def wrap(d: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def main() -> None:
    final = json.loads((REPO / "teaser/final.json").read_text())
    take = REPO / final["take"]
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path, default=take / "captions.mov")
    ap.add_argument("--pip", type=int, default=360)
    a = ap.parse_args()
    P = a.pip // 2 * 2

    sync = json.loads((take / "sync.json").read_text())
    cam_t0 = sync["camera_t0"]
    frames = [json.loads(l) for l in (take / "frames.jsonl").read_text().splitlines()]
    spans = keep_segments(final.get("cuts", []), cam_t0, frames[-1]["t"])
    total = sum(e - s for s, e in spans)
    says = utterances(take)

    # The window shows the camera crop x cx..cx+1000, y 40..1040 (as teaser-assemble.py), scaled to P.
    xs = sorted(f["face"][1][0] for f in frames if f.get("face"))
    cx = min(max(xs[len(xs) // 2] - 500, 0), 1920 - 1000)
    k = P / 1000
    to_win = lambda x, y: ((x - cx) * k, (y - 40) * k)

    f_cap = font(SF, 19, b"Semibold")
    f_tag = font(MONO, 13, b"Semibold")
    enc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
         "-s", f"{P}x{P}", "-r", str(FPS), "-i", "-", "-c:v", "qtrle", str(a.out)], stdin=subprocess.PIPE)
    box = None  # smoothed mouth box
    eye_boxes: list = [None, None]

    def tagged(d, rect, colour, label, ink):
        x0, y0, x1, y1 = rect
        d.rectangle((x0, y0, x1, y1), outline=colour, width=2)
        tw = d.textlength(label, font=f_tag)
        d.rectangle((x0 - 1, y0 - 20, x0 + tw + 10, y0), fill=colour)
        d.text((x0 + 5, y0 - 17), label, font=f_tag, fill=ink)
    fi = 0
    for n in range(round(total * FPS)):
        # Output time → take clock.
        o, t = n / FPS, None
        for s, e in spans:
            if o < e - s:
                t = s + o
                break
            o -= e - s
        im = Image.new("RGBA", (P, P), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if t is not None:
            while fi + 1 < len(frames) and frames[fi + 1]["t"] <= t:
                fi += 1
            speaking = any(s <= t <= e for s, e, _ in says)
            face = frames[fi].get("face")
            if face:
                for j, eye in enumerate(EYES):
                    pts = [to_win(*face[i]) for i in eye]
                    xs_, ys_ = [p[0] for p in pts], [p[1] for p in pts]
                    w, h = max(xs_) - min(xs_), max(ys_) - min(ys_)
                    target = (min(xs_) - 0.25 * w, min(ys_) - 0.9 * h, max(xs_) + 0.25 * w, max(ys_) + 0.9 * h)
                    prev = eye_boxes[j]
                    eye_boxes[j] = target if prev is None else tuple(0.6 * b + 0.4 * c for b, c in zip(prev, target))
                    tagged(d, eye_boxes[j], GREEN, "eye", (0, 0, 0))
            else:
                eye_boxes = [None, None]
            if speaking and face:
                pts = [to_win(*face[i]) for i in LIPS]
                target = (min(p[0] for p in pts) - 12, min(p[1] for p in pts) - 8,
                          max(p[0] for p in pts) + 12, max(p[1] for p in pts) + 8)
                box = target if box is None else tuple(0.6 * b + 0.4 * c for b, c in zip(box, target))
                tagged(d, box, RED, "mouth · speaking", "white")
            else:
                box = None
            for s, e, text in says:
                if s <= t <= e + HOLD:
                    alpha = min(1.0, (t - s) / FADE_IN, (e + HOLD - t) / FADE_OUT)
                    lines = wrap(d, text, f_cap, P - 44)[:3]
                    lh = 24
                    h = lh * len(lines) + 16
                    y = P - 14 - h
                    cap = Image.new("RGBA", (P, P), (0, 0, 0, 0))
                    cd = ImageDraw.Draw(cap)
                    cd.rounded_rectangle((12, y, P - 12, y + h), 12, fill=(8, 8, 12, round(190 * alpha)))
                    for i, line in enumerate(lines):
                        cd.text((P / 2, y + 8 + i * lh), line, font=f_cap, fill=(255, 255, 255, round(255 * alpha)),
                                anchor="ma")
                    im = Image.alpha_composite(im, cap)
                    d = ImageDraw.Draw(im)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    enc.wait()
    shown = [(round(s, 2), txt) for s, e, txt in says if any(a <= s < b for a, b in spans)]
    print(f"{a.out}: {P}x{P}, {total:.1f} s, captions: {shown}")


if __name__ == "__main__":
    main()
