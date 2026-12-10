# eyetrack

Webcam eye tracking in Rust, built for a Logitech MX Brio on an Apple Silicon Mac.

Status: **M0–M5 working**:
- live 1080p capture; face and iris landmarks; head pose and blink detection;
- an appearance-based gaze network (UniGaze-B) on the Neural Engine;
- a 1-minute calibration with honest validation, saved for later use;
- smoothing;
- **look-and-talk dictation into Rex panes** (`--rex`): speak while looking at a terminal pane
  and it is focused and your words are typed into it.

Measured on validation dots never used for fitting, over three sessions: **2.1–2.7° mean
error** (best 2.07°: horizontal 1.0°, vertical 1.6°) and **0.6–0.9° precision** after smoothing. 8.6 ms per frame, 2.6 s to start.

## Run

```sh
cargo run --release -- --calibrate  # 1-minute calibration, report, G = live gaze; saved
cargo run --release -- --live       # live gaze with the saved calibration
cargo run --release -- --enroll-voice  # 1-minute voice print, so only your voice is typed
cargo run --release -- --rex        # look at a Rex pane and talk: focus + dictation
cargo run --release -- --lips-test  # labelled recording: own speech vs other voices
cargo run --release                 # camera preview: face mesh, eyes, gaze ray, normalized face
cargo run --release -- --frames 300 # headless: timing per stage, feature noise, blinks
cargo run --release -- --evaluate runs/calib-….csv  # refit and report a saved session
cargo run --release -- --list       # cameras and their formats
cargo run --release -- --help
```

In the preview: `M` toggles the face mesh, `S` saves `snapshot.ppm`, `Esc`/`Q` quits.
macOS asks for camera access for your terminal the first time.

The models are not in the repository:
- `scripts/convert-models.sh` makes the MediaPipe ONNX models;
- `scripts/export-unigaze.sh` makes `models/unigaze_b16.mlmodelc`;
- `scripts/get-vad.sh` downloads Silero VAD; `scripts/get-stt.sh` downloads Parakeet TDT 0.6B
  v3 (int8) and the WeSpeaker CAM++ speaker model.

Each screen keeps its own calibration (`runs/calibration-<W>x<H>mm.csv`), since the camera sits
on it. The camera is chosen automatically: an MX Brio if connected, else the built-in FaceTime
camera.

## Look and talk (`--rex`)

One process, decoupled stages joined by timestamped events:

```
camera → gaze → pane under the gaze (dwell + fast path) ─┐
       → lip movement ──────────────────────────────────┤
mic → Silero VAD → speech start ─→ focus decision ───────┴→ rex focus
                 → speech end ──→ voice check (CAM++) → Parakeet → paste into the pane
```

- **Trigger is sound**, the target is where you looked in the second before speaking (≥ 50%
  of the time on one pane), and lip movement says it is you. Clear lip movement focuses the
  pane 0.27 s after you start; some movement, at 0.5 s; lips that still look still then are
  judged over the whole utterance when it ends, so an "mm" before the words loses nothing.
- **The target holds while you speak**: it is fixed at the onset, wherever your eyes go after.
  Speech that resumes within 1.5 s of the last goes to the same pane.
- **Voice check** against your enrolled voice print before anything is typed (own sentences
  0.80–0.88, other voices ~0; short phrases under 2 s pass at 0.15 if your lips moved).
- **Typing is a paste, never followed by Enter.** Saying just "send" (Parakeet often hears
  "sent", "sand" or "second" when it is alone) presses Enter, and only in an agent's pane
  (Claude Code, Codex, …), as Rex reports the pane's foreground program. In a shell, Enter is
  never pressed for you. A sentence ending in its own "Send." is typed, then sent.
- **"send" goes where your text went**: to the pane that last got text (within 15 s), even
  while you look at the camera or another pane.
- Measured: speech detected 0.27 s after it starts; Parakeet transcribes 3.4 s of speech in
  about 90 ms on the CPU and loads in about 1 s.

## How it works

```
AVFoundation (1080p NV12 → BGRA, keeps only the newest frame)
  → BlazeFace detector (only when tracking is lost) → MediaPipe 478-point face landmarks
  → head pose: Umeyama fit of 52 rigid landmarks to the canonical face (also gives distance)
  → normalization (Zhang et al. 2018): virtual camera 600 mm from the face centre, f = 960,
    rolled with the head → 224×224 face image
  → UniGaze-B (ViT-B/16) on the Neural Engine via CoreML: gaze pitch/yaw in that camera
  → per-person correction (offset + gain on the angles) → ray from the face centre → screen
  → One Euro filter (in degrees of visual angle)
```

Normalization removes most head-pose and distance variation before the network sees the face.
That makes it robust to head movement, which was where the earlier iris-landmark approach failed.

| File | What |
|---|---|
| `src/camera.rs` | AVFoundation capture via `objc2`; one-frame slot with buffer reuse |
| `src/face.rs` | detector decoding, crop from detection or landmarks, landmark model (ONNX Runtime, CPU) |
| `src/features.rs` | head pose, iris and lid features, blink detection |
| `src/gaze.rs` | normalization warp, UniGaze via CoreML, gaze geometry |
| `src/calib.rs` | calibration session, correction model and its selection, validation report, session files |
| `src/filter.rs` | One Euro filter |
| `src/imgops.rs` | rotated bilinear crops, box downscaling |
| `src/main.rs` | CLI, preview window and overlay, timing report |

## Measured (M3 Pro, MX Brio, 1080p)

| Stage | p50 |
|---|---|
| Face landmarks (ONNX Runtime CPU, 4 threads) | 2.9–4.7 ms |
| Gaze network (CoreML, Neural Engine, float16) | 4.7 ms |
| Everything per frame | 8.6 ms |
| Startup (gaze model load) | 2.6 s |
| Memory | 0.44 GB |

| Validation (58 cm, 32" screen) | Error |
|---|---|
| Iris landmarks + ridge regression (still head) | 3.4° |
| Gaze network, uncalibrated | 3.9° |
| Gaze network + calibration | **2.07°** (accuracy 1.55°, precision 1.54° → 0.64° smoothed) |

Head test (looking at one dot while turning the head), by turn from the calibration pose:

| Turn | 0–10° | 10–20° | 20–30° | > 30° |
|---|---|---|---|---|
| Error | 2.3° | 3.0° | 4.9° | 9.9° |

## Calibration

The session starts by itself once your face has been tracked for 2 s and takes about 50 s:
1. 9 red dots, head still: calibration.
2. 8 red dots, head still: validation.
3. 1 green dot, moving your head: the head test.

Quitting early still saves and analyses what was recorded, but only a complete session becomes
the calibration for `--live`.

- Model: ridge regression of (wanted angles − network angles). A strong penalty falls back to the
  raw network, so a calibration cannot make things much worse. Inputs: the network angles
  (a per-person offset and gain); λ is chosen by leave-one-target-out cross-validation.
- Iris and lid features are not candidates. On a still-head calibration they won
  cross-validation (2.47° vs 3.26°), then reached 13.6° at 20–30° of head turn, because they
  shift with head pose.
- A head-sweep stage (4 dots looked at while moving the head, to learn head yaw/pitch terms)
  was also tried and removed. In a real session it changed nothing measurable: check dots 2.28° vs
  2.18°, head test 3.31° vs 3.37°. The synthetic test had assumed a clean linear head bias,
  which real data does not show.
- Validation: 8 targets never used for fitting. **Accuracy** is the distance from the mean
  estimate to the target; **precision** is the scatter around that mean.
- Every session goes to `runs/calib-*.csv`. The last good one is copied to
  `runs/calibration.csv`, which `--live` refits at start (milliseconds).
- `--evaluate` refits a saved session, so model changes can be tested without a new session.

## Teaser recording (`--teaser DIR`)

`cargo run --release -- --rex --fps 30 --teaser runs/teaser-take1` records a take while look-and-talk
runs: `video.mp4` (the frames the tracker processed), `audio.f32` (microphone), `frames.jsonl` (per
frame: time, 478 landmarks, blink, lip gap, gaze) and `events.jsonl` (speech, pane, voice check, typed
text), all on one clock, plus `screen.mp4`, the main display at 30 fps, lined up with the rest through
the system uptime clock. Ctrl-C stops it.

- `scripts/teaser-media.sh DIR` joins video and audio into `DIR/take.mp4` and writes `DIR/sync.json`
  (when camera, audio and screen start on the take's clock).
- Depth: [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) (weights are for
  research use; this is a non-commercial demo), e.g.
  `uv run depth-pro-2 predict -i DIR/video.mp4 -o DIR/depth-s -m depthpro2-s --save-png16`
  (about 2.5 s a frame at 1080p on an M3 Pro).
- `scripts/teaser-live.sh`: live depth from the camera with the saved look (`teaser/look.json`), in Apple's
  demo app (local branch `live-look` of the Depth Pro 2 clone, which adds palettes, curves, shading and
  views on keys; changes are saved back to the file).
- `uv run scripts/teaser-render.py DIR CLIP DEPTH16_DIR START_FRAME OUT.mp4` draws the depth
  (magma, lit) with green "eye" and red "mouth" boxes. `--stills N` for a few PNGs first.

## Things worth knowing

- **Licence:** the UniGaze weights are ModelGo MG-NC-RAI-2.0, **non-commercial**.
- **Don't run UniGaze through ONNX Runtime's CoreML provider.** It formats the weights as
  decimal text and re-parses them on every start: 26 s to load, 5.8 GB of memory, a 1.5 GB
  cache. Native CoreML (`coremltools` → `.mlmodelc`, loaded with `objc2-core-ml`) takes 2.6 s.
- **Float16 on the Neural Engine is accurate enough.** On real face crops it is within 0.08° of
  the CPU (max 0.18°). On artificial inputs it differs by up to 1.2°, so test with real faces.
- **The face models stay on the CPU.** `ort` defaults to the "MaxEfficiency" device policy,
  which sends them to CoreML, where the landmark model takes 14 ms instead of 3 ms.
  `face.rs` sets `PreferCPU`.
- **Head pose is not a regression input.** In calibration the head barely moves, so its
  coefficients cannot be learned: they turned a 1.3° head shift into a 12° gaze error.
- **Smoothing settings** (min cutoff 0.4 Hz, β 0.06, d cutoff 1 Hz) came from a sweep. At 20 fps,
  noise drops 2.25× and a 10° saccade is 90% followed within 110 ms. At higher frame rates both
  improve.
- **The camera drops to about 20–24 fps in a dim room** because auto-exposure lengthens the
  frame time. For 60 fps, add light or turn off RightLight in Logi Options+.
- **More pixels on the eyes improve accuracy.** At 90° field of view each eye is only about 60 px
  wide. With 65° in Logi Options+, calibrate once with `--fov 65`. Each session stores its
  field of view, and later runs (`--live`, preview) take it from the saved calibration.
- `build.rs` links Clang's runtime library, because the prebuilt static ONNX Runtime needs
  `__isPlatformVersionAtLeast`.
