# eyetrack

Webcam eye tracking in Rust for Apple Silicon Macs, with **look-and-talk**: look at a terminal
pane, speak, and your words are typed into it. Say "send" and they're sent.

https://github.com/user-attachments/assets/77dd1155-b621-4d5f-bcc0-e6fe9f0f7f40

*The 32-second teaser: one take, three AI agents, no hands. The pane you look at gets your words.
(Not playing? [Download it](docs/teaser.mp4).)*

- **Gaze from an ordinary webcam:** 2.1–2.7° mean error after a 1-minute calibration (best
  2.07°), measured on validation points never used for fitting. 8.6 ms per frame.
- **Look and talk:** the pane you look at when you start speaking is focused, and your speech is
  transcribed and pasted into it. Everything runs on your Mac: no audio leaves it.
- **Only your voice:** your lips must move and your voice must match your enrolled voice print, so
  a colleague talking or a video playing types nothing.
- **Safe by design:** text is pasted, never run. Enter is pressed only when you say "send", and
  only in an AI agent's pane (Claude Code, Codex, …), never in a shell.

## Requirements

- An Apple Silicon Mac (the gaze network runs on the Neural Engine) and macOS 13.4 or later.
- A webcam. Built for a Logitech MX Brio at 1080p; the built-in FaceTime camera works too. An
  MX Brio is picked automatically when connected.
- Rust (stable), [uv](https://docs.astral.sh/uv/) and Xcode or its command line tools, to fetch
  and convert the models.
- For look-and-talk: the Rex terminal, with its `rex` command on your `PATH`.

## Quick start

The models aren't in the repository. Fetch and convert them once (about 840 MB in `models/`;
the conversions also pull Python packages into throwaway environments). Read
[Models and licences](#models-and-licences) first:

```sh
scripts/convert-models.sh   # MediaPipe face detector and landmarks → ONNX
scripts/export-unigaze.sh   # UniGaze gaze network → Core ML (models/unigaze_b16.mlmodelc)
scripts/get-vad.sh          # Silero VAD (speech detection)
scripts/get-stt.sh          # Parakeet TDT 0.6B v3 (speech to text), WeSpeaker CAM++ (voice print)
```

Then calibrate, and try it:

```sh
cargo run --release -- --calibrate     # 1-minute calibration and an honest report; saved
cargo run --release -- --live          # full-screen live gaze with that calibration
cargo run --release -- --enroll-voice  # 1-minute voice print, so only your voice is typed
cargo run --release -- --rex           # look at a Rex pane and talk
```

macOS asks for camera (and, for `--rex`, microphone) access for your terminal the first time.

Other modes:

```sh
cargo run --release                    # camera preview: face mesh, eyes, gaze ray, normalized face
cargo run --release -- --frames 300    # headless: timing per stage, feature noise, blinks
cargo run --release -- --evaluate runs/calib-….csv   # refit and report a saved calibration
cargo run --release -- --lips-test     # labelled recording: your speech vs other voices
cargo run --release -- --list          # cameras and their formats
cargo run --release -- --help
```

In the preview, `M` toggles the face mesh, `S` saves `snapshot.ppm`, and `Esc` or `Q` quits.

## Look and talk (`--rex`)

![Look and talk in 7 seconds: you look at the right pane and ask for a change; the caption shows your words while the mouth box says you're speaking](docs/teaser-loop.gif)

One process, decoupled stages joined by timestamped events:

```
camera → gaze → pane under the gaze (dwell + fast path) ─┐
       → lip movement ──────────────────────────────────┤
mic → Silero VAD → speech start ─→ focus decision ───────┴→ rex focus
                 → speech end ──→ voice check (CAM++) → Parakeet → paste into the pane
```

- **Sound is the trigger.** The target is the pane you looked at in the second before speaking
  (at least half that time on one pane), and lip movement says it's you. Clear lip movement
  focuses the pane 0.27 s after you start; some movement, at 0.5 s. Lips that still look still
  then are judged over the whole utterance when it ends, so an "mm" before the words loses
  nothing.
- **The target holds while you speak.** It's fixed at the onset, wherever your eyes go after.
  Speech that resumes within 1.5 s goes to the same pane.
- **Voice check** against your enrolled voice print before anything is typed (your sentences
  score 0.80–0.88, other voices about 0; short phrases under 2 s pass at 0.15 if your lips moved).
- **Typing is a paste, never followed by Enter.** Saying just "send" presses Enter, only in an
  agent's pane, as Rex reports the pane's foreground program. Parakeet often hears a lone "send"
  as "sent", "sand", "second" or "centre"; those count too, but only on their own. A sentence
  ending in its own "Send." is typed, then sent.
- **"send" goes where your text went**: to the pane that last got text (within 15 s), even while
  you look at the camera or another pane.
- **It uses the session the Rex window shows**, named in its title. If that can't be told apart,
  nothing is typed.
- Measured: speech detected 0.27 s after it starts; Parakeet transcribes 3.4 s of speech in about
  90 ms on the CPU and loads in about 1 s.

## How it works

```
AVFoundation (1080p NV12 → BGRA, keeps only the newest frame)
  → BlazeFace detector (only when tracking is lost) → MediaPipe 478-point face landmarks
  → head pose: Umeyama fit of 52 rigid landmarks to the canonical face (also gives distance)
  → normalization (Zhang et al. 2018): virtual camera 600 mm from the face centre, f = 960,
    rolled with the head → 224×224 face image
  → UniGaze-B (ViT-B/16) on the Neural Engine via Core ML: gaze pitch and yaw in that camera
  → per-person correction (offset + gain on the angles) → ray from the face centre → screen
  → One Euro filter (in degrees of visual angle)
```

Normalization removes most head-pose and distance variation before the network sees the face.
That makes it robust to head movement, which is where an iris-landmark approach fails.

| File | What |
|---|---|
| `src/camera.rs` | AVFoundation capture via `objc2`; one-frame slot with buffer reuse |
| `src/face.rs` | face detector, crop from detection or landmarks, landmark model (ONNX Runtime, CPU) |
| `src/features.rs` | head pose, iris and lid features, blink detection |
| `src/gaze.rs` | normalization warp, UniGaze via Core ML, gaze geometry |
| `src/calib.rs` | calibration session, correction model, validation report, session files |
| `src/filter.rs` | One Euro filter |
| `src/focus.rs` | look and talk: pane under the gaze, lip activity, focus decisions |
| `src/voice.rs` | microphone, resampling, Silero VAD, speech segments |
| `src/dictate.rs` | voice check, transcription, paste and "send" rules |
| `src/stt.rs`, `src/speaker.rs`, `src/enroll.rs` | Parakeet, CAM++ voice print, enrolment |
| `src/rex.rs`, `src/windows.rs`, `src/overlay.rs` | Rex panes, on-screen windows, the pane highlight |
| `src/teaser.rs` | `--teaser` recording (see [Making the teaser](#making-the-teaser)) |
| `src/main.rs` | CLI, preview window and overlay, timing report |

## Measured (M3 Pro, MX Brio, 1080p)

| Stage | p50 |
|---|---|
| Face landmarks (ONNX Runtime CPU, 4 threads) | 2.9–4.7 ms |
| Gaze network (Core ML, Neural Engine, float16) | 4.7 ms |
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

Quitting early still saves and analyses what was recorded, but only a complete session becomes the
calibration for `--live`. Each screen keeps its own calibration
(`runs/calibration-<W>x<H>mm.csv`), since the camera sits on it.

- Model: ridge regression of (wanted angles − network angles). A strong penalty falls back to the
  raw network, so a calibration can't make things much worse. Inputs: the network angles (a
  per-person offset and gain); λ is chosen by leave-one-target-out cross-validation.
- Iris and lid features are not candidates. On a still-head calibration they won
  cross-validation (2.47° vs 3.26°), then reached 13.6° at 20–30° of head turn, because they
  shift with head pose.
- A head-sweep stage (4 dots looked at while moving the head, to learn head yaw and pitch terms)
  was tried and removed. In a real session it changed nothing measurable: check dots 2.28° vs
  2.18°, head test 3.31° vs 3.37°.
- Validation: 8 targets never used for fitting. **Accuracy** is the distance from the mean
  estimate to the target; **precision** is the scatter around that mean.
- Every session goes to `runs/calib-*.csv`. `--evaluate` refits a saved session, so model changes
  can be tested without a new session.

## Things worth knowing

- **Don't run UniGaze through ONNX Runtime's CoreML provider.** It formats the weights as decimal
  text and re-parses them on every start: 26 s to load, 5.8 GB of memory, a 1.5 GB cache. Native
  Core ML (`coremltools` → `.mlmodelc`, loaded with `objc2-core-ml`) takes 2.6 s.
- **Float16 on the Neural Engine is accurate enough.** On real face crops it is within 0.08° of the
  CPU (max 0.18°). On artificial inputs it differs by up to 1.2°, so test with real faces.
- **The face models stay on the CPU.** `ort` defaults to the "MaxEfficiency" device policy, which
  sends them to Core ML, where the landmark model takes 14 ms instead of 3 ms. `face.rs` sets
  `PreferCPU`.
- **Head pose is not a regression input.** In calibration the head barely moves, so its
  coefficients can't be learned: they turned a 1.3° head shift into a 12° gaze error.
- **Smoothing settings** (min cutoff 0.4 Hz, β 0.06, d cutoff 1 Hz) came from a sweep. At 20 fps,
  noise drops 2.25× and a 10° saccade is 90% followed within 110 ms.
- **Light your face.** In a dim room the camera drops to about 20–24 fps because auto-exposure
  lengthens the frame time. For 60 fps, add light or turn off RightLight in Logi Options+.
- **More pixels on the eyes improve accuracy.** At a 90° field of view each eye is only about
  60 px wide. With 65° in Logi Options+, calibrate once with `--fov 65`; later runs take the field
  of view from the saved calibration.
- `build.rs` links Clang's runtime library, because the prebuilt static ONNX Runtime needs
  `__isPlatformVersionAtLeast`.

## Models and licences

The code in this repository is MIT-licensed (see [LICENSE](LICENSE)). The models are downloaded
by the scripts and keep their own licences, which you accept by running the scripts:

| Model | Used for | Licence |
|---|---|---|
| [UniGaze-B](https://huggingface.co/UniGaze/UniGaze-models) | gaze | ModelGo MG-NC-RAI-2.0: **non-commercial** |
| [MediaPipe face detector and landmarker](https://github.com/google-ai-edge/mediapipe) | face, eyes, lips | Apache-2.0 |
| [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) ([ONNX](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx)) | speech to text | CC BY 4.0 |
| [WeSpeaker CAM++, VoxCeleb](https://github.com/wenet-e2e/wespeaker) | voice print | CC BY 4.0 (VoxCeleb models) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | speech detection | MIT (its LICENSE file) |

**Because of UniGaze, eyetrack as a whole can't be used commercially.**
`models/canonical_face_model.obj` is MediaPipe's canonical face mesh (Apache-2.0).

## Making the teaser

The video above was recorded and edited with tools in this repository, from one take:

- `--teaser DIR` (with `--rex`) records the camera, microphone, screen, face landmarks, gaze and
  every look-and-talk event on one clock.
- Your silhouette is the depth map from Apple's
  [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) (research-use weights,
  used here for a non-commercial demo). The eye and mouth boxes and the captions are drawn from
  the recorded landmarks and transcripts, so nothing in the overlay is faked.
- `scripts/teaser-*` turn a take into the final cut; [teaser/script.md](teaser/script.md) is the
  take's script. In order: `teaser-media.sh` (sync), `teaser-render.py` (depth look),
  `teaser-retime.py` (real speed), `teaser-captions.py` (overlay), `teaser-assemble.py` (layout,
  cuts from `teaser/final.json`).
