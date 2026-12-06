//! Face and iris landmarks: MediaPipe's BlazeFace (short range) detector plus the 478-point
//! face landmark model (468 mesh points + 2×5 iris points), run with ONNX Runtime.
//!
//! Like MediaPipe, the detector only runs when there is no face being tracked; otherwise the
//! next crop is derived from the previous frame's landmarks.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::TensorRef;

use crate::imgops::{Bgra, Norm, Roi, downscale_bgra, warp_rgb_f32};

/// 4 threads: landmark model 2.1 ms (1 thread: 5.2 ms, 2: 3.3 ms) on an M3 Pro.
const INFERENCE_THREADS: usize = 4;
const DET_SIZE: usize = 128;
const LM_SIZE: usize = 256;
/// Downscale factor applied to the frame before building the detector input (anti-aliasing).
const DET_PREDOWN: usize = 4;
const DET_THRESHOLD: f32 = 0.5;
const PRESENCE_THRESHOLD: f32 = 0.5;
/// The landmark crop is this much larger than the face (MediaPipe uses 1.5).
const ROI_SCALE: f32 = 1.5;

pub const NUM_LANDMARKS: usize = 478;
/// Iris centres: 468 = subject's right eye (image left), 473 = subject's left eye.
pub const RIGHT_IRIS: [usize; 5] = [468, 469, 470, 471, 472];
pub const LEFT_IRIS: [usize; 5] = [473, 474, 475, 476, 477];
/// Eye corners (outer, inner).
pub const RIGHT_EYE_CORNERS: (usize, usize) = (33, 133);
pub const LEFT_EYE_CORNERS: (usize, usize) = (263, 362);
/// Eyelid contours, in order around the eye.
pub const RIGHT_EYE_CONTOUR: [usize; 16] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
pub const LEFT_EYE_CONTOUR: [usize; 16] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];

/// Landmarks in full-resolution image pixels. `z` is relative depth in the same pixel scale.
#[derive(Clone)]
pub struct Face {
    pub points: Vec<[f32; 3]>,
    pub roi: Roi,
    /// True if this frame needed the detector (tracking was lost).
    pub detected: bool,
}

impl Face {
    pub fn xy(&self, i: usize) -> (f32, f32) {
        (self.points[i][0], self.points[i][1])
    }
    /// In-plane rotation of the face: angle of the line between the outer eye corners.
    pub fn roll(&self) -> f32 {
        let (ax, ay) = self.xy(RIGHT_EYE_CORNERS.0);
        let (bx, by) = self.xy(LEFT_EYE_CORNERS.0);
        (by - ay).atan2(bx - ax)
    }
}

#[derive(Default, Clone, Copy)]
pub struct Timings {
    pub detect_ms: f32,
    pub prep_ms: f32,
    pub landmarks_ms: f32,
}

pub struct FaceTracker {
    detector: Session,
    landmarker: Session,
    anchors: Vec<(f32, f32)>,
    det_input: Vec<f32>,
    lm_input: Vec<f32>,
    small: Vec<u8>,
    tracked: Option<Roi>,
    pub timings: Timings,
}

fn session(env: &Environment, path: &Path) -> Result<Session> {
    let e = |e: ort::Error<_>| anyhow!("{e}");
    Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(e)?
        .with_intra_threads(INFERENCE_THREADS)
        .map_err(e)?
        // `ort` defaults to the MaxEfficiency device policy, which on macOS hands these graphs to
        // CoreML's Neural Engine path: ~14 ms per landmark run instead of ~2 ms on the CPU.
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(e)?
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))
}

/// SSD anchors for BlazeFace short range: 16×16 grid × 2 anchors + 8×8 grid × 6 anchors = 896.
fn blazeface_anchors() -> Vec<(f32, f32)> {
    let mut a = Vec::with_capacity(896);
    for (stride, per_cell) in [(8usize, 2usize), (16, 6)] {
        let n = DET_SIZE / stride;
        for y in 0..n {
            for x in 0..n {
                for _ in 0..per_cell {
                    a.push(((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32));
                }
            }
        }
    }
    a
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-100.0, 100.0)).exp())
}

impl FaceTracker {
    pub fn new(env: &Environment, models: &Path) -> Result<Self> {
        Ok(FaceTracker {
            detector: session(env, &models.join("face_detector.onnx"))?,
            landmarker: session(env, &models.join("face_landmarks_detector.onnx"))?,
            anchors: blazeface_anchors(),
            det_input: Vec::new(),
            lm_input: Vec::new(),
            small: Vec::new(),
            tracked: None,
            timings: Timings::default(),
        })
    }

    /// Find the most confident face and return the landmark crop for it.
    fn detect(&mut self, img: Bgra) -> Result<Option<Roi>> {
        let (sw, sh) = downscale_bgra(img, DET_PREDOWN, &mut self.small);
        let small = Bgra {
            width: sw,
            height: sh,
            data: &self.small,
        };
        // Letterbox: a square covering the whole frame, centred.
        let side = sw.max(sh) as f32;
        let letterbox = Roi {
            cx: sw as f32 / 2.0,
            cy: sh as f32 / 2.0,
            w: side,
            h: side,
            angle: 0.0,
        };
        warp_rgb_f32(
            small,
            &letterbox,
            DET_SIZE,
            DET_SIZE,
            Norm::Signed,
            &mut self.det_input,
        );

        let out = self.detector.run(ort::inputs![
            "input" => TensorRef::from_array_view(([1usize, DET_SIZE, DET_SIZE, 3], &*self.det_input))?
        ])?;
        let (_, reg) = out["regressors"].try_extract_tensor::<f32>()?;
        let (_, cls) = out["classificators"].try_extract_tensor::<f32>()?;

        let Some((best, score)) = cls
            .iter()
            .map(|&c| sigmoid(c))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return Ok(None);
        };
        if score < DET_THRESHOLD {
            return Ok(None);
        }
        let r = &reg[best * 16..best * 16 + 16];
        let (ax, ay) = self.anchors[best];
        let s = DET_SIZE as f32;
        // Normalized letterbox coords → full-resolution image pixels.
        let k = DET_PREDOWN as f32;
        let to_img = |u: f32, v: f32| {
            let (x, y) = letterbox.image_point(u, v);
            (x * k, y * k)
        };
        let (cx, cy) = to_img(r[0] / s + ax, r[1] / s + ay);
        let size = (r[2] / s).max(r[3] / s) * side * k;
        // Keypoints 0 and 1 are the subject's right and left eye.
        let (rx, ry) = to_img(r[4] / s + ax, r[5] / s + ay);
        let (lx, ly) = to_img(r[6] / s + ax, r[7] / s + ay);
        let angle = (ly - ry).atan2(lx - rx);
        let side = size * ROI_SCALE;
        Ok(Some(Roi {
            cx,
            cy,
            w: side,
            h: side,
            angle,
        }))
    }

    /// Next frame's crop from this frame's landmarks: bounding box in the face's rotated frame.
    fn roi_from_landmarks(points: &[[f32; 3]], angle: f32) -> Roi {
        let (s, c) = angle.sin_cos();
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in &points[..468] {
            let u = p[0] * c + p[1] * s;
            let v = -p[0] * s + p[1] * c;
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let (um, vm) = ((u0 + u1) / 2.0, (v0 + v1) / 2.0);
        let side = (u1 - u0).max(v1 - v0) * ROI_SCALE;
        Roi {
            cx: um * c - vm * s,
            cy: um * s + vm * c,
            w: side,
            h: side,
            angle,
        }
    }

    /// Time the landmark model alone on a constant input (no camera).
    pub fn bench_landmarks(&mut self, runs: usize) -> Result<Vec<f32>> {
        self.lm_input.clear();
        self.lm_input.resize(LM_SIZE * LM_SIZE * 3, 0.5);
        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t = Instant::now();
            let _ = self
                .landmarker
                .run(ort::inputs![TensorRef::from_array_view((
                    [1usize, LM_SIZE, LM_SIZE, 3],
                    &*self.lm_input
                ))?])?;
            times.push(t.elapsed().as_secs_f32() * 1e3);
        }
        Ok(times)
    }

    /// Track the face in a new frame. Returns `None` when no face is visible.
    pub fn process(&mut self, img: Bgra) -> Result<Option<Face>> {
        self.timings = Timings::default();
        let mut detected = false;
        let roi = match self.tracked {
            Some(roi) => roi,
            None => {
                let t = Instant::now();
                let roi = self.detect(img)?;
                self.timings.detect_ms = t.elapsed().as_secs_f32() * 1e3;
                detected = true;
                match roi {
                    Some(r) => r,
                    None => return Ok(None),
                }
            }
        };

        let t = Instant::now();
        warp_rgb_f32(img, &roi, LM_SIZE, LM_SIZE, Norm::Unit, &mut self.lm_input);
        self.timings.prep_ms = t.elapsed().as_secs_f32() * 1e3;

        let t = Instant::now();
        let out = self
            .landmarker
            .run(ort::inputs![TensorRef::from_array_view((
                [1usize, LM_SIZE, LM_SIZE, 3],
                &*self.lm_input
            ))?])?;
        let (_, raw) = out[0].try_extract_tensor::<f32>()?;
        let (_, presence) = out[1].try_extract_tensor::<f32>()?;
        let presence = sigmoid(presence[0]);
        self.timings.landmarks_ms = t.elapsed().as_secs_f32() * 1e3;

        if presence < PRESENCE_THRESHOLD {
            self.tracked = None;
            return Ok(None);
        }
        let n = LM_SIZE as f32;
        let zscale = roi.w / n;
        let points: Vec<[f32; 3]> = raw
            .chunks_exact(3)
            .take(NUM_LANDMARKS)
            .map(|p| {
                let (x, y) = roi.image_point(p[0] / n, p[1] / n);
                [x, y, p[2] * zscale]
            })
            .collect();
        let face = Face {
            points,
            roi,
            detected,
        };
        self.tracked = Some(Self::roi_from_landmarks(&face.points, face.roll()));
        Ok(Some(face))
    }
}
