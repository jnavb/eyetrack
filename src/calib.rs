//! Calibration to screen coordinates and its validation.
//!
//! Session: 9 calibration targets (3×3 grid), 8 different validation targets, then a head test:
//! one fixed target you keep looking at while slowly turning and nodding your head.
//!
//! Gaze comes from the UniGaze network (`gaze.rs`), which already handles head pose through
//! data normalization. Calibration learns a small per-person correction to the network's
//! normalized pitch/yaw: a ridge regression of (wanted angles − network angles) on the network
//! angles (a per-person offset and gain). The ridge pulls the correction towards zero,
//! so with little evidence the model falls back to the raw network instead of to a constant.
//! The corrected angles are turned back into a ray and intersected with the screen.
//!
//! Geometry: the camera sits at the top centre of the screen, its image not mirrored; the screen
//! lies in the camera's z = 0 plane.
//!
//! The feature set and the ridge strength are chosen by leave-one-target-out cross-validation on
//! the calibration targets only. Every session's raw samples are written to a CSV, and
//! `--evaluate FILE` refits and reports one without a new session.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use minifb::{Key, KeyRepeat, ScaleMode, Window, WindowOptions};
use nalgebra::{DMatrix, DVector, Matrix3, Vector3};
use objc2_core_graphics::{CGDisplayBounds, CGDisplayScreenSize, CGMainDisplayID};

use crate::camera::Camera;
use crate::face::FaceTracker;
use crate::features::{FeatureExtractor, Features};
use crate::filter::OneEuro;
use crate::gaze::{Gaze, GazeNet, Intrinsics};
use crate::imgops::Bgra;

// ---------------------------------------------------------------------------------------------
// Screen geometry.

#[derive(Clone, Copy, Debug)]
pub struct Screen {
    /// Size in points (the window coordinate system).
    pub w_pt: f64,
    pub h_pt: f64,
    /// Physical size.
    pub w_mm: f64,
    pub h_mm: f64,
}

impl Screen {
    pub fn main() -> Result<Screen> {
        let id = CGMainDisplayID();
        let b = CGDisplayBounds(id);
        let mm = CGDisplayScreenSize(id);
        if mm.width <= 0.0 || mm.height <= 0.0 {
            bail!("the main display does not report its physical size");
        }
        Ok(Screen {
            w_pt: b.size.width,
            h_pt: b.size.height,
            w_mm: mm.width,
            h_mm: mm.height,
        })
    }
    fn to_mm(self, n: [f64; 2]) -> [f64; 2] {
        [n[0] * self.w_mm, n[1] * self.h_mm]
    }
}

/// Lens centre above the top edge of the screen's active area.
const CAMERA_ABOVE_MM: f64 = 15.0;

/// A screen point (mm from the top-left corner) in camera coordinates (mm; x right, y down,
/// z away from the camera). The camera faces the user, so its x axis runs right-to-left on the
/// screen.
pub fn screen_to_camera(screen: &Screen, p: [f64; 2]) -> Vector3<f64> {
    Vector3::new(screen.w_mm / 2.0 - p[0], p[1] + CAMERA_ABOVE_MM, 0.0)
}

/// Where a gaze ray (camera coordinates) meets the screen plane, in screen millimetres.
pub fn hit_screen(screen: &Screen, origin: Vector3<f64>, dir: Vector3<f64>) -> Option<[f64; 2]> {
    if dir.z >= -1e-6 {
        return None;
    }
    let p = origin + dir * (-origin.z / dir.z);
    Some([screen.w_mm / 2.0 - p.x, p.y - CAMERA_ABOVE_MM])
}

/// Calibration targets (normalized screen coordinates): 3×3 grid, snake order.
const CALIB_TARGETS: [[f64; 2]; 9] = [
    [0.1, 0.1],
    [0.5, 0.1],
    [0.9, 0.1],
    [0.9, 0.5],
    [0.5, 0.5],
    [0.1, 0.5],
    [0.1, 0.9],
    [0.5, 0.9],
    [0.9, 0.9],
];
/// Validation targets: none coincides with a calibration target.
const VALID_TARGETS: [[f64; 2]; 8] = [
    [0.3, 0.3],
    [0.7, 0.3],
    [0.7, 0.7],
    [0.3, 0.7],
    [0.5, 0.3],
    [0.7, 0.5],
    [0.5, 0.7],
    [0.3, 0.5],
];
const HEAD_TARGET: [f64; 2] = [0.5, 0.5];

const AUTO_START_S: f32 = 2.0;
const MOVE_S: f32 = 0.5;
const SETTLE_S: f32 = 0.5;
const COLLECT_S: f32 = 1.0;
const HEAD_TEST_S: f32 = 10.0;

// ---------------------------------------------------------------------------------------------
// Observations and the correction model.

fn row_major(m: &Matrix3<f64>) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = m[(r, c)];
        }
    }
    out
}

/// What one frame contributes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Obs {
    /// Network output, normalized pitch/yaw (radians).
    pub net: [f64; 2],
    /// Face centre, camera coordinates (mm).
    pub origin: [f64; 3],
    /// Camera → normalized camera rotation, row-major.
    pub rotation: [f64; 9],
    /// Iris offsets per eye (eye widths, head frame).
    pub iris: [[f64; 2]; 2],
    /// Upper and lower lid heights per eye (eye widths, head frame).
    pub lids: [[f64; 2]; 2],
    /// Head pose (radians), for reporting.
    pub yaw: f64,
    pub pitch: f64,
}

impl Obs {
    pub fn new(f: &Features, g: &Gaze) -> Obs {
        Obs {
            net: g.pitchyaw,
            origin: [g.origin.x, g.origin.y, g.origin.z],
            rotation: row_major(&g.norm_rotation),
            iris: [0, 1].map(|i| [f.eyes[i].iris[0] as f64, f.eyes[i].iris[1] as f64]),
            lids: [0, 1].map(|i| [f.eyes[i].lids[0] as f64, f.eyes[i].lids[1] as f64]),
            yaw: f.pose.yaw as f64,
            pitch: f.pose.pitch as f64,
        }
    }

    fn gaze(&self) -> Gaze {
        Gaze {
            pitchyaw: self.net,
            origin: Vector3::from(self.origin),
            norm_rotation: Matrix3::from_row_slice(&self.rotation),
        }
    }

    /// Angle subtended by `mm` on the screen at this frame's viewing distance, in degrees.
    fn deg(&self, mm: f64) -> f64 {
        (mm / self.origin[2]).atan().to_degrees()
    }
}

/// Candidate inputs of the correction, simplest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureSet {
    /// Network pitch/yaw: a per-person offset and gain (affine correction).
    Net,
}

/// Tried and rejected on real sessions:
/// - iris and lid features: they shift with head pose, so they win cross-validation on
///   still-head calibration and then fail under head movement (13.6° at 20–30° of head turn,
///   against 5.0° for the raw network);
/// - head yaw/pitch learned from a head-sweep calibration stage: no measurable gain (check dots
///   2.28° vs 2.18°, head test 3.31° vs 3.37° without the sweep), for 20 s more per session.
const FEATURE_SETS: [FeatureSet; 1] = [FeatureSet::Net];
const LAMBDAS: [f64; 7] = [1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0];
/// A more complex feature set must beat the simplest adequate one by more than this factor.
const SIMPLICITY_MARGIN: f64 = 1.10;

impl FeatureSet {
    fn vector(self, o: &Obs) -> Vec<f64> {
        match self {
            FeatureSet::Net => vec![o.net[0], o.net[1]],
        }
    }
}

/// Ridge regression on standardized features with two outputs; the intercept is not penalized.
#[derive(Clone, Debug)]
struct Ridge {
    mean: Vec<f64>,
    std: Vec<f64>,
    y_mean: [f64; 2],
    weights: DMatrix<f64>,
}

impl Ridge {
    fn fit(rows: &[Vec<f64>], ys: &[[f64; 2]], lambda: f64) -> Ridge {
        let (n, p) = (rows.len(), rows[0].len());
        let nf = n as f64;
        let mean: Vec<f64> = (0..p)
            .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / nf)
            .collect();
        let std: Vec<f64> = (0..p)
            .map(|j| {
                (rows.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / nf)
                    .sqrt()
                    .max(1e-9)
            })
            .collect();
        let x = DMatrix::from_fn(n, p, |i, j| (rows[i][j] - mean[j]) / std[j]);
        let y_mean = [0, 1].map(|k| ys.iter().map(|y| y[k]).sum::<f64>() / nf);
        let y = DMatrix::from_fn(n, 2, |i, k| ys[i][k] - y_mean[k]);
        let a = x.transpose() * &x + DMatrix::identity(p, p) * (lambda * nf);
        let weights = a
            .cholesky()
            .expect("ridge system is positive definite")
            .solve(&(x.transpose() * y));
        Ridge {
            mean,
            std,
            y_mean,
            weights,
        }
    }

    fn predict(&self, v: &[f64]) -> [f64; 2] {
        let x = DVector::from_fn(v.len(), |j, _| (v[j] - self.mean[j]) / self.std[j]);
        let y = self.weights.transpose() * x;
        [self.y_mean[0] + y[0], self.y_mean[1] + y[1]]
    }
}

/// Far-off point used when a ray never reaches the screen, so it counts as a large error.
const MISS: [f64; 2] = [1e4, 1e4];

#[derive(Clone, Debug)]
pub struct GazeModel {
    pub set: FeatureSet,
    pub lambda: f64,
    screen: Screen,
    /// None: the raw network, uncorrected.
    correction: Option<Ridge>,
}

impl GazeModel {
    pub fn raw(screen: Screen) -> GazeModel {
        GazeModel {
            set: FeatureSet::Net,
            lambda: f64::INFINITY,
            screen,
            correction: None,
        }
    }

    pub fn fit(
        set: FeatureSet,
        lambda: f64,
        screen: Screen,
        data: &[(Obs, [f64; 2])],
    ) -> GazeModel {
        let rows: Vec<Vec<f64>> = data.iter().map(|(o, _)| set.vector(o)).collect();
        let ys: Vec<[f64; 2]> = data
            .iter()
            .map(|(o, t)| {
                let want = o.gaze().pitchyaw_towards(screen_to_camera(&screen, *t));
                [want[0] - o.net[0], want[1] - o.net[1]]
            })
            .collect();
        GazeModel {
            set,
            lambda,
            screen,
            correction: Some(Ridge::fit(&rows, &ys, lambda)),
        }
    }

    /// Corrected normalized pitch/yaw for one frame.
    pub fn angles(&self, o: &Obs) -> [f64; 2] {
        match &self.correction {
            None => o.net,
            Some(r) => {
                let d = r.predict(&self.set.vector(o));
                [o.net[0] + d[0], o.net[1] + d[1]]
            }
        }
    }

    /// Predicted gaze point on the screen, millimetres from the top-left corner.
    pub fn predict(&self, o: &Obs) -> [f64; 2] {
        let g = o.gaze();
        hit_screen(&self.screen, g.origin, g.direction(self.angles(o))).unwrap_or(MISS)
    }
}

/// The One Euro filter applied to screen points: works in degrees of visual angle at the
/// frame's viewing distance, so its settings hold at any distance.
#[derive(Clone, Copy, Debug, Default)]
pub struct Smoother {
    filter: OneEuro,
}

impl Smoother {
    pub fn apply(&mut self, t: f64, mm: [f64; 2], distance_mm: f64) -> [f64; 2] {
        let k = distance_mm / 1f64.to_degrees();
        let d = self.filter.filter(t, [mm[0] / k, mm[1] / k]);
        [d[0] * k, d[1] * k]
    }
    pub fn reset(&mut self) {
        self.filter.reset();
    }
}

/// Frames at the start of each target left out of the smoothed precision while the filter
/// settles (in real use it runs continuously).
const SMOOTH_SETTLE_S: f64 = 0.3;

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Calibration = 0,
    Validation = 1,
    HeadTest = 2,
    /// Calibration while moving the head: recorded by sessions of 2026-12-05, now ignored.
    HeadSweep = 3,
}

/// One recorded frame of a session.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub stage: Stage,
    pub target: usize,
    pub target_mm: [f64; 2],
    pub obs: Obs,
    /// Seconds since the session started.
    pub t: f64,
}

fn target_ids(samples: &[Sample]) -> Vec<usize> {
    samples
        .iter()
        .map(|s| s.target)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Within each calibration target, drop frames whose needed correction (wanted angles − network
/// angles) is far from the target's median: late saccades, glances away. The correction, not
/// the raw angles, because during the head sweep the angles legitimately move with the head.
/// Median absolute deviation, 3.5 robust sigmas.
fn reject_outliers(samples: &[Sample], screen: &Screen) -> Vec<Sample> {
    let residual = |s: &Sample| {
        let want = s
            .obs
            .gaze()
            .pitchyaw_towards(screen_to_camera(screen, s.target_mm));
        [want[0] - s.obs.net[0], want[1] - s.obs.net[1]]
    };
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut out = Vec::new();
    for t in target_ids(samples) {
        let group: Vec<&Sample> = samples.iter().filter(|s| s.target == t).collect();
        let stats: Vec<(f64, f64)> = (0..2)
            .map(|k| {
                let m = median(group.iter().map(|g| residual(g)[k]).collect());
                let mad = median(group.iter().map(|g| (residual(g)[k] - m).abs()).collect())
                    .max(1e-4)
                    * 1.4826;
                (m, mad)
            })
            .collect();
        out.extend(
            group
                .iter()
                .filter(|s| (0..2).all(|k| (residual(s)[k] - stats[k].0).abs() <= 3.5 * stats[k].1))
                .map(|s| **s),
        );
    }
    out
}

pub struct Selection {
    pub model: GazeModel,
    /// Leave-one-target-out error of the chosen model (mean per-frame degrees).
    pub cv_deg: f64,
    /// Leave-one-target-out error of the uncorrected network on the same frames.
    pub raw_deg: f64,
    /// Every candidate: set, λ, CV degrees.
    pub table: Vec<(FeatureSet, f64, f64)>,
}

/// Choose feature set and ridge strength by leave-one-target-out cross-validation.
pub fn select_model(calib: &[Sample], screen: Screen) -> Selection {
    let targets = target_ids(calib);
    let mut table = Vec::new();
    for set in FEATURE_SETS {
        for lambda in LAMBDAS {
            let mut err = 0.0;
            let mut count = 0;
            for &held in &targets {
                let train: Vec<(Obs, [f64; 2])> = calib
                    .iter()
                    .filter(|s| s.target != held)
                    .map(|s| (s.obs, s.target_mm))
                    .collect();
                let model = GazeModel::fit(set, lambda, screen, &train);
                for s in calib.iter().filter(|s| s.target == held) {
                    err += s.obs.deg(dist(model.predict(&s.obs), s.target_mm));
                    count += 1;
                }
            }
            table.push((set, lambda, err / count as f64));
        }
    }
    // Best λ per set, then the simplest set within the margin of the overall best.
    let best_of = |set: FeatureSet| {
        table
            .iter()
            .filter(|r| r.0 == set)
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .copied()
    };
    let overall = table.iter().map(|r| r.2).fold(f64::INFINITY, f64::min);
    let (set, lambda, cv_deg) = FEATURE_SETS
        .into_iter()
        .filter_map(best_of)
        .find(|r| r.2 <= overall * SIMPLICITY_MARGIN)
        .expect("at least one candidate");
    let all: Vec<(Obs, [f64; 2])> = calib.iter().map(|s| (s.obs, s.target_mm)).collect();
    let raw_deg = errors(&GazeModel::raw(screen), &calib.iter().collect::<Vec<_>>()).0;
    Selection {
        model: GazeModel::fit(set, lambda, screen, &all),
        cv_deg,
        raw_deg,
        table,
    }
}

// ---------------------------------------------------------------------------------------------
// Evaluation and report.

pub struct TargetResult {
    pub target_mm: [f64; 2],
    pub mean_pred: [f64; 2],
    pub preds: Vec<[f64; 2]>,
    /// Distance from the mean prediction to the target (accuracy).
    pub bias_deg: f64,
    /// RMS distance of predictions from their own mean (precision).
    pub precision_deg: f64,
    /// The same after the One Euro filter.
    pub smoothed_precision_deg: f64,
    /// Mean per-frame distance to the target.
    pub error_deg: f64,
}

fn target_result(model: &GazeModel, group: &[&Sample]) -> TargetResult {
    let preds: Vec<[f64; 2]> = group.iter().map(|s| model.predict(&s.obs)).collect();
    let n = preds.len() as f64;
    let mean_pred = [0, 1].map(|k| preds.iter().map(|p| p[k]).sum::<f64>() / n);
    let target_mm = group[0].target_mm;
    let deg = |mm: f64| group.iter().map(|s| s.obs.deg(mm)).sum::<f64>() / n;
    let error_deg = group
        .iter()
        .zip(&preds)
        .map(|(s, p)| s.obs.deg(dist(*p, target_mm)))
        .sum::<f64>()
        / n;
    let precision_mm = (preds
        .iter()
        .map(|p| dist(*p, mean_pred).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    // Smoothed: filter the frames in time order, skip the filter's settling time.
    let mut sm = Smoother::default();
    let t0 = group[0].t;
    let smoothed: Vec<[f64; 2]> = group
        .iter()
        .zip(&preds)
        .map(|(s, p)| (s.t, sm.apply(s.t, *p, s.obs.origin[2])))
        .filter(|(t, _)| t - t0 >= SMOOTH_SETTLE_S)
        .map(|(_, p)| p)
        .collect();
    let smoothed_mm = if smoothed.len() > 1 {
        let m = smoothed.len() as f64;
        let c = [0, 1].map(|k| smoothed.iter().map(|p| p[k]).sum::<f64>() / m);
        (smoothed.iter().map(|p| dist(*p, c).powi(2)).sum::<f64>() / m).sqrt()
    } else {
        f64::NAN
    };
    TargetResult {
        target_mm,
        mean_pred,
        bias_deg: deg(dist(mean_pred, target_mm)),
        precision_deg: deg(precision_mm),
        smoothed_precision_deg: deg(smoothed_mm),
        error_deg,
        preds,
    }
}

/// Mean per-frame error in degrees: overall, horizontal, vertical.
fn errors(model: &GazeModel, samples: &[&Sample]) -> (f64, f64, f64) {
    let n = samples.len().max(1) as f64;
    let mut e = (0.0, 0.0, 0.0);
    for s in samples {
        let p = model.predict(&s.obs);
        e.0 += s.obs.deg(dist(p, s.target_mm)) / n;
        e.1 += s.obs.deg((p[0] - s.target_mm[0]).abs()) / n;
        e.2 += s.obs.deg((p[1] - s.target_mm[1]).abs()) / n;
    }
    e
}

pub struct Report {
    pub targets: Vec<TargetResult>,
    pub head: Option<TargetResult>,
    pub error_deg: f64,
    pub median_error_deg: f64,
    pub bias_deg: f64,
    pub smoothed_precision_deg: f64,
    pub text: String,
}

pub fn evaluate(sel: &Selection, samples: &[Sample], screen: Screen) -> Report {
    let model = &sel.model;
    let raw = GazeModel::raw(screen);
    let valid: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.stage == Stage::Validation)
        .collect();
    let head: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.stage == Stage::HeadTest)
        .collect();

    let mut targets = Vec::new();
    let mut ids = Vec::new();
    for t in valid.iter().map(|s| s.target).collect::<BTreeSet<_>>() {
        let group: Vec<&Sample> = valid.iter().copied().filter(|s| s.target == t).collect();
        targets.push(target_result(model, &group));
        ids.push(t);
    }
    let mut errs: Vec<f64> = valid
        .iter()
        .map(|s| s.obs.deg(dist(model.predict(&s.obs), s.target_mm)))
        .collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let error_deg = mean(&errs);
    errs.sort_by(f64::total_cmp);
    let median_error_deg = errs.get(errs.len() / 2).copied().unwrap_or(f64::NAN);
    let bias_deg = mean(&targets.iter().map(|t| t.bias_deg).collect::<Vec<_>>());
    let precision_deg = mean(&targets.iter().map(|t| t.precision_deg).collect::<Vec<_>>());
    let smoothed_precision_deg = mean(
        &targets
            .iter()
            .map(|t| t.smoothed_precision_deg)
            .filter(|p| p.is_finite())
            .collect::<Vec<_>>(),
    );

    let mut s = String::new();
    let distance = mean(&valid.iter().map(|v| v.obs.origin[2]).collect::<Vec<_>>()) / 10.0;
    let _ = writeln!(
        s,
        "viewing distance ≈ {distance:.0} cm · screen {:.0}×{:.0} mm · 1° ≈ {:.1} mm",
        screen.w_mm,
        screen.h_mm,
        distance * 10.0 * 1f64.to_radians().tan()
    );
    let _ = writeln!(
        s,
        "\nmodel selection (leave-one-target-out over the calibration targets, incl. head sweep, mean error):"
    );
    let _ = writeln!(s, "  uncorrected network: {:.2}°", sel.raw_deg);
    for set in FEATURE_SETS {
        let row: Vec<String> = sel
            .table
            .iter()
            .filter(|r| r.0 == set)
            .map(|r| format!("{:.2}°", r.2))
            .collect();
        if row.is_empty() {
            let _ = writeln!(
                s,
                "  {:<9} not tried (session has no head sweep)",
                format!("{set:?}")
            );
            continue;
        }
        let _ = writeln!(
            s,
            "  {:<9} λ {:?}: {}",
            format!("{set:?}"),
            LAMBDAS,
            row.join(" ")
        );
    }
    let _ = writeln!(
        s,
        "chosen: {:?}, λ = {} (cross-validated {:.2}°)",
        model.set, model.lambda, sel.cv_deg
    );

    let _ = writeln!(s, "\nvalidation (8 targets never used for fitting):");
    let _ = writeln!(
        s,
        "  {:>16}{:>8}{:>12}{:>12}{:>10}",
        "target (mm)", "frames", "accuracy", "precision", "error"
    );
    for (t, id) in targets.iter().zip(&ids) {
        let _ = writeln!(
            s,
            "  {:>16}{:>8}{:>11.2}°{:>11.2}°{:>9.2}°",
            format!("#{id} {:.0},{:.0}", t.target_mm[0], t.target_mm[1]),
            t.preds.len(),
            t.bias_deg,
            t.precision_deg,
            t.error_deg
        );
    }
    let (_, vx, vy) = errors(model, &valid);
    let (r, rx, ry) = errors(&raw, &valid);
    let _ = writeln!(
        s,
        "  calibrated: horizontal {vx:.2}°, vertical {vy:.2}° · uncalibrated network: {r:.2}° (h {rx:.2}°, v {ry:.2}°)"
    );

    let head_result = (!head.is_empty()).then(|| target_result(model, &head));
    if let Some(h) = &head_result {
        let span = |f: fn(&Obs) -> f64| {
            let v: Vec<f64> = head.iter().map(|s| f(&s.obs)).collect();
            v.iter().cloned().fold(f64::MIN, f64::max) - v.iter().cloned().fold(f64::MAX, f64::min)
        };
        let (_, hx, hy) = errors(model, &head);
        let (hr, _, _) = errors(&raw, &head);
        let _ = writeln!(
            s,
            "\nhead test ({} frames, head turned over {:.0}° yaw, {:.0}° pitch): error {:.2}° (h {hx:.2}°, v {hy:.2}°) · uncalibrated {hr:.2}°",
            head.len(),
            span(|o| o.yaw),
            span(|o| o.pitch),
            h.error_deg
        );
        // Error against how far the head turned from its pose during calibration (degrees).
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let calib: Vec<&Sample> = samples
            .iter()
            .filter(|s| s.stage == Stage::Calibration)
            .collect();
        let (yaw0, pitch0) = (
            median(calib.iter().map(|s| s.obs.yaw).collect()),
            median(calib.iter().map(|s| s.obs.pitch).collect()),
        );
        let turn = |o: &Obs| (o.yaw - yaw0).hypot(o.pitch - pitch0);
        let _ = writeln!(s, "  by head turn from the calibration pose:");
        for (lo, hi) in [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 90.0)] {
            let group: Vec<&Sample> = head
                .iter()
                .copied()
                .filter(|h| (lo..hi).contains(&turn(&h.obs)))
                .collect();
            if !group.is_empty() {
                let (e, ex, ey) = errors(model, &group);
                let (r, _, _) = errors(&raw, &group);
                let _ = writeln!(
                    s,
                    "    {lo:>2.0}–{hi:<2.0}°: {:>4} frames, error {e:.2}° (h {ex:.2}°, v {ey:.2}°) · uncalibrated {r:.2}°",
                    group.len()
                );
            }
        }
    }
    let _ = writeln!(
        s,
        "\nRESULT: mean error {error_deg:.2}° (median {median_error_deg:.2}°) · accuracy {bias_deg:.2}° · precision {precision_deg:.2}° raw, {smoothed_precision_deg:.2}° smoothed"
    );
    Report {
        targets,
        head: head_result,
        error_deg,
        median_error_deg,
        bias_deg,
        smoothed_precision_deg,
        text: s,
    }
}

// ---------------------------------------------------------------------------------------------
// Session files.

const CSV_COLUMNS: &str = "stage,target,target_x_mm,target_y_mm,net_pitch,net_yaw,origin_x,origin_y,origin_z,\
r00,r01,r02,r10,r11,r12,r20,r21,r22,r_iris_x,r_iris_y,l_iris_x,l_iris_y,r_lid_up,r_lid_down,l_lid_up,l_lid_down,yaw,pitch,t";

fn write_samples(
    path: &Path,
    samples: &[Sample],
    screen: &Screen,
    fov_diag_deg: f64,
) -> Result<()> {
    let file =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = std::io::BufWriter::new(file);
    writeln!(
        w,
        "# gaze unigaze_b16 screen_mm {} {} screen_pt {} {} fov {}",
        screen.w_mm, screen.h_mm, screen.w_pt, screen.h_pt, fov_diag_deg
    )?;
    writeln!(w, "{CSV_COLUMNS}")?;
    for s in samples {
        let o = &s.obs;
        let mut v = vec![s.target_mm[0], s.target_mm[1], o.net[0], o.net[1]];
        v.extend(o.origin);
        v.extend(o.rotation);
        v.extend([
            o.iris[0][0],
            o.iris[0][1],
            o.iris[1][0],
            o.iris[1][1],
            o.lids[0][0],
            o.lids[0][1],
            o.lids[1][0],
            o.lids[1][1],
            o.yaw,
            o.pitch,
            s.t,
        ]);
        let v: Vec<String> = v.iter().map(|x| format!("{x:.7}")).collect();
        writeln!(w, "{},{},{}", s.stage as u8, s.target, v.join(","))?;
    }
    w.flush()?;
    Ok(())
}

fn read_samples(path: &Path) -> Result<(Vec<Sample>, Screen)> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .context("empty file")?
        .split_whitespace()
        .collect();
    if !header.contains(&"gaze") {
        bail!(
            "{} was recorded before the gaze network; iris-landmark sessions can no longer be evaluated",
            path.display()
        );
    }
    let field = |key: &str, k: usize| -> Result<f64> {
        let i = header
            .iter()
            .position(|t| *t == key)
            .with_context(|| format!("header: {key}"))?;
        Ok(header.get(i + 1 + k).context("header")?.parse()?)
    };
    let screen = Screen {
        w_mm: field("screen_mm", 0)?,
        h_mm: field("screen_mm", 1)?,
        w_pt: field("screen_pt", 0)?,
        h_pt: field("screen_pt", 1)?,
    };
    lines.next();
    let mut samples = Vec::new();
    for l in lines {
        let v: Vec<f64> = l.split(',').map(|t| t.parse()).collect::<Result<_, _>>()?;
        // 28 columns: sessions recorded before timestamps (assume ~20 fps).
        if v.len() != 28 && v.len() != 29 {
            bail!("expected 29 columns, got {}", v.len());
        }
        let t = v.get(28).copied().unwrap_or(samples.len() as f64 / 20.0);
        let mut rotation = [0.0; 9];
        rotation.copy_from_slice(&v[9..18]);
        samples.push(Sample {
            stage: match v[0] as u8 {
                0 => Stage::Calibration,
                1 => Stage::Validation,
                2 => Stage::HeadTest,
                _ => Stage::HeadSweep,
            },
            target: v[1] as usize,
            target_mm: [v[2], v[3]],
            obs: Obs {
                net: [v[4], v[5]],
                origin: [v[6], v[7], v[8]],
                rotation,
                iris: [[v[18], v[19]], [v[20], v[21]]],
                lids: [[v[22], v[23]], [v[24], v[25]]],
                yaw: v[26],
                pitch: v[27],
            },
            t,
        });
    }
    Ok((samples, screen))
}

fn analyse(samples: &[Sample], screen: Screen) -> Option<(Selection, Report)> {
    let calib: Vec<Sample> = samples
        .iter()
        .filter(|s| s.stage == Stage::Calibration)
        .copied()
        .collect();
    if target_ids(&calib).len() < 9 {
        return None;
    }
    let sel = select_model(&reject_outliers(&calib, &screen), screen);
    let rep = evaluate(&sel, samples, screen);
    Some((sel, rep))
}

/// File, in the runs directory, that held the live gaze's session before calibrations were kept
/// per screen.
pub const SAVED: &str = "calibration.csv";

fn same_screen(a: &Screen, b: &Screen) -> bool {
    (a.w_mm - b.w_mm).abs() <= 1.0 && (a.h_mm - b.h_mm).abs() <= 1.0
}

/// The saved calibration for a screen: each screen has its own, since the camera sits on it
/// (a laptop's own screen and camera, or an external screen with its webcam).
pub fn saved_path(runs: &Path, screen: &Screen) -> PathBuf {
    let path = runs.join(format!(
        "calibration-{:.0}x{:.0}mm.csv",
        screen.w_mm, screen.h_mm
    ));
    if !path.exists() {
        // Adopt the old single file if it was made on this screen.
        let legacy = runs.join(SAVED);
        if let Ok((_, s)) = read_samples(&legacy)
            && same_screen(&s, screen)
        {
            let _ = std::fs::copy(&legacy, &path);
        }
    }
    path
}

/// The camera field of view a saved session was recorded with (sessions before 2026-12-05 did
/// not store it: they used the default 90°).
pub fn session_fov(path: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(path).ok()?;
    let header: Vec<&str> = text.lines().next()?.split_whitespace().collect();
    let i = header.iter().position(|t| *t == "fov")?;
    header.get(i + 1)?.parse().ok()
}

/// Fit the gaze model from a saved session (the samples are the calibration: refitting takes
/// milliseconds and keeps the file format the only thing to version).
pub fn load(path: &Path) -> Result<Selection> {
    let (samples, screen) = read_samples(path)?;
    let now = Screen::main()?;
    if !same_screen(&now, &screen) {
        bail!(
            "{} was made on a different screen: run --calibrate again",
            path.display()
        );
    }
    let (sel, rep) =
        analyse(&samples, screen).context("saved session has fewer than 9 calibration targets")?;
    println!(
        "calibration from {}: validated error {:.2}°, precision {:.2}° smoothed",
        path.display(),
        rep.error_deg,
        rep.smoothed_precision_deg
    );
    Ok(sel)
}

/// `--evaluate FILE`: refit and report from a saved session.
pub fn evaluate_file(path: &Path) -> Result<()> {
    let (samples, screen) = read_samples(path)?;
    let (_, rep) =
        analyse(&samples, screen).context("session has fewer than 9 calibration targets")?;
    print!("{}", rep.text);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Interactive session.

pub struct Options {
    /// Camera's diagonal field of view in degrees (MX Brio: 65, 78 or 90 in Logi Options+).
    pub fov_diag_deg: f64,
    pub out_dir: PathBuf,
}

enum Phase {
    Ready,
    Target {
        stage: Stage,
        index: usize,
        started: Instant,
    },
    Results,
    Live,
}

struct Canvas {
    buf: Vec<u32>,
    w: usize,
    h: usize,
}

impl Canvas {
    fn clear(&mut self, c: u32) {
        self.buf.fill(c);
    }
    fn disc(&mut self, x: f64, y: f64, r: f64, c: u32) {
        let (x0, x1) = (
            (x - r).floor().max(0.0) as usize,
            ((x + r).ceil().max(0.0) as usize).min(self.w.saturating_sub(1)),
        );
        let (y0, y1) = (
            (y - r).floor().max(0.0) as usize,
            ((y + r).ceil().max(0.0) as usize).min(self.h.saturating_sub(1)),
        );
        for py in y0..=y1 {
            for px in x0..=x1 {
                if (px as f64 - x).powi(2) + (py as f64 - y).powi(2) <= r * r {
                    self.buf[py * self.w + px] = c;
                }
            }
        }
    }
    fn ring(&mut self, x: f64, y: f64, r: f64, c: u32) {
        self.arc(x, y, r, 1.0, c);
    }
    /// The first `fraction` of a circle, clockwise from 12 o'clock.
    fn arc(&mut self, x: f64, y: f64, r: f64, fraction: f64, c: u32) {
        let n = ((r * 8.0).max(16.0) * fraction) as usize;
        let full = (r * 8.0).max(16.0);
        for i in 0..n {
            let a = i as f64 / full * std::f64::consts::TAU - std::f64::consts::FRAC_PI_2;
            self.disc(x + r * a.cos(), y + r * a.sin(), 1.5, c);
        }
    }
    fn line(&mut self, a: (f64, f64), b: (f64, f64), c: u32) {
        let n = (b.0 - a.0)
            .abs()
            .max((b.1 - a.1).abs())
            .ceil()
            .clamp(1.0, 1e4) as usize;
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let (x, y) = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
            if x >= 0.0 && y >= 0.0 && (x as usize) < self.w && (y as usize) < self.h {
                self.buf[y as usize * self.w + x as usize] = c;
            }
        }
    }
}

const BG: u32 = 0x00_30_30_30;
const WHITE: u32 = 0x00_f0_f0_f0;
const DOT: u32 = 0x00_ff_50_40;
const HEAD_DOT: u32 = 0x00_40_e0_70;
const PRED: u32 = 0x00_50_c0_ff;
const PRED_MEAN: u32 = 0x00_ff_e0_40;
const DIM: u32 = 0x00_60_60_60;

impl Stage {
    fn targets(self) -> &'static [[f64; 2]] {
        match self {
            Stage::Calibration => &CALIB_TARGETS,
            Stage::Validation => &VALID_TARGETS,
            Stage::HeadTest => std::slice::from_ref(&HEAD_TARGET),
            Stage::HeadSweep => &[],
        }
    }
    /// Green dot: keep looking at it while moving the head.
    fn moving_head(self) -> bool {
        self == Stage::HeadTest
    }
    fn collect_s(self) -> f32 {
        if self == Stage::HeadTest {
            HEAD_TEST_S
        } else {
            COLLECT_S
        }
    }
}

/// Save a session's samples and analyse them. Only a complete session becomes the saved
/// calibration for `--live`.
fn finish(
    samples: &[Sample],
    screen: &Screen,
    opts: &Options,
    complete: bool,
) -> Result<Option<(Selection, Report)>> {
    std::fs::create_dir_all(&opts.out_dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let path = opts.out_dir.join(format!("calib-{stamp}.csv"));
    write_samples(&path, samples, screen, opts.fov_diag_deg)?;
    println!(
        "samples saved to {} (re-analyse with --evaluate)",
        path.display()
    );
    let result = analyse(samples, *screen);
    if let Some((_, rep)) = &result {
        println!("\n{}", rep.text);
        if complete {
            let saved = saved_path(&opts.out_dir, screen);
            std::fs::copy(&path, &saved)?;
            println!("saved as this screen's calibration: {}", saved.display());
        }
    }
    Ok(result)
}

pub fn run(
    cam: &mut Camera,
    tracker: &mut FaceTracker,
    extractor: &mut FeatureExtractor,
    net: &mut GazeNet,
    opts: &Options,
    saved: Option<Selection>,
) -> Result<()> {
    let screen = Screen::main()?;
    // Draw at half the screen's point size; minifb stretches it to the full window.
    let (cw, ch) = ((screen.w_pt / 2.0) as usize, (screen.h_pt / 2.0) as usize);
    let mut cv = Canvas {
        buf: vec![BG; cw * ch],
        w: cw,
        h: ch,
    };
    // A normal titled window: borderless macOS windows never get keyboard focus.
    let mut window = Window::new(
        "eyetrack calibration",
        screen.w_pt as usize,
        screen.h_pt as usize,
        WindowOptions {
            topmost: true,
            scale_mode: ScaleMode::Stretch,
            ..WindowOptions::default()
        },
    )?;
    window.set_position(0, 0);
    window.set_target_fps(0);
    let to_px = |n: [f64; 2]| (n[0] * cw as f64, n[1] * ch as f64);
    let mm_to_px = |mm: [f64; 2]| {
        (
            mm[0] / screen.w_mm * cw as f64,
            mm[1] / screen.h_mm * ch as f64,
        )
    };

    println!(
        "\ncalibration on a {:.0}×{:.0} mm screen",
        screen.w_mm, screen.h_mm
    );
    println!("about 50 s in total:");
    println!("  red dot: look at it until it moves on; keep your head still");
    println!(
        "  green dot: keep looking at it while you slowly move your head around (turn, nod, tilt a little)"
    );
    println!("starts by itself once your face is seen for 2 s (or SPACE) · ESC or Ctrl-C quits");

    let live = saved.is_some();
    let mut phase = if live { Phase::Live } else { Phase::Ready };
    if live {
        window.set_title("eyetrack · live gaze (circle = 1°) · R recalibrate · ESC quit");
    }
    let mut face_since: Option<Instant> = None;
    let mut samples: Vec<Sample> = Vec::new();
    let mut selection: Option<Selection> = saved;
    let mut report: Option<Report> = None;
    let mut smoother = Smoother::default();
    let mut smooth: Option<[f64; 2]> = None;
    let session = Instant::now();
    let mut distance_mm = 600.0;

    loop {
        // One camera frame per iteration (drives the animation too).
        let mut obs: Option<(Obs, bool)> = None;
        if let Some((frame, _)) = cam.next(Duration::from_millis(200)) {
            let img = Bgra {
                width: frame.width,
                height: frame.height,
                data: &frame.data,
            };
            if let Some(face) = tracker.process(img)? {
                let f = extractor.extract(&face);
                let intrinsics = Intrinsics::from_fov(frame.width, frame.height, opts.fov_diag_deg);
                let g = net.estimate(img, &face, &f.pose, &intrinsics)?;
                let o = Obs::new(&f, &g);
                distance_mm = o.origin[2];
                obs = Some((o, f.blink));
            }
            cam.recycle(frame);
        }
        let face_visible = obs.is_some();

        if !window.is_open() || window.is_key_down(Key::Escape) {
            // Quitting mid-session: keep what was recorded.
            if matches!(phase, Phase::Target { .. }) && !samples.is_empty() {
                println!("session stopped early");
                finish(&samples, &screen, opts, false)?;
            }
            break;
        }

        cv.clear(BG);
        match &mut phase {
            Phase::Ready => {
                // Starts once the face has been tracked for AUTO_START_S; the dot fills in as a
                // countdown. Grey means no face.
                let seen = match (face_visible, face_since) {
                    (true, Some(t)) => t.elapsed().as_secs_f32(),
                    (true, None) => {
                        face_since = Some(Instant::now());
                        0.0
                    }
                    (false, _) => {
                        face_since = None;
                        0.0
                    }
                };
                let (x, y) = to_px([0.5, 0.5]);
                let progress = (seen / AUTO_START_S).min(1.0) as f64;
                cv.ring(x, y, 16.0, if face_visible { WHITE } else { DIM });
                cv.disc(
                    x,
                    y,
                    3.0 + 13.0 * progress,
                    if face_visible { DOT } else { DIM },
                );
                if seen >= AUTO_START_S || window.is_key_pressed(Key::Space, KeyRepeat::No) {
                    face_since = None;
                    samples.clear();
                    window.set_title("eyetrack calibration · look at each red dot");
                    phase = Phase::Target {
                        stage: Stage::Calibration,
                        index: 0,
                        started: Instant::now(),
                    };
                }
            }
            Phase::Target {
                stage,
                index,
                started,
            } => {
                let list = stage.targets();
                let target = list[*index];
                let prev = match (*index, *stage) {
                    (0, Stage::Calibration) => [0.5, 0.5],
                    (0, Stage::Validation) => CALIB_TARGETS[8],
                    (0, Stage::HeadTest) => VALID_TARGETS[7],
                    (i, _) => list[i - 1],
                };
                let t = started.elapsed().as_secs_f32();
                // Glide (eased), then shrink, then collect.
                let a = (t / MOVE_S).min(1.0) as f64;
                let a = a * a * (3.0 - 2.0 * a);
                let pos = [
                    prev[0] + (target[0] - prev[0]) * a,
                    prev[1] + (target[1] - prev[1]) * a,
                ];
                let (x, y) = to_px(pos);
                let shrink = ((t - MOVE_S) / SETTLE_S).clamp(0.0, 1.0) as f64;
                let collecting = t >= MOVE_S + SETTLE_S;
                cv.disc(
                    x,
                    y,
                    18.0 - 10.0 * shrink,
                    if stage.moving_head() { HEAD_DOT } else { DOT },
                );
                cv.disc(x, y, 2.0, if collecting { WHITE } else { 0 });
                if collecting && stage.moving_head() {
                    // Countdown: the ring empties as the head test runs; the session ends when it
                    // is gone.
                    let left =
                        1.0 - ((t - MOVE_S - SETTLE_S) / stage.collect_s()).clamp(0.0, 1.0) as f64;
                    cv.arc(x, y, 24.0, left, WHITE);
                }
                if collecting && let Some((o, false)) = obs {
                    samples.push(Sample {
                        stage: *stage,
                        target: *index,
                        target_mm: screen.to_mm(target),
                        obs: o,
                        t: session.elapsed().as_secs_f64(),
                    });
                }
                if t >= MOVE_S + SETTLE_S + stage.collect_s() {
                    if *index + 1 < list.len() {
                        *index += 1;
                        *started = Instant::now();
                    } else if *stage == Stage::Calibration {
                        window.set_title("eyetrack calibration · checking: look at each red dot");
                        phase = Phase::Target {
                            stage: Stage::Validation,
                            index: 0,
                            started: Instant::now(),
                        };
                    } else if *stage == Stage::Validation {
                        window.set_title(
                            "eyetrack calibration · keep looking at the green dot and slowly move your head around until its ring is gone",
                        );
                        println!(
                            "now: keep looking at the green dot and slowly move your head around"
                        );
                        phase = Phase::Target {
                            stage: Stage::HeadTest,
                            index: 0,
                            started: Instant::now(),
                        };
                    } else {
                        match finish(&samples, &screen, opts, true)? {
                            Some((sel, rep)) => {
                                window.set_title(&format!(
                                    "eyetrack · error {:.2}° (median {:.2}°) · accuracy {:.2}° · precision {:.2}° smoothed · G live gaze · R redo",
                                    rep.error_deg, rep.median_error_deg, rep.bias_deg, rep.smoothed_precision_deg
                                ));
                                selection = Some(sel);
                                report = Some(rep);
                                phase = Phase::Results;
                            }
                            None => {
                                println!("lost the face on some calibration dots: starting again");
                                phase = Phase::Ready;
                            }
                        }
                        println!("G live gaze · R redo · ESC quit");
                    }
                }
            }
            Phase::Results => {
                if let Some(rep) = &report {
                    let mut draw = |t: &TargetResult, dots: u32| {
                        let tp = mm_to_px(t.target_mm);
                        for p in &t.preds {
                            let q = mm_to_px(*p);
                            cv.disc(q.0, q.1, 1.5, dots);
                        }
                        let m = mm_to_px(t.mean_pred);
                        cv.line(tp, m, PRED_MEAN);
                        cv.disc(m.0, m.1, 4.0, PRED_MEAN);
                        cv.ring(tp.0, tp.1, 10.0, WHITE);
                    };
                    for t in &rep.targets {
                        draw(t, PRED);
                    }
                    if let Some(h) = &rep.head {
                        draw(h, HEAD_DOT);
                    }
                }
                if window.is_key_pressed(Key::G, KeyRepeat::No) {
                    smoother.reset();
                    smooth = None;
                    window.set_title("eyetrack · live gaze (circle = 1°) · R redo · ESC quit");
                    phase = Phase::Live;
                }
                if window.is_key_pressed(Key::R, KeyRepeat::No) {
                    phase = Phase::Ready;
                }
            }
            Phase::Live => {
                for t in CALIB_TARGETS.iter().chain(&VALID_TARGETS) {
                    let (x, y) = to_px(*t);
                    cv.ring(x, y, 6.0, DIM);
                }
                if let (Some(sel), Some((o, false))) = (&selection, obs) {
                    let p = sel.model.predict(&o);
                    smooth = Some(smoother.apply(session.elapsed().as_secs_f64(), p, o.origin[2]));
                }
                if let Some(s) = smooth {
                    let (x, y) = mm_to_px(s);
                    // Radius: 1° at the current viewing distance.
                    let r = distance_mm * 1f64.to_radians().tan() / screen.w_mm * cw as f64;
                    cv.ring(x, y, r, PRED_MEAN);
                    cv.disc(x, y, 2.0, PRED_MEAN);
                }
                if window.is_key_pressed(Key::R, KeyRepeat::No) {
                    phase = Phase::Ready;
                }
            }
        }
        window.update_with_buffer(&cv.buf, cw, ch)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_screen() -> Screen {
        Screen {
            w_pt: 3008.0,
            h_pt: 1692.0,
            w_mm: 700.0,
            h_mm: 390.0,
        }
    }

    /// Synthetic session: the network's angles are the true normalized angles with a per-person
    /// offset and gain error, plus noise; the head moves during the head test.
    fn synthetic(
        screen: &Screen,
        stage: Stage,
        targets: &[[f64; 2]],
        seed: &mut u64,
    ) -> Vec<Sample> {
        let mut noise = || {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.004
        };
        let mut out = Vec::new();
        for (i, t) in targets.iter().enumerate() {
            let target_mm = screen.to_mm(*t);
            for k in 0..30 {
                // Head yaw/pitch (radians here) moving during the head stages.
                let phase = k as f64 / 30.0 * std::f64::consts::TAU + i as f64;
                let (swing, nod) = if stage.moving_head() {
                    (phase.sin() * 0.3, (1.7 * phase).cos() * 0.15)
                } else {
                    (0.0, 0.0)
                };
                let origin = Vector3::new(20.0 + 80.0 * swing, 150.0, 620.0);
                let rot =
                    nalgebra::Rotation3::from_euler_angles(0.05 + nod, swing, 0.02).into_inner();
                let g = Gaze {
                    pitchyaw: [0.0, 0.0],
                    origin,
                    norm_rotation: rot,
                };
                let truth = g.pitchyaw_towards(screen_to_camera(screen, target_mm));
                // Per-person gain and offset, plus an error that grows with head turn.
                let net = [
                    truth[0] * 0.8 + 0.06 + 0.15 * nod + noise(),
                    truth[1] * 1.15 - 0.04 + 0.17 * swing + noise(),
                ];
                let obs = Obs {
                    net,
                    origin: [origin.x, origin.y, origin.z],
                    rotation: row_major(&rot),
                    yaw: swing,
                    pitch: nod,
                    ..Obs::default()
                };
                out.push(Sample {
                    stage,
                    target: i,
                    target_mm,
                    obs,
                    t: i as f64 * 2.0 + k as f64 / 30.0,
                });
            }
        }
        out
    }

    fn session(screen: &Screen) -> Vec<Sample> {
        let mut seed = 7;
        let mut samples = synthetic(screen, Stage::Calibration, &CALIB_TARGETS, &mut seed);
        samples.extend(synthetic(
            screen,
            Stage::Validation,
            &VALID_TARGETS,
            &mut seed,
        ));
        samples.extend(synthetic(
            screen,
            Stage::HeadTest,
            &[HEAD_TARGET],
            &mut seed,
        ));
        samples
    }

    #[test]
    fn still_calibration_fixes_offset_and_gain_only() {
        let screen = test_screen();
        let samples = session(&screen);
        let (_, rep) = analyse(&samples, screen).unwrap();
        let valid: Vec<&Sample> = samples
            .iter()
            .filter(|s| s.stage == Stage::Validation)
            .collect();
        let raw = errors(&GazeModel::raw(screen), &valid).0;
        assert!(
            raw > 3.0,
            "synthetic network error should be large, got {raw:.2}°"
        );
        assert!(
            rep.error_deg < 0.5,
            "calibrated {:.2}°\n{}",
            rep.error_deg,
            rep.text
        );
        // The head-dependent error remains: still-head calibration cannot learn it.
        assert!(
            rep.head.as_ref().unwrap().error_deg > 1.0,
            "head test\n{}",
            rep.text
        );

        // A saved session reads back to the same result.
        let path = std::env::temp_dir().join(format!("eyetrack-test-{}.csv", std::process::id()));
        write_samples(&path, &samples, &screen, 90.0).unwrap();
        let (back, screen2) = read_samples(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let (_, rep2) = analyse(&back, screen2).unwrap();
        assert!((rep2.error_deg - rep.error_deg).abs() < 0.01);
    }

    #[test]
    fn screen_round_trip() {
        let screen = test_screen();
        let origin = Vector3::new(30.0, 140.0, 600.0);
        let target = [123.0, 321.0];
        let dir = (screen_to_camera(&screen, target) - origin).normalize();
        let hit = hit_screen(&screen, origin, dir).unwrap();
        assert!(dist(hit, target) < 1e-9);
    }

    #[test]
    #[ignore = "needs a display"]
    fn main_screen_size() {
        let s = Screen::main().unwrap();
        println!("{s:?}");
        assert!(s.w_mm > 100.0 && s.w_pt > 100.0);
    }
}
