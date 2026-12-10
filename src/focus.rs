//! Gaze-driven Rex control (`--rex`). Step 1: a frame follows the Rex pane you look at.
//!
//! Parts, joined only by timestamped data so each can be tested and replaced on its own:
//! - gaze thread: camera → calibrated, smoothed gaze point on the screen (points);
//! - layout thread: Rex's pane layout, polled;
//! - main thread: window-server lookups (which app is under the gaze), the pane selector (the
//!   policy), and the overlay.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use objc2::MainThreadMarker;

use crate::calib::{self, Obs, Screen, Smoother};
use crate::camera::Camera;
use crate::dictate;
use crate::face::FaceTracker;
use crate::features::FeatureExtractor;
use crate::gaze::{GazeNet, Intrinsics};
use crate::imgops::Bgra;
use crate::overlay::Overlay;
use crate::rex::{self, Layout};
use crate::teaser;
use crate::voice::{self, VoiceEvent};
use crate::windows;

pub struct Options {
    /// Where the calibration and the voice print live.
    pub runs: PathBuf,
    pub camera: String,
    pub width: i32,
    pub height: i32,
    pub fps: f64,
    pub models: PathBuf,
    pub fov_diag_deg: f64,
    pub calibration: PathBuf,
}

/// One calibrated, smoothed gaze sample.
#[derive(Clone, Copy, Debug)]
pub struct GazePoint {
    pub t: Instant,
    /// Smoothed position, global screen points, top-left origin.
    pub pt: [f64; 2],
    /// The same before smoothing.
    pub raw: [f64; 2],
    /// Points per degree of visual angle at the current viewing distance.
    pub pt_per_deg: f64,
}

/// What the camera thread reports.
#[derive(Clone, Copy, Debug)]
pub enum FaceMsg {
    Gaze(GazePoint),
    /// Mouth distances (`MOUTH_PAIRS`) relative to the eye-corner distance, every frame with a
    /// face (blinks too); the first is the inner-lip gap.
    Mouth {
        t: Instant,
        shape: [f64; MOUTH_PAIRS.len()],
    },
}

/// Outer eye corners in the 478-point face mesh: the face's scale.
const EYE_CORNERS: (usize, usize) = (33, 263);
/// Mouth distances measured every frame (face-mesh point pairs), each divided by the
/// eye-corner distance: inner lip gap at the centre, left and right of it (twice), outer lip
/// gap, mouth width (outer, inner corners) and nose tip to chin (jaw opening).
pub const MOUTH_PAIRS: [(usize, usize); 9] = [
    (13, 14),
    (82, 87),
    (312, 317),
    (81, 178),
    (311, 402),
    (0, 17),
    (61, 291),
    (78, 308),
    (1, 152),
];

/// Lip movement, to tell your own speech from other voices: speaking makes the lip gap
/// oscillate (3–8 syllables a second); someone else talking leaves it still.
#[derive(Default)]
pub struct MouthActivity {
    samples: VecDeque<(Instant, f64)>,
    /// Activity in recent quiet moments (no speech), for a personal baseline.
    quiet: VecDeque<f64>,
    quiet_at: Option<Instant>,
}

/// Window over which lip activity is measured.
const MOUTH_WINDOW: Duration = Duration::from_millis(600);

impl MouthActivity {
    pub fn push(&mut self, t: Instant, open: f64) {
        self.samples.push_back((t, open));
        while self
            .samples
            .front()
            .is_some_and(|s| t - s.0 > Duration::from_secs(15))
        {
            self.samples.pop_front();
        }
    }

    /// Standard deviation of the lip gap in [from, to]; None with too few frames.
    pub fn activity(&self, from: Instant, to: Instant) -> Option<f64> {
        let v: Vec<f64> = self
            .samples
            .iter()
            .filter(|s| s.0 >= from && s.0 <= to)
            .map(|s| s.1)
            .collect();
        if v.len() < 4 {
            return None;
        }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        Some((v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt())
    }

    /// Call regularly while nobody is speaking: samples the quiet baseline twice a second.
    pub fn sample_quiet(&mut self, now: Instant) {
        if self
            .quiet_at
            .is_some_and(|t| now - t < Duration::from_millis(500))
        {
            return;
        }
        self.quiet_at = Some(now);
        if let Some(a) = self.activity(now - MOUTH_WINDOW, now) {
            self.quiet.push_back(a);
            if self.quiet.len() > 120 {
                self.quiet.pop_front();
            }
        }
    }

    /// Median quiet activity (needs a few seconds of data).
    pub fn baseline(&self) -> Option<f64> {
        if self.quiet.len() < 6 {
            return None;
        }
        let mut v: Vec<f64> = self.quiet.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 2].max(1e-4))
    }
}

/// Gaze older than this counts as none (face lost, eyes closed).
const STALE: Duration = Duration::from_millis(300);

#[derive(Clone, Copy, Debug)]
pub struct SelectorParams {
    /// Slow path: how long the smoothed gaze must rest on another pane before switching.
    pub dwell: Duration,
    /// Slow path: smoothed gaze closer than this to a shared pane edge does not switch.
    pub edge_margin_deg: f64,
    /// Vertical gaze error is larger: vertical distances count this much less.
    pub vertical_factor: f64,
    /// Fast path: this many consecutive raw (unsmoothed) samples this deep inside another pane
    /// switch at once. 0 disables it.
    pub fast_frames: u32,
    pub fast_margin_deg: f64,
    /// How long the gaze may leave Rex before the selection is dropped.
    pub off_grace: Duration,
}

impl Default for SelectorParams {
    /// Chosen with `selector_simulation` (see the tests).
    fn default() -> SelectorParams {
        SelectorParams {
            dwell: Duration::from_millis(150),
            edge_margin_deg: 1.0,
            vertical_factor: 1.5,
            fast_frames: 2,
            fast_margin_deg: 3.0,
            off_grace: Duration::from_millis(400),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub block_id: String,
    pub label: String,
    /// Pane rectangle, global points.
    pub rect: [f64; 4],
    /// Distance to the pane's nearest shared edge, horizontally and vertically (degrees).
    pub margin_deg: [f64; 2],
}

impl Hit {
    /// Margin in horizontal-equivalent degrees: vertical distances are discounted because
    /// vertical gaze error is larger.
    fn margin(&self, p: &SelectorParams) -> f64 {
        self.margin_deg[0].min(self.margin_deg[1] / p.vertical_factor)
    }
}

/// Turns per-sample pane hits into a stable selection. Two paths:
/// - fast: a few consecutive raw samples deep inside another pane (a clear jump) switch at
///   once, without waiting for the smoothing filter or a dwell;
/// - slow: the smoothed gaze must rest on another pane, away from shared edges, for a dwell.
///
/// The gaze may leave Rex briefly without losing the selection.
#[derive(Default)]
pub struct Selector {
    pub params: SelectorParams,
    pub current: Option<Hit>,
    candidate: Option<(String, Instant)>,
    fast: Option<(String, u32)>,
    last_sample: Option<Instant>,
    off_since: Option<Instant>,
}

impl Selector {
    pub fn new(params: SelectorParams) -> Selector {
        Selector {
            params,
            ..Selector::default()
        }
    }

    /// `sample`: time of the gaze sample behind the hits (raw hits are counted once per sample).
    pub fn update(
        &mut self,
        now: Instant,
        sample: Option<Instant>,
        smooth: Option<Hit>,
        raw: Option<Hit>,
    ) {
        let p = self.params;
        let new_sample = sample.is_some() && sample != self.last_sample;
        self.last_sample = sample;
        let Some(h) = smooth else {
            self.candidate = None;
            self.fast = None;
            let since = *self.off_since.get_or_insert(now);
            if now - since >= p.off_grace {
                self.current = None;
            }
            return;
        };
        self.off_since = None;
        let current_id = self.current.as_ref().map(|c| c.block_id.clone());

        // Fast path.
        if new_sample && p.fast_frames > 0 {
            match raw {
                Some(r)
                    if Some(&r.block_id) != current_id.as_ref()
                        && r.margin(&p) >= p.fast_margin_deg =>
                {
                    let n = match &self.fast {
                        Some((b, n)) if *b == r.block_id => n + 1,
                        _ => 1,
                    };
                    if n >= p.fast_frames {
                        self.current = Some(r);
                        self.fast = None;
                        self.candidate = None;
                        return;
                    }
                    self.fast = Some((r.block_id, n));
                }
                _ => self.fast = None,
            }
        }

        // Slow path.
        if let Some(c) = &mut self.current
            && c.block_id == h.block_id
        {
            *c = h; // the layout may have moved
            self.candidate = None;
            return;
        }
        if h.margin(&p) < p.edge_margin_deg {
            return; // ambiguous: keep what we have
        }
        match &self.candidate {
            Some((b, since)) if *b == h.block_id => {
                if now - *since >= p.dwell {
                    self.current = Some(h);
                    self.candidate = None;
                }
            }
            _ => self.candidate = Some((h.block_id, now)),
        }
    }
}

/// Which pane the selector chose over time, to answer "where was I looking when I started to
/// speak?" after the fact (speech is confirmed a few hundred ms after it starts).
#[derive(Default)]
pub struct GazeHistory {
    /// Selection changes: from this time on, this pane (None: not on Rex).
    changes: VecDeque<(Instant, Option<(String, String)>)>,
}

/// The window before a speech onset in which the gaze picks the target pane: people look first
/// and start speaking about half a second to a second later.
const LOOK_BEFORE: Duration = Duration::from_millis(1000);
const LOOK_AFTER: Duration = Duration::from_millis(200);

impl GazeHistory {
    pub fn record(&mut self, t: Instant, pane: Option<(String, String)>) {
        if self.changes.back().map(|c| &c.1) != Some(&pane) {
            self.changes.push_back((t, pane));
        }
        // Keep 10 s, plus the change in force at the start of it.
        while self.changes.len() > 1 && t - self.changes[1].0 > Duration::from_secs(10) {
            self.changes.pop_front();
        }
    }

    /// The pane that held the selection longest in [from, to], with its share of that time.
    pub fn dominant(&self, from: Instant, to: Instant) -> Option<((String, String), f64)> {
        let mut time: Vec<((String, String), Duration)> = Vec::new();
        for (i, (t, pane)) in self.changes.iter().enumerate() {
            let next = self.changes.get(i + 1).map_or(to, |c| c.0);
            let (a, b) = ((*t).max(from), next.min(to));
            if b <= a {
                continue;
            }
            if let Some(p) = pane {
                match time.iter_mut().find(|(q, _)| q == p) {
                    Some((_, d)) => *d += b - a,
                    None => time.push((p.clone(), b - a)),
                }
            }
        }
        let total = (to - from).as_secs_f64();
        time.into_iter()
            .max_by_key(|(_, d)| *d)
            .map(|(p, d)| (p, d.as_secs_f64() / total))
    }
}

pub(crate) fn gaze_thread(
    opts: &Options,
    env: &ort::environment::Environment,
    tx: mpsc::Sender<FaceMsg>,
) -> Result<()> {
    let selection = calib::load(&opts.calibration)?;
    let screen = Screen::main()?;
    let mut tracker = FaceTracker::new(env, &opts.models)?;
    let mut extractor = FeatureExtractor::default();
    let mut net = GazeNet::new(&opts.models)?;
    let mut cam = Camera::open(&opts.camera, opts.width, opts.height, opts.fps)?;
    let mut smoother = Smoother::default();
    let start = Instant::now();
    let pt_per_mm = screen.w_pt / screen.w_mm;
    loop {
        let Some((frame, _)) = cam.next(Duration::from_millis(500)) else {
            continue;
        };
        let img = Bgra {
            width: frame.width,
            height: frame.height,
            data: &frame.data,
        };
        let captured = frame.captured;
        let face = tracker.process(img)?;
        let mut point = None;
        let mut mouth = None;
        let mut info = serde_json::json!({"face": null});
        if let Some(face) = face {
            let d = |a: usize, b: usize| {
                let (p, q) = (face.xy(a), face.xy(b));
                ((p.0 - q.0) as f64).hypot((p.1 - q.1) as f64)
            };
            let scale = d(EYE_CORNERS.0, EYE_CORNERS.1);
            mouth = Some(FaceMsg::Mouth {
                t: captured,
                shape: MOUTH_PAIRS.map(|(a, b)| d(a, b) / scale),
            });
            let f = extractor.extract(&face);
            if teaser::active() {
                let r1 = |x: f32| (x * 10.0).round() / 10.0;
                info = serde_json::json!({
                    "face": face.points.iter().map(|p| [r1(p[0]), r1(p[1])]).collect::<Vec<_>>(),
                    "blink": f.blink,
                    "lip": (d(13, 14) / scale * 1000.0).round() / 1000.0,
                });
            }
            if !f.blink {
                let intrinsics = Intrinsics::from_fov(frame.width, frame.height, opts.fov_diag_deg);
                let g = net.estimate(img, &face, &f.pose, &intrinsics)?;
                if teaser::active() {
                    let project = |p: nalgebra::Vector3<f64>| {
                        let r = |x: f64| (x * 10.0).round() / 10.0;
                        [r((p.x / p.z) * intrinsics.f + intrinsics.cx), r((p.y / p.z) * intrinsics.f + intrinsics.cy)]
                    };
                    let end = g.origin + g.direction(g.pitchyaw) * 250.0;
                    if let Some(o) = info.as_object_mut() {
                        o.insert("gaze".into(), serde_json::json!({
                            "pitch": g.pitchyaw[0].to_degrees(),
                            "yaw": g.pitchyaw[1].to_degrees(),
                            "origin": project(g.origin),
                            "end": if end.z > 50.0 { serde_json::json!(project(end)) } else { serde_json::Value::Null },
                        }));
                    }
                }
                let o = Obs::new(&f, &g);
                let mm = selection.model.predict(&o);
                let t = captured.duration_since(start).as_secs_f64();
                let s = smoother.apply(t, mm, o.origin[2]);
                let to_pt = |m: [f64; 2]| [m[0] * pt_per_mm, m[1] * screen.h_pt / screen.h_mm];
                point = Some(GazePoint {
                    t: captured,
                    pt: to_pt(s),
                    raw: to_pt(mm),
                    pt_per_deg: o.origin[2] * 1f64.to_radians().tan() * pt_per_mm,
                });
                if let (Some(o), Some(p)) = (info.as_object_mut(), &point) {
                    let r = |x: f64| x.round();
                    o.insert("screen".into(), serde_json::json!([r(p.pt[0]), r(p.pt[1])]));
                    o.insert("screen_raw".into(), serde_json::json!([r(p.raw[0]), r(p.raw[1])]));
                }
            }
        }
        if teaser::active() {
            teaser::frame(captured, frame.seq, frame.width, frame.height, &frame.data, info);
        }
        cam.recycle(frame);
        for msg in [mouth, point.map(FaceMsg::Gaze)].into_iter().flatten() {
            if tx.send(msg).is_err() {
                return Ok(());
            }
        }
    }
}

fn layout_thread(shared: Arc<Mutex<Option<Layout>>>) {
    let mut reported = false;
    loop {
        match rex::layout() {
            Ok(l) => {
                let mut s = shared.lock().unwrap();
                if s.as_ref() != Some(&l) {
                    *s = Some(l);
                }
                reported = false;
            }
            Err(e) => {
                if !reported {
                    eprintln!("rex layout: {e:#}");
                    reported = true;
                }
                *shared.lock().unwrap() = None;
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Which pane is under a point, if the front-most window there is Rex's.
fn hit_test(
    p: [f64; 2],
    pt_per_deg: f64,
    layout: &Layout,
    wins: &[windows::WindowInfo],
) -> Option<Hit> {
    let w = windows::front_at(wins, p)?;
    if w.pid != layout.app_pid {
        return None;
    }
    pane_hit(layout, w.bounds, p, pt_per_deg)
}

/// Which pane of a Rex window (bounds in global points) is under a point.
fn pane_hit(layout: &Layout, window: [f64; 4], p: [f64; 2], pt_per_deg: f64) -> Option<Hit> {
    let (pane, m) = layout.pane_at(window, p)?;
    Some(Hit {
        block_id: pane.block_id.clone(),
        label: pane.label.clone(),
        rect: layout.screen_rect(pane, window),
        margin_deg: [m[0] / pt_per_deg, m[1] / pt_per_deg],
    })
}

/// Lip activity: spread (standard deviation) of the inner-lip gap / eye-corner distance from
/// just before the speech onset. From a labelled recording (`--lips-test`, 0.5 s after onset):
/// still face while another voice plays 0.0008–0.0013; own speech 0.0089–0.037 facing the
/// screen, 0.0022 while looking at its edge. Smiling or chewing during another voice reaches
/// 0.004–0.028: lips cannot rule that out (speaker verification will).
///
/// At or above this, the voice is yours as soon as speech is confirmed (about 0.3 s).
const LIPS_SURE: f64 = 0.004;
/// Otherwise, at `DECIDE_AFTER`, at or above this.
const LIPS_SPEAKING: f64 = 0.0018;
/// Lips are measured from this long before the speech onset.
const LIPS_BEFORE: Duration = Duration::from_millis(200);
/// The latest the focus decision waits after the onset, for more lip movement to judge.
const DECIDE_AFTER: Duration = Duration::from_millis(500);
/// Speech that starts within this long after the end of speech typed into a pane goes to that
/// pane too, wherever you look: a pause to think doesn't move the rest of the sentence.
const CONTINUE_GAP: Duration = Duration::from_millis(1500);
/// A short utterance (under `SEND_ONLY_SPEECH`) while looking at no pane, this soon after typing,
/// goes to dictation as a possible "send".
const SEND_ONLY_WITHIN: Duration = Duration::from_secs(15);
const SEND_ONLY_SPEECH: Duration = Duration::from_millis(1500);
/// Share of the look-back window the gaze must have spent on one pane.
const MIN_SHARE: f64 = 0.5;

#[derive(Debug, PartialEq)]
enum Decision {
    Focus {
        block_id: String,
        label: String,
        share: f64,
    },
    AlreadyFocused {
        block_id: String,
        label: String,
    },
    NotYou,
    NoFace,
    NoClearPane {
        share: f64,
    },
    NotLooking,
}

/// What to do when speech starts: the pane looked at (and for how much of the time), the lip
/// activity over the onset, and the pane Rex has focused now.
fn decide(
    target: Option<((String, String), f64)>,
    lips: Option<f64>,
    focused: Option<&str>,
) -> Decision {
    let Some(((block_id, label), share)) = target else {
        return Decision::NotLooking;
    };
    if share < MIN_SHARE {
        return Decision::NoClearPane { share };
    }
    match lips {
        None => Decision::NoFace,
        Some(a) if a < LIPS_SPEAKING => Decision::NotYou,
        Some(_) if focused == Some(block_id.as_str()) => {
            Decision::AlreadyFocused { block_id, label }
        }
        Some(_) => Decision::Focus {
            block_id,
            label,
            share,
        },
    }
}

fn pane_name(block_id: &str, label: &str) -> String {
    let short = &block_id[block_id.len().saturating_sub(6)..];
    if label.is_empty() {
        format!("pane {short}")
    } else {
        format!("pane {label} ({short})")
    }
}

pub fn run(opts: Options) -> Result<()> {
    let mtm = MainThreadMarker::new().context("--rex must run on the main thread")?;
    let screen = Screen::main()?;
    let mut overlay = Overlay::new(mtm, screen.h_pt);

    let models = opts.models.clone();
    let runs = opts.runs.clone();
    // ONNX Runtime allows one environment per process: shared by the gaze and voice threads.
    let env = ort::init().with_name("eyetrack").build()?;
    let gaze_env = env.clone();
    let (tx, rx): (_, Receiver<FaceMsg>) = mpsc::channel();
    let gaze = std::thread::Builder::new()
        .name("gaze".into())
        .spawn(move || gaze_thread(&opts, &gaze_env, tx))?;
    let layout: Arc<Mutex<Option<Layout>>> = Arc::default();
    {
        let layout = layout.clone();
        std::thread::Builder::new()
            .name("rex-layout".into())
            .spawn(move || layout_thread(layout))?;
    }

    let debug = std::env::var_os("EYETRACK_DEBUG").is_some();
    let (vtx, vrx) = mpsc::channel::<VoiceEvent>();
    let mut voice_thread = Some(voice::spawn(&env, &models, vtx, debug)?);
    let session_start = Instant::now();
    let (jtx, jrx) = mpsc::channel::<dictate::Job>();
    {
        let (env, models, runs) = (env.clone(), models.clone(), runs.clone());
        let (rtx, rrx) = mpsc::channel();
        std::thread::Builder::new()
            .name("dictate".into())
            .spawn(move || dictate::thread(env, models, runs, jrx, session_start, rtx))?;
        rrx.recv()
            .context("dictation thread stopped")?
            .context("speech-to-text")?;
    }

    println!("gaze → Rex panes: the framed pane is the one you look at · Ctrl-C quits");
    println!("speak while looking at a pane: it is focused and your words are typed into it");
    let mut history = GazeHistory::default();
    let mut mouth = MouthActivity::default();
    let mut speaking = false;
    let mut pending: Option<Instant> = None;
    // The pane an utterance (by its onset) is aimed at, once decided; and an ended utterance.
    // The pane an utterance (by its onset) is aimed at: (onset, block, session, label, send only).
    let mut armed: Option<(Instant, String, String, String, bool)> = None;
    // Where the last utterance typed into a pane went, and when it ended: speech that resumes
    // within CONTINUE_GAP goes there too, and a short one said while looking away may be "send".
    let mut last_aimed: Option<(Instant, String, String, String)> = None;
    let mut finished: Option<(Instant, Instant, Vec<f32>)> = None;
    let mut heard_after = Duration::ZERO;
    let mut selector = Selector::new(SelectorParams::default());
    let mut last: Option<GazePoint> = None;
    let mut wins = Vec::new();
    let mut wins_at = Instant::now() - Duration::from_secs(1);
    let mut shown: Option<String> = None;
    // EYETRACK_DEBUG=1: a status line every 2 s (gaze rate, position, app under the gaze).
    let (mut received, mut status_at) = (0u32, Instant::now());
    loop {
        overlay.pump(Duration::from_millis(10));
        loop {
            match rx.try_recv() {
                Ok(FaceMsg::Gaze(g)) => {
                    if last.is_none() {
                        println!(
                            "[{:.1}s] gaze tracking started",
                            g.t.saturating_duration_since(session_start).as_secs_f64()
                        );
                    }
                    last = Some(g);
                    received += 1;
                }
                Ok(FaceMsg::Mouth { t, shape }) => mouth.push(t, shape[0]),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return gaze
                        .join()
                        .map_err(|_| anyhow::anyhow!("gaze thread panicked"))?;
                }
            }
        }
        let now = Instant::now();
        // Window positions change rarely; the list costs about a millisecond.
        if now - wins_at > Duration::from_millis(250) {
            wins = windows::on_screen();
            wins_at = now;
        }
        let fresh = last.filter(|g| now - g.t < STALE);
        let (hit, raw_hit) = match (fresh, layout.lock().unwrap().as_ref()) {
            (Some(g), Some(l)) => (
                hit_test(g.pt, g.pt_per_deg, l, &wins),
                hit_test(g.raw, g.pt_per_deg, l, &wins),
            ),
            _ => (None, None),
        };
        if debug && now - status_at >= Duration::from_secs(2) {
            let under = fresh.and_then(|g| windows::front_at(&wins, g.pt).map(|w| w.owner.clone()));
            eprintln!(
                "[debug] gaze {:.0} Hz, at {:?} over {:?}, layout {}",
                received as f64 / (now - status_at).as_secs_f64(),
                fresh.map(|g| [g.pt[0].round(), g.pt[1].round()]),
                under,
                layout
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or("none".to_string(), |l| format!("{} panes", l.panes.len()))
            );
            (received, status_at) = (0, now);
        }
        selector.update(now, fresh.map(|g| g.t), hit, raw_hit);
        history.record(
            now,
            selector
                .current
                .as_ref()
                .map(|h| (h.block_id.clone(), h.label.clone())),
        );
        // A failed voice thread must not go unnoticed.
        if voice_thread.as_ref().is_some_and(|h| h.is_finished()) {
            match voice_thread.take().unwrap().join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(e.context("voice")),
                Err(_) => anyhow::bail!("voice thread panicked"),
            }
        }
        if !speaking {
            mouth.sample_quiet(now);
        }
        let secs = |t: Instant| t.saturating_duration_since(session_start).as_secs_f64();
        while let Ok(ev) = vrx.try_recv() {
            match ev {
                VoiceEvent::Start { onset } => {
                    teaser::event(onset, "speech_start", serde_json::json!({}));
                    speaking = true;
                    pending = Some(onset);
                    heard_after = now.saturating_duration_since(onset);
                }
                VoiceEvent::Level { t, prob, rms } => {
                    if teaser::active() {
                        teaser::event(t, "level", serde_json::json!({
                            "prob": (prob * 1000.0).round() / 1000.0,
                            "rms": (rms * 10000.0).round() / 10000.0,
                        }));
                    }
                }
                VoiceEvent::End { onset, end, audio } => {
                    teaser::event(end, "speech_end", serde_json::json!({}));
                    speaking = false;
                    let lips = mouth
                        .activity(onset - LIPS_BEFORE, end)
                        .map_or("face not seen".into(), |a| format!("lips {a:.4}"));
                    println!(
                        "[{:.1}s] speech ended: {:.1} s, {:.1} s of audio kept · {lips} over all of it",
                        secs(end),
                        (end - onset).as_secs_f64(),
                        audio.len() as f64 / voice::RATE as f64
                    );
                    finished = Some((onset, end, audio));
                }
            }
        }
        // Decide as soon as the lips clearly move; at DECIDE_AFTER if they move at all. If they
        // still look still then, wait for the end of the speech and judge all of it: an "mm" or
        // a breath before the words must not throw the sentence away. The pane is the one looked
        // at around the onset either way, wherever the eyes go while speaking.
        let lips_so_far = pending.and_then(|o| mouth.activity(o - LIPS_BEFORE, now));
        if let Some(onset) = pending
            && (lips_so_far.is_some_and(|a| a >= LIPS_SURE)
                || (now >= onset + DECIDE_AFTER && lips_so_far.is_some_and(|a| a >= LIPS_SPEAKING))
                || !speaking)
        {
            pending = None;
            let lips = mouth.activity(onset - LIPS_BEFORE, now);
            let resumed = last_aimed
                .as_ref()
                .filter(|(end, ..)| onset.saturating_duration_since(*end) < CONTINUE_GAP);
            let target = match resumed {
                Some((_, block, _, label)) => Some(((block.clone(), label.clone()), 1.0)),
                None => history.dominant(onset - LOOK_BEFORE, onset + LOOK_AFTER),
            };
            let focused = layout
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|l| l.focused.clone());
            let decision = decide(target, lips, focused.as_deref());
            let lips_txt = lips.map_or("face not seen".into(), |a| {
                let base = mouth
                    .baseline()
                    .map_or(String::new(), |b| format!(", ×{:.1} quiet", a / b));
                format!("lips {a:.4}{base}")
            });
            if let Decision::Focus {
                block_id, label, ..
            }
            | Decision::AlreadyFocused { block_id, label } = &decision
                && let Some(session) = layout
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|l| l.session_id.clone())
            {
                armed = Some((onset, block_id.clone(), session, label.clone(), false));
            }
            // Looking away (at the camera, say) but speaking soon after typing into a pane: it
            // may be "send"; dictation only acts on that.
            if matches!(decision, Decision::NotLooking | Decision::NoClearPane { .. })
                && lips.is_some_and(|a| a >= LIPS_SPEAKING)
                && let Some((end, block, session, label)) = &last_aimed
                && onset.saturating_duration_since(*end) < SEND_ONLY_WITHIN
            {
                armed = Some((onset, block.clone(), session.clone(), label.clone(), true));
            }
            let what = match &decision {
                Decision::Focus {
                    block_id,
                    label,
                    share,
                } => {
                    let (session, block) = (
                        layout
                            .lock()
                            .unwrap()
                            .as_ref()
                            .map(|l| l.session_id.clone()),
                        block_id.clone(),
                    );
                    if let Some(session) = session {
                        // A rex call takes tens of ms: keep it off the overlay's thread.
                        std::thread::spawn(move || {
                            if let Err(e) = rex::focus(&session, &block) {
                                eprintln!("focus failed: {e:#}");
                            }
                        });
                        if let Some(l) = layout.lock().unwrap().as_mut() {
                            l.focused = Some(block_id.clone());
                        }
                    }
                    format!(
                        "focus {} (gaze {:.0}%)",
                        pane_name(block_id, label),
                        share * 100.0
                    )
                }
                Decision::AlreadyFocused { block_id, label } => {
                    format!("{} already focused", pane_name(block_id, label))
                }
                Decision::NotYou => "lips still: someone else talking, ignored".into(),
                Decision::NoFace => "face not seen: ignored".into(),
                Decision::NoClearPane { share } => {
                    format!("no clear pane (best {:.0}%): ignored", share * 100.0)
                }
                Decision::NotLooking => "not looking at Rex: ignored".into(),
            };
            teaser::event(now, "decision", serde_json::json!({"onset_ago": now.saturating_duration_since(onset).as_secs_f64(), "what": what}));
            println!(
                "[{:.1}s] speech → {what} · {lips_txt} · heard after {:.0} ms, decided after {:.0} ms",
                secs(onset),
                heard_after.as_secs_f64() * 1000.0,
                now.saturating_duration_since(onset).as_secs_f64() * 1000.0
            );
        }
        // An ended utterance aimed at a pane goes to dictation (once its pane is decided).
        if let Some((onset, end, audio)) = finished.take() {
            if pending == Some(onset) {
                finished = Some((onset, end, audio));
            } else if let Some((_, block_id, session_id, label, send_only)) =
                armed.take_if(|a| a.0 == onset)
                && (!send_only || end - onset < SEND_ONLY_SPEECH)
            {
                if !send_only {
                    last_aimed = Some((end, block_id.clone(), session_id.clone(), label));
                }
                let _ = jtx.send(dictate::Job {
                    session_id,
                    block_id,
                    audio,
                    onset,
                    speech: end - onset,
                    lips: mouth.activity(onset - LIPS_BEFORE, end),
                    send_only,
                });
            }
        }
        overlay.show(selector.current.as_ref().map(|h| h.rect));
        let id = selector.current.as_ref().map(|h| h.block_id.clone());
        if id != shown {
            teaser::event(now, "pane", match &selector.current {
                Some(h) => serde_json::json!({"block": h.block_id, "label": h.label, "rect": h.rect}),
                None => serde_json::json!({"block": null}),
            });
            match &selector.current {
                Some(h) => println!("looking at {}", pane_name(&h.block_id, &h.label)),
                None => println!("not looking at Rex"),
            }
            shown = id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::OneEuro;
    use crate::rex::Pane;

    fn hit(id: &str, margin_deg: f64) -> Option<Hit> {
        Some(Hit {
            block_id: id.into(),
            label: String::new(),
            rect: [0.0; 4],
            margin_deg: [margin_deg; 2],
        })
    }

    #[test]
    fn selector_dwells_ignores_edges_and_has_grace() {
        let t0 = Instant::now();
        let ms = |m: u64| t0 + Duration::from_millis(m);
        // Slow path only.
        let mut s = Selector::new(SelectorParams {
            fast_frames: 0,
            ..SelectorParams::default()
        });
        let id = |s: &Selector| s.current.as_ref().map(|h| h.block_id.clone());
        let up =
            |s: &mut Selector, t: u64, h: Option<Hit>| s.update(ms(t), Some(ms(t)), h.clone(), h);

        up(&mut s, 0, hit("a", 5.0));
        assert_eq!(id(&s), None, "needs to dwell first");
        up(&mut s, 200, hit("a", 5.0));
        assert_eq!(id(&s).as_deref(), Some("a"));
        // A glance at b shorter than the dwell does not switch.
        up(&mut s, 300, hit("b", 5.0));
        up(&mut s, 350, hit("a", 5.0));
        up(&mut s, 400, hit("b", 5.0));
        assert_eq!(id(&s).as_deref(), Some("a"));
        // Near b's edge: ambiguous, no switch however long.
        up(&mut s, 500, hit("b", 0.5));
        up(&mut s, 900, hit("b", 0.5));
        assert_eq!(id(&s).as_deref(), Some("a"));
        // Well inside b for longer than the dwell: switch.
        up(&mut s, 1000, hit("b", 3.0));
        up(&mut s, 1200, hit("b", 3.0));
        assert_eq!(id(&s).as_deref(), Some("b"));
        // Leaving Rex briefly keeps the selection; leaving for longer drops it.
        up(&mut s, 1300, None);
        up(&mut s, 1500, None);
        assert_eq!(id(&s).as_deref(), Some("b"));
        up(&mut s, 1800, None);
        assert_eq!(id(&s), None);
    }

    #[test]
    fn history_picks_the_pane_looked_at_before_speaking() {
        let t0 = Instant::now();
        let ms = |m: u64| t0 + Duration::from_millis(m);
        let p = |id: &str| Some((id.to_string(), String::new()));
        let mut h = GazeHistory::default();
        h.record(ms(0), p("a"));
        h.record(ms(1000), p("b")); // looked at b...
        h.record(ms(1700), None); // ...then away just before speaking at 1900
        h.record(ms(1800), p("a"));
        let ((id, _), share) = h.dominant(ms(900), ms(2100)).unwrap();
        assert_eq!(id, "b");
        assert!((share - 0.7 / 1.2).abs() < 1e-6, "{share}");
        // Off Rex the whole time: nothing.
        let mut off = GazeHistory::default();
        off.record(ms(0), None);
        assert!(off.dominant(ms(100), ms(500)).is_none());
    }

    #[test]
    fn mouth_activity_against_quiet_baseline() {
        let t0 = Instant::now();
        let mut m = MouthActivity::default();
        // 5 s still lips (tiny noise), then 1 s of 5 Hz movement.
        for i in 0..120 {
            let t = t0 + Duration::from_millis(i * 50);
            let open = if i < 100 {
                0.05 + 0.002 * ((i % 3) as f64 - 1.0)
            } else {
                0.05 + 0.08 * (i as f64 * 0.05 * std::f64::consts::TAU * 5.0).sin().abs()
            };
            m.push(t, open);
            if i < 100 {
                m.sample_quiet(t);
            }
        }
        let base = m.baseline().unwrap();
        let talk = m
            .activity(
                t0 + Duration::from_millis(5000),
                t0 + Duration::from_millis(6000),
            )
            .unwrap();
        assert!(talk / base > 5.0, "talk {talk} vs quiet {base}");
    }

    #[test]
    fn decides_only_for_own_speech_at_a_clear_pane() {
        let t = |share| Some((("b1".to_string(), "shell".to_string()), share));
        assert_eq!(decide(None, Some(0.01), None), Decision::NotLooking);
        assert!(matches!(
            decide(t(0.45), Some(0.03), None),
            Decision::NoClearPane { .. }
        ));
        // A video talking while you look at a pane: lips still.
        assert_eq!(decide(t(0.73), Some(0.0001), Some("b0")), Decision::NotYou);
        assert_eq!(decide(t(1.0), None, Some("b0")), Decision::NoFace);
        assert!(matches!(
            decide(t(1.0), Some(0.06), Some("b1")),
            Decision::AlreadyFocused { .. }
        ));
        assert!(matches!(
            decide(t(0.8), Some(0.008), Some("b0")),
            Decision::Focus { .. }
        ));
    }

    #[test]
    fn fast_path_needs_consecutive_deep_samples() {
        let t0 = Instant::now();
        let ms = |m: u64| t0 + Duration::from_millis(m);
        let mut s = Selector::new(SelectorParams::default());
        s.current = hit("a", 5.0);
        // One deep raw sample in b, then a sample back in a: no switch.
        s.update(ms(0), Some(ms(0)), hit("a", 5.0), hit("b", 5.0));
        s.update(ms(50), Some(ms(50)), hit("a", 5.0), hit("a", 5.0));
        s.update(ms(100), Some(ms(100)), hit("a", 5.0), hit("b", 5.0));
        // The same sample seen again by the main loop does not count twice.
        s.update(ms(110), Some(ms(100)), hit("a", 5.0), hit("b", 5.0));
        assert_eq!(s.current.as_ref().unwrap().block_id, "a");
        // A second consecutive deep sample: switch before the smoothed gaze gets there.
        s.update(ms(150), Some(ms(150)), hit("a", 5.0), hit("b", 5.0));
        assert_eq!(s.current.as_ref().unwrap().block_id, "b");
    }

    /// Two panes stacked vertically on a 3008×1692 pt screen at ~45 pt per degree; gaze at 20 fps
    /// with raw noise of 1.2° horizontally and 1.8° vertically (as measured). Prints, for the old
    /// and the new parameters: time to follow a jump between pane centres, and false switches
    /// while fixating 3° from the shared edge.
    fn simulate(params: SelectorParams, seed: u64, near_deg: f64, bias_deg: f64) -> (f64, f64) {
        let t0 = Instant::now();
        let layout = Layout {
            session_id: String::new(),
            app_pid: 0,
            focused: None,
            panes: vec![
                Pane {
                    block_id: "top".into(),
                    label: String::new(),
                    rect: [0.0, 0.0, 1.0, 0.5],
                },
                Pane {
                    block_id: "bottom".into(),
                    label: String::new(),
                    rect: [0.0, 0.5, 1.0, 0.5],
                },
            ],
        };
        let window = [0.0, 0.0, 3008.0, 1692.0];
        let ppd = 45.0;
        let edge_y = 40.0 + (1692.0 - 40.0) / 2.0;
        let mut rng = seed;
        let mut gauss = || {
            (0..12)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (rng >> 11) as f64 / (1u64 << 53) as f64
                })
                .sum::<f64>()
                - 6.0
        };
        let dt = 0.05;
        let (mut latency, mut jumps, mut false_switches, mut minutes) = (0.0, 0, 0, 0.0);
        for trial in 0..40 {
            let mut sel = Selector::new(params);
            let mut filter = OneEuro::default();
            // 3 s fixating `near_deg` above the shared edge (in the top pane), with a calibration
            // bias towards the edge, then a jump to the bottom pane's centre.
            let near = [1500.0, edge_y - (near_deg - bias_deg) * ppd];
            let far = [1500.0, edge_y + (1692.0 - edge_y) / 2.0];
            let mut switched_at = None;
            for k in 0..120 {
                let t = k as f64 * dt + trial as f64 * 10.0;
                let target = if k < 60 { near } else { far };
                let raw = [
                    target[0] + 1.2 * ppd * gauss(),
                    target[1] + 1.8 * ppd * gauss(),
                ];
                let f = filter.filter(t, [raw[0] / ppd, raw[1] / ppd]);
                let smooth = [f[0] * ppd, f[1] * ppd];
                let now = t0 + Duration::from_secs_f64(t);
                let before = sel.current.as_ref().map(|h| h.block_id.clone());
                sel.update(
                    now,
                    Some(now),
                    pane_hit(&layout, window, smooth, ppd),
                    pane_hit(&layout, window, raw, ppd),
                );
                let after = sel.current.as_ref().map(|h| h.block_id.clone());
                if (20..60).contains(&k) && before.is_some() && after != before {
                    false_switches += 1;
                }
                if k >= 60 && switched_at.is_none() && after.as_deref() == Some("bottom") {
                    switched_at = Some((k - 60) as f64 * dt);
                }
            }
            minutes += 40.0 * dt / 60.0;
            latency += switched_at.unwrap_or(1.0);
            jumps += 1;
        }
        (
            latency / jumps as f64 * 1e3,
            false_switches as f64 / minutes,
        )
    }

    #[test]
    fn selector_simulation() {
        let old = SelectorParams {
            fast_frames: 0,
            vertical_factor: 1.0,
            ..SelectorParams::default()
        };
        let new = SelectorParams::default();
        for (near, bias) in [(3.0, 0.0), (2.5, 1.5), (2.0, 1.5)] {
            let (lo, fo) = simulate(old, 1, near, bias);
            let (ln, fnew) = simulate(new, 1, near, bias);
            println!(
                "looking {near}° from the edge, {bias}° bias towards it: old {lo:.0} ms / {fo:.1} false switches per min, new {ln:.0} ms / {fnew:.1}"
            );
            assert!(ln < lo * 0.8, "faster: {ln:.0} vs {lo:.0} ms");
            assert!(fnew <= fo, "no more false switches: {fnew:.1} vs {fo:.1}");
        }
    }
}
