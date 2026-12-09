mod calib;
mod camera;
mod dictate;
mod enroll;
mod face;
mod features;
mod filter;
mod focus;
mod gaze;
mod imgops;
mod lipstest;
mod overlay;
mod rex;
mod speaker;
mod stt;
mod teaser;
mod voice;
mod windows;

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use minifb::{Key, KeyRepeat, Window, WindowOptions};

use face::{Face, FaceTracker};
use features::{FeatureExtractor, Features};
use gaze::{Gaze, GazeNet, Intrinsics};
use imgops::{Bgra, Roi, downscale_to_u32, warp_u32};
use nalgebra::Vector3;

const HELP: &str = "\
eyetrack — webcam eye tracking: face, head pose, UniGaze gaze network, calibration, smoothing

USAGE: eyetrack [OPTIONS]

OPTIONS:
  --camera NAME     part of the camera name            [default: auto: MX Brio, else FaceTime]
  --size WxH        capture resolution                 [default: 1920x1080]
  --fps N           capture frame rate                 [default: 60]
  --models DIR      folder with the models             [default: ./models]
  --frames N        no window: process N frames, print timing percentiles, exit
  --snapshot FILE   with --frames: save the last annotated frame as PPM
  --record FILE     write per-frame features (head pose, iris, openness, blink) as CSV
  --calibrate       full-screen calibration + validation, then live gaze; saved for --live
  --live            full-screen live gaze with this screen's calibration (runs/calibration-WxHmm.csv)
  --rex             gaze-driven Rex: frames the terminal pane you look at
  --teaser DIR      with --rex: record a take for the teaser (video, audio, landmarks, events)
  --lips-test       guided recording of your speech vs other voices (runs/lips-*.csv)
  --enroll-voice    record your voice print, so only your voice is typed (runs/voiceprint.json)
  --fov DEG         camera diagonal field of view (Logi Options+ setting)
                    [default: the saved calibration's, else 90]
  --runs DIR        where calibration sessions are saved      [default: runs]
  --evaluate FILE   refit and report from a saved calibration session
  --bench-model     time the landmark model alone (no camera) and exit
  --list            list cameras and their formats
  -h, --help

KEYS: M toggle face mesh · S save snapshot.ppm · Esc/Q quit";

struct Args {
    camera: String,
    width: i32,
    height: i32,
    fps: f64,
    models: PathBuf,
    frames: Option<usize>,
    snapshot: Option<PathBuf>,
    record: Option<PathBuf>,
    teaser: Option<PathBuf>,
    bench_model: bool,
    calibrate: bool,
    live: bool,
    rex: bool,
    lips_test: bool,
    enroll_voice: bool,
    fov: Option<f64>,
    runs: PathBuf,
    evaluate: Option<PathBuf>,
}

fn parse_args() -> Result<Option<Args>> {
    let mut a = Args {
        camera: "auto".into(),
        width: 1920,
        height: 1080,
        fps: 60.0,
        models: PathBuf::from("models"),
        frames: None,
        snapshot: None,
        record: None,
        teaser: None,
        bench_model: false,
        calibrate: false,
        live: false,
        rex: false,
        lips_test: false,
        enroll_voice: false,
        fov: None,
        runs: PathBuf::from("runs"),
        evaluate: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut val = || it.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--camera" => a.camera = val()?,
            "--size" => {
                let v = val()?;
                let (w, h) = v.split_once('x').context("--size is WxH")?;
                (a.width, a.height) = (w.parse()?, h.parse()?);
            }
            "--fps" => a.fps = val()?.parse()?,
            "--models" => a.models = val()?.into(),
            "--frames" => a.frames = Some(val()?.parse()?),
            "--snapshot" => a.snapshot = Some(val()?.into()),
            "--record" => a.record = Some(val()?.into()),
            "--bench-model" => a.bench_model = true,
            "--calibrate" => a.calibrate = true,
            "--live" => a.live = true,
            "--rex" => a.rex = true,
            "--teaser" => a.teaser = Some(val()?.into()),
            "--lips-test" => a.lips_test = true,
            "--enroll-voice" => a.enroll_voice = true,
            "--fov" => a.fov = Some(val()?.parse()?),
            "--runs" => a.runs = val()?.into(),
            "--evaluate" => a.evaluate = Some(val()?.into()),
            "--list" => {
                camera::list();
                return Ok(None);
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(None);
            }
            other => bail!("unknown argument {other}\n\n{HELP}"),
        }
    }
    Ok(Some(a))
}

// ---------------------------------------------------------------------------------------------
// Overlay drawing on a 0RGB buffer.

struct Canvas<'a> {
    buf: &'a mut [u32],
    w: usize,
    h: usize,
}

impl Canvas<'_> {
    fn put(&mut self, x: i32, y: i32, c: u32) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            self.buf[y as usize * self.w + x as usize] = c;
        }
    }
    fn dot(&mut self, x: f32, y: f32, r: i32, c: u32) {
        let (x, y) = (x.round() as i32, y.round() as i32);
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.put(x + dx, y + dy, c);
                }
            }
        }
    }
    fn line(&mut self, (x0, y0): (f32, f32), (x1, y1): (f32, f32), c: u32) {
        let n = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as i32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            self.put(
                (x0 + (x1 - x0) * t).round() as i32,
                (y0 + (y1 - y0) * t).round() as i32,
                c,
            );
        }
    }
    fn rect(&mut self, x: usize, y: usize, w: usize, h: usize, c: u32) {
        let p = |a: usize, b: usize| (a as f32, b as f32);
        self.line(p(x, y), p(x + w, y), c);
        self.line(p(x + w, y), p(x + w, y + h), c);
        self.line(p(x + w, y + h), p(x, y + h), c);
        self.line(p(x, y + h), p(x, y), c);
    }
    fn roi(&mut self, r: &Roi, k: f32, c: u32) {
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];
        for w in corners.windows(2) {
            let a = r.image_point(w[0].0, w[0].1);
            let b = r.image_point(w[1].0, w[1].1);
            self.line((a.0 * k, a.1 * k), (b.0 * k, b.1 * k), c);
        }
    }
}

const GREEN: u32 = 0x00_40_e0_60;
const RED: u32 = 0x00_ff_30_30;
const YELLOW: u32 = 0x00_ff_e0_40;
const CYAN: u32 = 0x00_40_d0_ff;
const BLUE: u32 = 0x00_50_70_ff;

const INSET_W: usize = 320;
const INSET_H: usize = 160;

/// Crop around one eye, aligned with the face's roll, for the magnified inset.
fn eye_roi(face: &Face, corners: (usize, usize)) -> Roi {
    let (ax, ay) = face.xy(corners.0);
    let (bx, by) = face.xy(corners.1);
    let width = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt() * 2.0;
    Roi {
        cx: (ax + bx) / 2.0,
        cy: (ay + by) / 2.0,
        w: width,
        h: width * INSET_H as f32 / INSET_W as f32,
        angle: face.roll(),
    }
}

#[allow(clippy::too_many_arguments)]
fn render(
    frame: &camera::Frame,
    tracked: Option<(&Face, &Features)>,
    nose_tip: Vector3<f32>,
    gaze: Option<(&Gaze, &Intrinsics, &[u32])>,
    show_mesh: bool,
    display: &mut [u32],
    dw: usize,
    dh: usize,
) {
    let img = Bgra {
        width: frame.width,
        height: frame.height,
        data: &frame.data,
    };
    let k = dw as f32 / frame.width as f32;
    downscale_to_u32(img, frame.width / dw, display);
    let mut cv = Canvas {
        buf: display,
        w: dw,
        h: dh,
    };
    let Some((face, feat)) = tracked else { return };

    cv.roi(&face.roi, k, if face.detected { YELLOW } else { CYAN });
    if show_mesh {
        for p in &face.points[..468] {
            cv.put((p[0] * k) as i32, (p[1] * k) as i32, GREEN);
        }
    }
    // Head axes from the nose tip, 4 cm long: x red, y (down) green, z (into the face) blue.
    let origin = nose_tip;
    let o = FeatureExtractor::project(&feat.pose, origin);
    for (axis, color) in [
        (Vector3::x(), RED),
        (Vector3::y(), GREEN),
        (Vector3::z(), BLUE),
    ] {
        let e = FeatureExtractor::project(&feat.pose, origin + axis * 4.0);
        cv.line((o.0 * k, o.1 * k), (e.0 * k, e.1 * k), color);
    }
    for c in [face::RIGHT_IRIS[0], face::LEFT_IRIS[0]] {
        let (x, y) = face.xy(c);
        cv.dot(x * k, y * k, 2, RED);
    }

    // Gaze network: ray from the face centre (25 cm long) and the normalized face it saw,
    // bottom-left.
    if let Some((g, cam, crop)) = gaze {
        let project = |p: nalgebra::Vector3<f64>| {
            (
                ((p.x / p.z) * cam.f + cam.cx) as f32 * k,
                ((p.y / p.z) * cam.f + cam.cy) as f32 * k,
            )
        };
        let end = g.origin + g.direction(g.pitchyaw) * 250.0;
        if end.z > 50.0 {
            cv.line(project(g.origin), project(end), YELLOW);
        }
        let n = GazeNet::CROP_SIZE;
        let (ox, oy) = (8, dh.saturating_sub(n + 8));
        if n + 8 < dw && n + 8 < dh {
            for y in 0..n {
                cv.buf[(oy + y) * dw + ox..][..n].copy_from_slice(&crop[y * n..(y + 1) * n]);
            }
            cv.rect(ox, oy, n, n, YELLOW);
        }
    }

    // Magnified eyes, top-left: subject's right eye (image left) first.
    let eyes = [
        (
            face::RIGHT_EYE_CORNERS,
            &face::RIGHT_EYE_CONTOUR,
            &face::RIGHT_IRIS,
        ),
        (
            face::LEFT_EYE_CORNERS,
            &face::LEFT_EYE_CONTOUR,
            &face::LEFT_IRIS,
        ),
    ];
    for (slot, (corners, contour, iris)) in eyes.iter().enumerate() {
        let (ox, oy) = (8 + slot * (INSET_W + 8), 8);
        if ox + INSET_W >= dw || oy + INSET_H >= dh {
            continue;
        }
        let roi = eye_roi(face, *corners);
        warp_u32(img, &roi, INSET_W, INSET_H, &mut cv.buf[oy * dw + ox..], dw);
        let to_inset = |i: usize| {
            let (u, v) = roi.roi_point(face.points[i][0], face.points[i][1]);
            (
                ox as f32 + u * INSET_W as f32,
                oy as f32 + v * INSET_H as f32,
            )
        };
        for i in 0..contour.len() {
            cv.line(
                to_inset(contour[i]),
                to_inset(contour[(i + 1) % contour.len()]),
                GREEN,
            );
        }
        // Iris circle through the four boundary points, and its centre.
        let (cx, cy) = to_inset(iris[0]);
        let r = iris[1..]
            .iter()
            .map(|&i| {
                let (x, y) = to_inset(i);
                ((x - cx).powi(2) + (y - cy).powi(2)).sqrt()
            })
            .sum::<f32>()
            / 4.0;
        for s in 0..64 {
            let a = s as f32 / 64.0 * std::f32::consts::TAU;
            cv.put((cx + r * a.cos()) as i32, (cy + r * a.sin()) as i32, RED);
        }
        cv.dot(cx, cy, 2, RED);
        cv.rect(
            ox,
            oy,
            INSET_W,
            INSET_H,
            if feat.blink { RED } else { 0x00_80_80_80 },
        );
        if feat.blink {
            cv.rect(ox + 1, oy + 1, INSET_W - 2, INSET_H - 2, RED);
        }
    }
}

fn save_ppm(path: &std::path::Path, buf: &[u32], w: usize, h: usize) -> Result<()> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for &p in buf {
        out.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

// ---------------------------------------------------------------------------------------------
// Timing.

#[derive(Default)]
struct Sample {
    wait: f32,
    detect: f32,
    prep: f32,
    landmarks: f32,
    process: f32,
    latency: f32,
    gaze: f32,
    feat: Option<Features>,
}

fn pct(v: &mut [f32], p: f32) -> f32 {
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * p).round() as usize]
}

/// Report rows: label, value of one frame (and for features: is it an iris offset).
type StageRow = (&'static str, fn(&Sample) -> f32);
type FeatureRow = (&'static str, fn(&Features) -> f32, bool);

fn mean_std(v: &[f32]) -> (f32, f32) {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    (
        m,
        (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n).sqrt(),
    )
}

/// Rough eye rotation for an iris offset in eye widths: canonical eye width 2.6 cm, eyeball
/// rotation radius ~1.2 cm. Only to put noise in familiar units.
fn iris_to_deg(u: f32) -> f32 {
    (u * 2.6 / 1.2).clamp(-1.0, 1.0).asin().to_degrees()
}

/// Frame-to-frame jitter: std of the difference between consecutive frames divided by √2. Unlike
/// the plain std, slow real movement (head drifting, looking around) barely affects it.
fn jitter(v: &[f32]) -> f32 {
    let d: Vec<f32> = v.windows(2).map(|w| w[1] - w[0]).collect();
    mean_std(&d).1 / std::f32::consts::SQRT_2
}

fn report_features(samples: &[Sample]) {
    let feats: Vec<&Features> = samples.iter().filter_map(|s| s.feat.as_ref()).collect();
    let open: Vec<&Features> = feats.iter().copied().filter(|f| !f.blink).collect();
    let blinks = feats
        .windows(2)
        .filter(|w| w[1].blink && !w[0].blink)
        .count();
    println!(
        "\nfeatures: {} frames with a face, {} flagged as blink ({} blinks)",
        feats.len(),
        feats.len() - open.len(),
        blinks
    );
    if open.len() < 3 {
        return;
    }
    println!(
        "{:<26}{:>10}{:>10}{:>14}",
        "(open-eye frames)", "mean", "std", "jitter"
    );
    let col = |f: fn(&Features) -> f32| open.iter().map(|x| f(x)).collect::<Vec<f32>>();
    let rows: [FeatureRow; 8] = [
        ("head yaw (deg)", |f| f.pose.yaw, false),
        ("head pitch (deg)", |f| f.pose.pitch, false),
        ("head roll (deg)", |f| f.pose.roll, false),
        ("fit error (cm)", |f| f.pose.fit_error, false),
        ("iris x, mean of eyes", |f| f.iris_mean()[0], true),
        ("iris y, mean of eyes", |f| f.iris_mean()[1], true),
        ("openness R", |f| f.eyes[0].openness, false),
        ("openness L", |f| f.eyes[1].openness, false),
    ];
    for (name, f, iris) in rows {
        let v = col(f);
        let (m, sd) = mean_std(&v);
        let j = jitter(&v);
        if iris {
            println!(
                "{name:<26}{m:>10.4}{sd:>10.4}{j:>8.4} ≈{:.2}°",
                iris_to_deg(j)
            );
        } else {
            println!("{name:<26}{m:>10.3}{sd:>10.3}{j:>14.3}");
        }
    }
}

fn report(samples: &[Sample], elapsed: f32, dropped: u64, faces: usize) {
    let n = samples.len();
    println!(
        "{n} frames in {elapsed:.2} s = {:.1} fps processed, {dropped} camera frames dropped, face found in {faces}",
        n as f32 / elapsed
    );
    println!("{:<22}{:>8}{:>8}{:>8}", "stage (ms)", "p50", "p95", "max");
    let rows: [StageRow; 7] = [
        ("wait for frame", |s| s.wait),
        ("face detector", |s| s.detect),
        ("crop 256x256", |s| s.prep),
        ("landmark model", |s| s.landmarks),
        ("gaze network", |s| s.gaze),
        ("tracking total", |s| s.process),
        ("capture -> result", |s| s.latency),
    ];
    for (name, f) in rows {
        let mut v: Vec<f32> = samples.iter().map(f).collect();
        let max = v.iter().cloned().fold(0.0, f32::max);
        println!(
            "{name:<22}{:>8.2}{:>8.2}{:>8.2}",
            pct(&mut v, 0.5),
            pct(&mut v, 0.95),
            max
        );
    }
    report_features(samples);
}

fn main() -> Result<()> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    if let Some(path) = &args.evaluate {
        return calib::evaluate_file(path);
    }
    if args.enroll_voice {
        return enroll::run(&args.models, &args.runs);
    }
    let mut args = args;
    args.camera = camera::resolve(&args.camera)?;
    println!("camera: {}", args.camera);
    // The field of view must match the one the calibration was made with.
    let saved_path = calib::saved_path(&args.runs, &calib::Screen::main()?);
    let saved_fov = calib::session_fov(&saved_path).or(saved_path.exists().then_some(90.0));
    let fov = args
        .fov
        .or(saved_fov)
        .unwrap_or_else(|| camera::default_fov(&args.camera));
    if let (Some(a), Some(b)) = (args.fov, saved_fov)
        && (a - b).abs() > 0.5
        && !args.calibrate
    {
        eprintln!(
            "warning: --fov {a} but the saved calibration was made at {b}°: gaze will be off"
        );
    }
    println!("camera field of view: {fov}°");
    if args.rex || args.lips_test {
        if !saved_path.exists() {
            bail!(
                "no saved calibration at {}: run --calibrate first",
                saved_path.display()
            );
        }
        let opts = focus::Options {
            runs: args.runs.clone(),
            camera: args.camera.clone(),
            width: args.width,
            height: args.height,
            fps: args.fps,
            models: args.models.clone(),
            fov_diag_deg: fov,
            calibration: saved_path,
        };
        if let Some(dir) = &args.teaser {
            if !args.rex {
                bail!("--teaser goes with --rex");
            }
            teaser::start(dir, args.fps)?;
        }
        return if args.lips_test {
            lipstest::run(opts, &args.runs)
        } else {
            focus::run(opts)
        };
    }
    let env = ort::init().with_name("eyetrack").build()?;
    let mut tracker = FaceTracker::new(&env, &args.models)?;
    let mut gaze_net = match GazeNet::new(&args.models) {
        Ok(n) => Some(n),
        Err(e) => {
            eprintln!("gaze network disabled: {e:#}");
            None
        }
    };
    let mut extractor = FeatureExtractor::default();
    let mut record = match &args.record {
        Some(path) => {
            let mut w = std::io::BufWriter::new(
                std::fs::File::create(path)
                    .with_context(|| format!("creating {}", path.display()))?,
            );
            writeln!(
                w,
                "t_ms,seq,yaw,pitch,roll,scale,tx,ty,fit_error,r_iris_x,r_iris_y,r_open,l_iris_x,l_iris_y,l_open,blink"
            )?;
            Some(w)
        }
        None => None,
    };
    if args.bench_model {
        let mut t = tracker.bench_landmarks(300)?;
        let t = &mut t[30..];
        println!(
            "landmark model alone: p50 {:.2} ms, p95 {:.2} ms",
            pct(t, 0.5),
            pct(t, 0.95)
        );
        return Ok(());
    }
    let mut cam = camera::Camera::open(&args.camera, args.width, args.height, args.fps)?;
    println!("{} — {}", cam.name, cam.format);

    // Discard the first frames: the camera settles exposure and the models warm up.
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(1500) {
        if let Some((f, _)) = cam.next(Duration::from_millis(500)) {
            let img = Bgra {
                width: f.width,
                height: f.height,
                data: &f.data,
            };
            tracker.process(img)?;
            cam.recycle(f);
        }
    }

    if args.calibrate || args.live {
        let saved = if args.live {
            let path = saved_path.clone();
            if !path.exists() {
                bail!(
                    "no saved calibration at {}: run --calibrate first",
                    path.display()
                );
            }
            Some(calib::load(&path)?)
        } else {
            None
        };
        let opts = calib::Options {
            fov_diag_deg: fov,
            out_dir: args.runs.clone(),
        };
        let net = gaze_net
            .as_mut()
            .context("calibration needs the gaze network")?;
        return calib::run(&mut cam, &mut tracker, &mut extractor, net, &opts, saved);
    }

    let mut samples: Vec<Sample> = Vec::new();
    let mut dropped_total = 0;
    let mut faces = 0;
    let mut show_mesh = true;
    let mut window: Option<Window> = None;
    let (mut dw, mut dh) = (0, 0);
    let mut display: Vec<u32> = Vec::new();
    let start = Instant::now();
    let mut last_title = Instant::now();
    let mut last: Option<(Face, Features)> = None;
    let mut last_gaze: Option<Gaze> = None;
    let screen = calib::Screen::main().ok();
    let mut raw_hits: Vec<[f64; 2]> = Vec::new();

    loop {
        if args.frames.is_some_and(|n| samples.len() >= n) {
            break;
        }
        let t_wait = Instant::now();
        let Some((frame, dropped)) = cam.next(Duration::from_millis(1000)) else {
            eprintln!("no frame from camera for 1 s");
            if window.as_ref().is_some_and(|w| !w.is_open()) {
                break;
            }
            continue;
        };
        let wait = t_wait.elapsed().as_secs_f32() * 1e3;
        dropped_total += dropped;

        let t_proc = Instant::now();
        let img = Bgra {
            width: frame.width,
            height: frame.height,
            data: &frame.data,
        };
        let face = tracker.process(img)?;
        let feat = face.as_ref().map(|f| extractor.extract(f));
        let intrinsics = Intrinsics::from_fov(frame.width, frame.height, fov);
        let mut gaze = None;
        let mut gaze_ms = 0.0;
        if let (Some(net), Some(f), Some(x)) = (gaze_net.as_mut(), face.as_ref(), feat.as_ref()) {
            let g = net.estimate(img, f, &x.pose, &intrinsics)?;
            gaze_ms = net.last_ms;
            if let Some(sc) = &screen
                && !x.blink
                && let Some(hit) = calib::hit_screen(sc, g.origin, g.direction(g.pitchyaw))
            {
                raw_hits.push(hit);
            }
            gaze = Some(g);
        }
        let process = t_proc.elapsed().as_secs_f32() * 1e3;
        let latency = frame.captured.elapsed().as_secs_f32() * 1e3;
        let tm = tracker.timings;
        faces += face.is_some() as usize;
        samples.push(Sample {
            wait,
            detect: tm.detect_ms,
            prep: tm.prep_ms,
            landmarks: tm.landmarks_ms,
            process,
            latency,
            gaze: gaze_ms,
            feat,
        });
        if let (Some(w), Some(f)) = (record.as_mut(), feat.as_ref()) {
            let (p, [r, l]) = (f.pose, f.eyes);
            writeln!(
                w,
                "{:.1},{},{:.3},{:.3},{:.3},{:.4},{:.2},{:.2},{:.4},{:.5},{:.5},{:.4},{:.5},{:.5},{:.4},{}",
                frame.captured.duration_since(start).as_secs_f64() * 1e3,
                frame.seq,
                p.yaw,
                p.pitch,
                p.roll,
                p.scale,
                p.translation.x,
                p.translation.y,
                p.fit_error,
                r.iris[0],
                r.iris[1],
                r.openness,
                l.iris[0],
                l.iris[1],
                l.openness,
                f.blink as u8
            )?;
        }
        let tracked = face.as_ref().zip(feat.as_ref());

        if dw == 0 {
            // Show the frame at half size (integer box downscale keeps it cheap and sharp).
            let k = if frame.width > 1280 { 2 } else { 1 };
            (dw, dh) = (frame.width / k, frame.height / k);
            display = vec![0; dw * dh];
        }

        if args.frames.is_none() {
            render(
                &frame,
                tracked,
                extractor.canonical_point(1),
                gaze.as_ref()
                    .zip(gaze_net.as_ref())
                    .map(|(g, n)| (g, &intrinsics, &n.crop[..])),
                show_mesh,
                &mut display,
                dw,
                dh,
            );
            let win = match &mut window {
                Some(w) => w,
                None => {
                    let mut w = Window::new("eyetrack", dw, dh, WindowOptions::default())?;
                    w.set_target_fps(0);
                    window.insert(w)
                }
            };
            if !win.is_open() || win.is_key_down(Key::Escape) || win.is_key_down(Key::Q) {
                break;
            }
            if win.is_key_pressed(Key::M, KeyRepeat::No) {
                show_mesh = !show_mesh;
            }
            if win.is_key_pressed(Key::S, KeyRepeat::No) {
                save_ppm(std::path::Path::new("snapshot.ppm"), &display, dw, dh)?;
                println!("saved snapshot.ppm");
            }
            win.update_with_buffer(&display, dw, dh)?;

            if last_title.elapsed() > Duration::from_millis(500) {
                last_title = Instant::now();
                let recent = &samples[samples.len().saturating_sub(60)..];
                let avg =
                    |f: fn(&Sample) -> f32| recent.iter().map(f).sum::<f32>() / recent.len() as f32;
                let fps = 1000.0 / avg(|s| s.wait + s.process).max(0.001);
                let state = feat.as_ref().map(|f| {
                    let hit = gaze
                        .as_ref()
                        .zip(screen.as_ref())
                        .and_then(|(g, sc)| {
                            calib::hit_screen(sc, g.origin, g.direction(g.pitchyaw))
                        })
                        .map(|h| {
                            format!(" | uncalibrated gaze on screen {:.0},{:.0} mm", h[0], h[1])
                        })
                        .unwrap_or_default();
                    format!(
                        " | head yaw {:+.0}° pitch {:+.0}°{hit}{}",
                        f.pose.yaw,
                        f.pose.pitch,
                        if f.blink { " | BLINK" } else { "" }
                    )
                });
                win.set_title(&format!(
                    "eyetrack | {fps:.0} fps | tracking {:.1} ms{}",
                    avg(|s| s.process),
                    state.unwrap_or_else(|| " | no face".into())
                ));
            }
        }
        if let (Some(f), Some(x)) = (face, feat) {
            last = Some((f, x));
            last_gaze = gaze;
        }
        if let (Some(n), Some(path)) = (args.frames, &args.snapshot)
            && samples.len() == n
        {
            render(
                &frame,
                last.as_ref().map(|(f, x)| (f, x)),
                extractor.canonical_point(1),
                last_gaze
                    .as_ref()
                    .zip(gaze_net.as_ref())
                    .map(|(g, n)| (g, &intrinsics, &n.crop[..])),
                show_mesh,
                &mut display,
                dw,
                dh,
            );
            save_ppm(path, &display, dw, dh)?;
        }
        cam.recycle(frame);
    }

    if let Some(mut w) = record {
        w.flush()?;
    }
    if !samples.is_empty() {
        report(
            &samples,
            start.elapsed().as_secs_f32(),
            dropped_total,
            faces,
        );
        if let (Some(sc), false) = (&screen, raw_hits.is_empty()) {
            let n = raw_hits.len() as f64;
            let mean = [0, 1].map(|k| raw_hits.iter().map(|h| h[k]).sum::<f64>() / n);
            let on = raw_hits
                .iter()
                .filter(|h| (0.0..=sc.w_mm).contains(&h[0]) && (0.0..=sc.h_mm).contains(&h[1]))
                .count();
            println!(
                "\nuncalibrated gaze network: mean screen point {:.0},{:.0} mm (screen {:.0}×{:.0}), {:.0}% of frames on screen",
                mean[0],
                mean[1],
                sc.w_mm,
                sc.h_mm,
                on as f64 / n * 100.0
            );
        }
    }
    Ok(())
}
