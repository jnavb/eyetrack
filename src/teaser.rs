//! `--teaser DIR` (with `--rex`): records a take for the teaser video, all on one clock.
//!
//! - `video.mp4`: the camera frames the tracker processed, one per line of `frames.jsonl`
//!   (H.264 via VideoToolbox, fragmented so a Ctrl-C still leaves a playable file);
//! - `frames.jsonl`: per video frame, its time, the 478 landmarks (image pixels), blink, lip gap,
//!   gaze angles and the gaze ray projected into the image;
//! - `events.jsonl`: speech probability, speech start/end, pane under the gaze, focus decisions,
//!   voice check and the typed text;
//! - `audio.f32` + `audio.json`: the microphone (mono, native rate, f32 little-endian);
//! - `screen.mp4` + `screen.log`: the main display at 30 fps (ffmpeg, 2560 px wide, no cursor).
//!   ffmpeg stamps its frames with the system uptime clock, the one `Instant` uses, and logs the
//!   first one (`start:` in `screen.log`); `clock.json` holds that clock at the recording's start,
//!   so the screen lines up with the rest to the millisecond.
//!
//! Times are seconds since the recording started. `scripts/teaser-media.sh` turns the audio into
//! WAV and muxes it with the video.

use std::fs::File;
use std::io::{LineWriter, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{Value, json};

struct Recorder {
    dir: PathBuf,
    start: Instant,
    events: Mutex<LineWriter<File>>,
    frames: Mutex<LineWriter<File>>,
    video: Mutex<Option<SyncSender<Vec<u8>>>>,
    size: Mutex<Option<(usize, usize)>>,
    audio: Mutex<Option<File>>,
    fps: f64,
}

static REC: OnceLock<Recorder> = OnceLock::new();

/// Start recording into `dir` (created if needed). `fps` is the nominal video rate; the real
/// frame times are in `frames.jsonl`.
pub fn start(dir: &Path, fps: f64) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let open = |name: &str| -> Result<LineWriter<File>> {
        let p = dir.join(name);
        Ok(LineWriter::new(
            File::create(&p).with_context(|| format!("creating {}", p.display()))?,
        ))
    };
    let rec = Recorder {
        dir: dir.to_path_buf(),
        start: Instant::now(),
        events: Mutex::new(open("events.jsonl")?),
        frames: Mutex::new(open("frames.jsonl")?),
        video: Mutex::new(None),
        size: Mutex::new(None),
        audio: Mutex::new(None),
        fps,
    };
    REC.set(rec)
        .map_err(|_| anyhow::anyhow!("teaser recording already started"))?;
    let start = REC.get().unwrap().start;
    let uptime = uptime_secs() - start.elapsed().as_secs_f64();
    std::fs::write(dir.join("clock.json"), json!({"uptime_at_start": uptime}).to_string())?;
    match spawn_screen(dir) {
        Ok(()) => println!("teaser: recording the screen too"),
        Err(e) => eprintln!("teaser: no screen recording: {e:#}"),
    }
    println!("teaser: recording into {}", dir.display());
    Ok(())
}

/// The system uptime clock (mach_absolute_time) in seconds: what `Instant` and ffmpeg's screen
/// capture timestamps both count.
fn uptime_secs() -> f64 {
    #[repr(C)]
    struct Timebase {
        numer: u32,
        denom: u32,
    }
    unsafe extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut Timebase) -> i32;
    }
    let mut tb = Timebase { numer: 0, denom: 0 };
    // SAFETY: plain system calls; `tb` is a valid out-pointer.
    let ticks = unsafe {
        mach_timebase_info(&mut tb);
        mach_absolute_time()
    };
    ticks as f64 * tb.numer as f64 / tb.denom as f64 / 1e9
}

/// Record the main display with ffmpeg. It stays in our process group, so the Ctrl-C that stops the
/// take reaches it too and it finishes the file; a 15-minute limit stops a forgotten one.
fn spawn_screen(dir: &Path) -> Result<()> {
    let log = File::create(dir.join("screen.log"))?;
    Command::new("ffmpeg")
        .args(["-hide_banner", "-nostdin", "-y"])
        .args(["-f", "avfoundation", "-framerate", "30", "-capture_cursor", "0"])
        .args(["-pixel_format", "nv12", "-i", "Capture screen 0", "-t", "900"])
        // Scaling a 6K screen on the CPU takes ~1.4 cores and slows tracking; on the GPU ~0.1.
        .args(["-init_hw_device", "videotoolbox=vt", "-filter_hw_device", "vt"])
        .args(["-vf", "hwupload,scale_vt=w=2560:h=-2,hwdownload,format=nv12"])
        .args(["-fps_mode", "cfr", "-r", "30"])
        .args(["-c:v", "h264_videotoolbox", "-b:v", "20M"])
        .args(["-movflags", "frag_keyframe+empty_moov"])
        .arg(dir.join("screen.mp4"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log)
        .spawn()
        .context("starting ffmpeg for the screen")?;
    Ok(())
}

pub fn active() -> bool {
    REC.get().is_some()
}

fn secs(rec: &Recorder, t: Instant) -> f64 {
    // Before the start (audio pre-roll) comes out negative.
    match t.checked_duration_since(rec.start) {
        Some(d) => d.as_secs_f64(),
        None => -rec.start.duration_since(t).as_secs_f64(),
    }
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// One event: `kind` plus `fields` (an object), stamped with `t`.
pub fn event(t: Instant, kind: &str, fields: Value) {
    let Some(rec) = REC.get() else { return };
    let mut v = json!({"t": r3(secs(rec, t)), "kind": kind});
    if let (Some(o), Value::Object(f)) = (v.as_object_mut(), fields) {
        o.extend(f);
    }
    let _ = writeln!(rec.events.lock().unwrap(), "{v}");
}

fn spawn_ffmpeg(dir: &Path, w: usize, h: usize, fps: f64) -> Result<(Child, ChildStdin)> {
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "bgra"])
        .args(["-s", &format!("{w}x{h}"), "-r", &format!("{fps}")])
        .args(["-i", "-"])
        .args(["-c:v", "h264_videotoolbox", "-b:v", "40M", "-pix_fmt", "yuv420p"])
        .args(["-movflags", "frag_keyframe+empty_moov"])
        .arg(dir.join("video.mp4"))
        .stdin(Stdio::piped())
        // Ctrl-C in the terminal must not kill the encoder before it has the last frames.
        .process_group(0)
        .spawn()
        .context("starting ffmpeg (brew install ffmpeg)")?;
    let stdin = child.stdin.take().context("ffmpeg stdin")?;
    Ok((child, stdin))
}

/// One processed camera frame (BGRA, tightly packed) and what the tracker found in it.
pub fn frame(t: Instant, seq: u64, w: usize, h: usize, bgra: &[u8], info: Value) {
    let Some(rec) = REC.get() else { return };
    {
        let mut size = rec.size.lock().unwrap();
        if size.is_none() {
            match spawn_ffmpeg(&rec.dir, w, h, rec.fps) {
                Ok((mut child, mut stdin)) => {
                    // A writer thread, so encoding never stalls tracking for long.
                    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(16);
                    std::thread::Builder::new()
                        .name("teaser-video".into())
                        .spawn(move || {
                            for f in rx {
                                if stdin.write_all(&f).is_err() {
                                    eprintln!("teaser: ffmpeg stopped taking frames");
                                    break;
                                }
                            }
                            drop(stdin);
                            let _ = child.wait();
                        })
                        .expect("teaser video thread");
                    *rec.video.lock().unwrap() = Some(tx);
                }
                Err(e) => eprintln!("teaser: no video: {e:#}"),
            }
            *size = Some((w, h));
        } else if *size != Some((w, h)) {
            return; // A size change mid-take would break the raw stream.
        }
    }
    let Some(tx) = rec.video.lock().unwrap().clone() else { return };
    if tx.send(bgra.to_vec()).is_err() {
        return;
    }
    let mut v = json!({"t": r3(secs(rec, t)), "seq": seq});
    if let (Some(o), Value::Object(f)) = (v.as_object_mut(), info) {
        o.extend(f);
    }
    let _ = writeln!(rec.frames.lock().unwrap(), "{v}");
}

/// Microphone samples (mono) that ended at `t_end`.
pub fn audio(t_end: Instant, rate: usize, mono: &[f32]) {
    let Some(rec) = REC.get() else { return };
    let mut a = rec.audio.lock().unwrap();
    if a.is_none() {
        let first = t_end - std::time::Duration::from_secs_f64(mono.len() as f64 / rate as f64);
        let meta = json!({"rate": rate, "channels": 1, "format": "f32le", "t0": r3(secs(rec, first))});
        let _ = std::fs::write(rec.dir.join("audio.json"), meta.to_string());
        match File::create(rec.dir.join("audio.f32")) {
            Ok(f) => *a = Some(f),
            Err(e) => {
                eprintln!("teaser: no audio: {e}");
                return;
            }
        }
    }
    if let Some(f) = a.as_mut() {
        let bytes: Vec<u8> = mono.iter().flat_map(|s| s.to_le_bytes()).collect();
        let _ = f.write_all(&bytes);
    }
}
