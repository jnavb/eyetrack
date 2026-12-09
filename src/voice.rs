//! Voice activity: microphone → 16 kHz mono → Silero VAD v5 → utterances.
//!
//! Emits `Start` once speech has lasted long enough to be real (its onset time is when it began,
//! not when it was confirmed) and `End` with the utterance's audio, padded with a little audio
//! before and after, ready for speech-to-text. Knows nothing about gaze or panes.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::TensorRef;

pub const RATE: usize = 16_000;
/// Silero VAD v5 at 16 kHz: 512 new samples per call, plus the previous call's last 64.
const CHUNK: usize = 512;
const CONTEXT: usize = 64;
pub const VAD_FILE: &str = "silero_vad.onnx";

#[derive(Debug)]
pub enum VoiceEvent {
    /// Every 32 ms chunk: when it started, its speech probability and RMS level (full scale 1).
    Level { t: Instant, prob: f32, rms: f32 },
    /// Speech confirmed; `onset` is when it began.
    Start { onset: Instant },
    /// Speech ended. `audio`: 16 kHz mono, from a little before `onset` to a little after the
    /// last speech.
    End {
        onset: Instant,
        end: Instant,
        audio: Vec<f32>,
    },
}

// ---------------------------------------------------------------------------------------------
// Resampling.

/// Streaming windowed-sinc resampler (Blackman window, 32 taps per output sample), any ratio.
pub struct Resampler {
    step: f64,
    cutoff: f64,
    buf: Vec<f32>,
    /// Position of the next output sample in `buf` (input samples).
    pos: f64,
}

const HALF_TAPS: usize = 16;

impl Resampler {
    pub fn new(rate_in: usize, rate_out: usize) -> Resampler {
        let step = rate_in as f64 / rate_out as f64;
        // Anti-aliasing: cut a little below the lower Nyquist frequency.
        let cutoff = (1.0 / step).min(1.0) * 0.92;
        Resampler {
            step,
            cutoff,
            buf: vec![0.0; HALF_TAPS],
            pos: HALF_TAPS as f64,
        }
    }

    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buf.extend_from_slice(input);
        let pi = std::f64::consts::PI;
        while self.pos + (HALF_TAPS as f64) < self.buf.len() as f64 {
            let base = self.pos.floor() as isize;
            let frac = self.pos - base as f64;
            let mut acc = 0.0;
            for k in -(HALF_TAPS as isize) + 1..=HALF_TAPS as isize {
                let x = k as f64 - frac;
                let s = if x.abs() < 1e-9 {
                    1.0
                } else {
                    (pi * self.cutoff * x).sin() / (pi * self.cutoff * x)
                };
                let w = 0.42
                    + 0.5 * (pi * x / HALF_TAPS as f64).cos()
                    + 0.08 * (2.0 * pi * x / HALF_TAPS as f64).cos();
                acc += self.buf[(base + k) as usize] as f64 * s * w.max(0.0);
            }
            out.push((acc * self.cutoff) as f32);
            self.pos += self.step;
        }
        // Drop consumed input, keeping the filter's history.
        let keep_from = (self.pos.floor() as usize).saturating_sub(HALF_TAPS);
        self.buf.drain(..keep_from);
        self.pos -= keep_from as f64;
    }
}

// ---------------------------------------------------------------------------------------------
// Silero VAD.

pub struct Vad {
    session: Session,
    state: Vec<f32>,
    input: Vec<f32>,
}

impl Vad {
    pub fn new(env: &Environment, models: &Path) -> Result<Vad> {
        let path = models.join(VAD_FILE);
        if !path.exists() {
            bail!("{} missing: run scripts/get-vad.sh", path.display());
        }
        let e = |e: ort::Error<_>| anyhow!("{e}");
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(e)?
            .with_intra_threads(1)
            .map_err(e)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(e)?
            .commit_from_file(&path)
            .with_context(|| format!("loading {}", path.display()))?;
        Ok(Vad {
            session,
            state: vec![0.0; 2 * 128],
            input: vec![0.0; CONTEXT + CHUNK],
        })
    }

    /// Speech probability of the next 512 samples (32 ms).
    pub fn prob(&mut self, chunk: &[f32]) -> Result<f32> {
        debug_assert_eq!(chunk.len(), CHUNK);
        // Keep the last 64 samples of the previous call as context.
        self.input.copy_within(CHUNK.., 0);
        self.input[CONTEXT..].copy_from_slice(chunk);
        let sr = [RATE as i64];
        let out = self.session.run(ort::inputs![
            "input" => TensorRef::from_array_view(([1usize, CONTEXT + CHUNK], &*self.input))?,
            "state" => TensorRef::from_array_view(([2usize, 1, 128], &*self.state))?,
            "sr" => TensorRef::from_array_view((Vec::<usize>::new(), &sr[..]))?
        ])?;
        let (_, p) = out["output"].try_extract_tensor::<f32>()?;
        let p = p[0];
        let (_, s) = out["stateN"].try_extract_tensor::<f32>()?;
        self.state.copy_from_slice(s);
        Ok(p)
    }
}

// ---------------------------------------------------------------------------------------------
// Utterance segmentation.

#[derive(Clone, Copy, Debug)]
pub struct SegmenterParams {
    /// Probability that starts (or continues) speech.
    pub on: f32,
    /// Probability below which speech counts as paused (hysteresis).
    pub off: f32,
    /// Speech shorter than this is ignored (clicks, coughs, a single word to someone else).
    pub min_speech: Duration,
    /// A pause this long ends the utterance (dictation has natural mid-sentence pauses).
    pub min_silence: Duration,
    /// Audio kept before the onset and after the last speech.
    pub pad: Duration,
    /// Utterances are cut at this length.
    pub max_speech: Duration,
}

impl Default for SegmenterParams {
    fn default() -> SegmenterParams {
        SegmenterParams {
            on: 0.5,
            off: 0.35,
            min_speech: Duration::from_millis(250),
            min_silence: Duration::from_millis(700),
            pad: Duration::from_millis(300),
            max_speech: Duration::from_secs(30),
        }
    }
}

#[derive(Debug, PartialEq)]
enum SegState {
    Silence,
    /// Possibly speech since `onset`, `speech` of it voiced so far.
    Maybe {
        onset: Instant,
        speech: Duration,
    },
    Speech {
        onset: Instant,
        silence: Duration,
    },
}

/// Turns per-chunk speech probabilities (and the chunks' audio) into utterances.
pub struct Segmenter {
    pub params: SegmenterParams,
    state: SegState,
    /// Recent audio, for the padding before an onset.
    preroll: VecDeque<f32>,
    audio: Vec<f32>,
}

impl Segmenter {
    pub fn new(params: SegmenterParams) -> Segmenter {
        Segmenter {
            params,
            state: SegState::Silence,
            preroll: VecDeque::new(),
            audio: Vec::new(),
        }
    }

    /// One chunk starting at `t`, with its speech probability.
    pub fn feed(&mut self, t: Instant, chunk: &[f32], prob: f32) -> Option<VoiceEvent> {
        let p = self.params;
        let dt = Duration::from_secs_f64(chunk.len() as f64 / RATE as f64);
        let pad_samples = (p.pad.as_secs_f64() * RATE as f64) as usize;
        match self.state {
            SegState::Silence => {
                if prob >= p.on {
                    self.audio.clear();
                    self.audio.extend(self.preroll.iter());
                    self.audio.extend_from_slice(chunk);
                    self.state = SegState::Maybe {
                        onset: t,
                        speech: dt,
                    };
                }
            }
            SegState::Maybe { onset, speech } => {
                self.audio.extend_from_slice(chunk);
                if prob < p.off {
                    self.state = SegState::Silence;
                } else {
                    let speech = speech + dt;
                    if speech >= p.min_speech {
                        self.state = SegState::Speech {
                            onset,
                            silence: Duration::ZERO,
                        };
                        self.push_preroll(chunk, pad_samples);
                        return Some(VoiceEvent::Start { onset });
                    }
                    self.state = SegState::Maybe { onset, speech };
                }
            }
            SegState::Speech { onset, silence } => {
                self.audio.extend_from_slice(chunk);
                let silence = if prob < p.off {
                    silence + dt
                } else {
                    Duration::ZERO
                };
                let end = t + dt;
                if silence >= p.min_silence || end - onset >= p.max_speech {
                    // Keep `pad` after the last speech.
                    let trailing = (silence.as_secs_f64() * RATE as f64) as usize;
                    let cut = trailing.saturating_sub(pad_samples).min(self.audio.len());
                    self.audio.truncate(self.audio.len() - cut);
                    self.state = SegState::Silence;
                    self.push_preroll(chunk, pad_samples);
                    return Some(VoiceEvent::End {
                        onset,
                        end: end - silence,
                        audio: std::mem::take(&mut self.audio),
                    });
                }
                self.state = SegState::Speech { onset, silence };
            }
        }
        self.push_preroll(chunk, pad_samples);
        None
    }

    fn push_preroll(&mut self, chunk: &[f32], keep: usize) {
        self.preroll.extend(chunk);
        while self.preroll.len() > keep {
            self.preroll.pop_front();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The voice thread.

/// Start listening on the default microphone. Events go to `tx`; the thread ends when `tx`'s
/// receiver is dropped. `debug` prints the peak speech probability every 2 s.
pub fn spawn(
    env: &Environment,
    models: &Path,
    tx: mpsc::Sender<VoiceEvent>,
    debug: bool,
) -> Result<std::thread::JoinHandle<Result<()>>> {
    let models = models.to_path_buf();
    let env = env.clone();
    // Open the device here so a missing microphone is reported at once.
    let device = cpal::default_host()
        .default_input_device()
        .context("no microphone")?;
    let name = device.name().unwrap_or_default();
    let config = device.default_input_config()?;
    println!(
        "microphone: {name} ({} Hz, {} ch)",
        config.sample_rate().0,
        config.channels()
    );
    Ok(std::thread::Builder::new()
        .name("voice".into())
        .spawn(move || run(&env, &models, device, config, tx, debug))?)
}

fn run(
    env: &Environment,
    models: &Path,
    device: cpal::Device,
    config: cpal::SupportedStreamConfig,
    tx: mpsc::Sender<VoiceEvent>,
    debug: bool,
) -> Result<()> {
    let mut vad = Vad::new(env, models)?;
    let channels = config.channels() as usize;
    let rate = config.sample_rate().0 as usize;
    let (atx, arx) = mpsc::channel::<(Instant, Vec<f32>)>();
    let err = |e| eprintln!("microphone: {e}");
    let stream_config: cpal::StreamConfig = config.clone().into();
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &stream_config,
            move |data: &[f32], _| {
                let mono = data
                    .chunks(channels)
                    .map(|f| f.iter().sum::<f32>() / channels as f32)
                    .collect();
                let _ = atx.send((Instant::now(), mono));
            },
            err,
            None,
        )?,
        cpal::SampleFormat::I16 => device.build_input_stream(
            &stream_config,
            move |data: &[i16], _| {
                let mono = data
                    .chunks(channels)
                    .map(|f| f.iter().map(|&s| s as f32 / 32768.0).sum::<f32>() / channels as f32)
                    .collect();
                let _ = atx.send((Instant::now(), mono));
            },
            err,
            None,
        )?,
        f => bail!("unsupported microphone sample format {f:?}"),
    };
    stream.play()?;

    let mut resampler = Resampler::new(rate, RATE);
    let mut segmenter = Segmenter::new(SegmenterParams::default());
    let mut pending: Vec<f32> = Vec::new();
    let (mut peak, mut peak_at, mut level) = (0.0f32, Instant::now(), 0.0f32);
    loop {
        let Ok((t_end, mono)) = arx.recv_timeout(Duration::from_secs(2)) else {
            eprintln!("microphone: no audio for 2 s");
            continue;
        };
        crate::teaser::audio(t_end, rate, &mono);
        resampler.push(&mono, &mut pending);
        // `pending` ends at about `t_end`: time its chunks backwards from there.
        let mut start = 0;
        while pending.len() - start >= CHUNK {
            let behind = (pending.len() - start) as f64 / RATE as f64;
            let t = t_end - Duration::from_secs_f64(behind);
            let chunk = &pending[start..start + CHUNK];
            let prob = vad.prob(chunk)?;
            let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / CHUNK as f32).sqrt();
            level = level.max(rms);
            if tx.send(VoiceEvent::Level { t, prob, rms }).is_err() {
                return Ok(());
            }
            peak = peak.max(prob);
            if let Some(ev) = segmenter.feed(t, chunk, prob)
                && tx.send(ev).is_err()
            {
                return Ok(());
            }
            start += CHUNK;
        }
        pending.drain(..start);
        if debug && peak_at.elapsed() >= Duration::from_secs(2) {
            eprintln!(
                "[debug] voice: peak speech probability {peak:.2}, loudest 32 ms {:.0} dBFS",
                20.0 * level.max(1e-9).log10()
            );
            (peak, peak_at, level) = (0.0, Instant::now(), 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_keeps_a_tone_and_its_length() {
        for rate in [48_000usize, 44_100, 24_000, 16_000] {
            let mut r = Resampler::new(rate, RATE);
            let mut out = Vec::new();
            let f = 440.0;
            let input: Vec<f32> = (0..rate)
                .map(|i| (2.0 * std::f64::consts::PI * f * i as f64 / rate as f64).sin() as f32)
                .collect();
            for block in input.chunks(480) {
                r.push(block, &mut out);
            }
            assert!(
                (out.len() as i64 - RATE as i64).abs() < 40,
                "{rate}: {} samples",
                out.len()
            );
            // The tone passes at full level.
            let rms = (out[1000..15_000]
                .iter()
                .map(|y| (*y as f64).powi(2))
                .sum::<f64>()
                / 14_000.0)
                .sqrt();
            assert!(
                (rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
                "{rate}: rms {rms:.3}"
            );
        }
    }

    #[test]
    fn resampler_removes_frequencies_above_nyquist() {
        let rate = 48_000;
        let mut r = Resampler::new(rate, RATE);
        let mut out = Vec::new();
        // 12 kHz cannot be represented at 16 kHz: it must be filtered, not folded to 4 kHz.
        let input: Vec<f32> = (0..rate)
            .map(|i| (2.0 * std::f64::consts::PI * 12_000.0 * i as f64 / rate as f64).sin() as f32)
            .collect();
        r.push(&input, &mut out);
        let rms = (out[1000..15_000]
            .iter()
            .map(|y| (*y as f64).powi(2))
            .sum::<f64>()
            / 14_000.0)
            .sqrt();
        assert!(rms < 0.01, "aliasing: rms {rms:.3}");
    }

    #[test]
    fn segmenter_needs_enough_speech_and_ends_after_a_pause() {
        let t0 = Instant::now();
        let mut s = Segmenter::new(SegmenterParams::default());
        let chunk = vec![0.1f32; CHUNK];
        let dt = Duration::from_secs_f64(CHUNK as f64 / RATE as f64);
        let mut events = Vec::new();
        let mut t = t0;
        let mut feed = |probs: &[f32], s: &mut Segmenter, events: &mut Vec<VoiceEvent>| {
            for &p in probs {
                if let Some(e) = s.feed(t, &chunk, p) {
                    events.push(e);
                }
                t += dt;
            }
        };
        // A 3-chunk click (96 ms): ignored.
        feed(&[0.0; 10], &mut s, &mut events);
        feed(&[0.9; 3], &mut s, &mut events);
        feed(&[0.0; 10], &mut s, &mut events);
        assert!(events.is_empty());
        // Speech with a short pause inside, then a long pause.
        feed(&[0.9; 20], &mut s, &mut events);
        feed(&[0.1; 10], &mut s, &mut events); // 320 ms pause: still one utterance
        feed(&[0.9; 20], &mut s, &mut events);
        feed(&[0.0; 30], &mut s, &mut events);
        assert_eq!(events.len(), 2, "{events:?}");
        let onset = match events[0] {
            VoiceEvent::Start { onset } => onset,
            _ => panic!(),
        };
        assert_eq!(
            onset,
            t0 + dt * 23,
            "onset is when speech began, not when it was confirmed"
        );
        match &events[1] {
            VoiceEvent::End {
                onset: o,
                end,
                audio,
            } => {
                assert_eq!(*o, onset);
                assert_eq!(*end, t0 + dt * (23 + 50));
                // 50 speech chunks + 300 ms before + 300 ms after.
                let expect = 50 * CHUNK + 2 * 4800;
                assert!(
                    (audio.len() as i64 - expect as i64).abs() <= CHUNK as i64,
                    "{} vs {expect}",
                    audio.len()
                );
            }
            e => panic!("{e:?}"),
        }
    }
}

#[cfg(test)]
pub(crate) mod model_tests {
    use super::*;

    /// 16 kHz mono float samples of `text` spoken by macOS `say`.
    pub fn say(text: &str) -> Vec<f32> {
        say_as(None, text)
    }

    /// The same, with a given macOS voice (`say -v '?'` lists them).
    pub fn say_as(voice: Option<&str>, text: &str) -> Vec<f32> {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("eyetrack-say-{}-{n}.wav", std::process::id()));
        let mut cmd = std::process::Command::new("say");
        if let Some(v) = voice {
            cmd.args(["-v", v]);
        }
        let ok = cmd
            .args([
                "-o",
                path.to_str().unwrap(),
                "--data-format=LEF32@16000",
                text,
            ])
            .status()
            .unwrap()
            .success();
        assert!(ok, "say failed");
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let data = bytes
            .windows(4)
            .position(|w| w == b"data")
            .expect("data chunk")
            + 8;
        bytes[data..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    #[test]
    #[ignore = "needs models/silero_vad.onnx and macOS say"]
    fn vad_finds_spoken_sentences() {
        let env = ort::init().with_name("test").build().unwrap();
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        let mut vad = Vad::new(&env, &models).unwrap();
        let mut seg = Segmenter::new(SegmenterParams::default());
        let silence = vec![0.0f32; RATE];
        let speech = say("Open the second terminal and run the tests, please.");
        let mut audio = silence.clone();
        audio.extend(&speech);
        audio.extend(&silence);
        audio.extend(&silence);
        let t0 = Instant::now();
        let mut events = Vec::new();
        for (i, chunk) in audio.chunks_exact(CHUNK).enumerate() {
            let p = vad.prob(chunk).unwrap();
            let t = t0 + Duration::from_secs_f64((i * CHUNK) as f64 / RATE as f64);
            if let Some(e) = seg.feed(t, chunk, p) {
                events.push(e);
            }
        }
        let summary: Vec<String> = events
            .iter()
            .map(|e| match e {
                VoiceEvent::Start { onset } => format!("start {:.2}s", (*onset - t0).as_secs_f64()),
                VoiceEvent::End { onset, end, audio } => format!(
                    "end {:.2}s (from {:.2}s, {:.2}s audio)",
                    (*end - t0).as_secs_f64(),
                    (*onset - t0).as_secs_f64(),
                    audio.len() as f64 / RATE as f64
                ),
                VoiceEvent::Level { .. } => unreachable!("the segmenter emits no levels"),
            })
            .collect();
        println!(
            "speech {:.2}s long: {summary:?}",
            speech.len() as f64 / RATE as f64
        );
        assert_eq!(events.len(), 2, "{summary:?}");
        if let VoiceEvent::Start { onset } = events[0] {
            let at = (onset - t0).as_secs_f64();
            assert!(
                (0.9..1.3).contains(&at),
                "onset {at:.2}s, speech starts at 1.0s"
            );
        }
    }
}
