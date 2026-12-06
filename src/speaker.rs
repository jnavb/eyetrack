//! Speaker verification: is this utterance spoken by the enrolled user? WeSpeaker CAM++ (large-
//! margin fine-tuned on VoxCeleb; CC-BY-4.0) turns Kaldi filterbank features of an utterance
//! into a 512-d voice embedding; the cosine similarity to the user's enrolled voice print
//! decides. `scripts/get-stt.sh` downloads the model.

use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::Tensor;
use realfft::{RealFftPlanner, RealToComplex};

use crate::voice::RATE;

pub const MODEL_FILE: &str = "speaker_campplus_lm.onnx";
/// Enrolled voice print, next to the gaze calibration.
pub const VOICEPRINT_FILE: &str = "voiceprint.json";

const MELS: usize = 80;
const FRAME: usize = 400; // 25 ms
const SHIFT: usize = 160; // 10 ms
const NFFT: usize = 512;

/// Kaldi-compatible log mel filterbank (`compute-fbank-feats` defaults as WeSpeaker uses them:
/// 80 bins, 25/10 ms frames, Povey window, pre-emphasis 0.97, DC removal, no dither, power
/// spectrum, snip edges), on samples in int16 range.
pub struct Fbank {
    window: Vec<f64>,
    /// Per mel bin: first FFT bin and its weights.
    banks: Vec<(usize, Vec<f64>)>,
    fft: Arc<dyn RealToComplex<f64>>,
}

impl Default for Fbank {
    fn default() -> Fbank {
        let window = (0..FRAME)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / (FRAME - 1) as f64).cos()).powf(0.85))
            .collect();
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let (lo, hi) = (mel(20.0), mel(RATE as f64 / 2.0));
        let delta = (hi - lo) / (MELS + 1) as f64;
        let bin_hz = RATE as f64 / NFFT as f64;
        let banks = (0..MELS)
            .map(|m| {
                let (l, c, r) = (
                    lo + m as f64 * delta,
                    lo + (m + 1) as f64 * delta,
                    lo + (m + 2) as f64 * delta,
                );
                let mut first = None;
                let mut w = Vec::new();
                // Kaldi uses the first NFFT/2 bins (not the Nyquist bin).
                for k in 0..NFFT / 2 {
                    let f = mel(k as f64 * bin_hz);
                    let v = if f > l && f < r {
                        if f <= c {
                            (f - l) / (c - l)
                        } else {
                            (r - f) / (r - c)
                        }
                    } else {
                        0.0
                    };
                    if v > 0.0 {
                        first.get_or_insert(k);
                        w.push(v);
                    } else if first.is_some() {
                        break;
                    }
                }
                (first.unwrap_or(0), w)
            })
            .collect();
        Fbank {
            window,
            banks,
            fft: RealFftPlanner::new().plan_fft_forward(NFFT),
        }
    }
}

impl Fbank {
    /// Frames × 80 log energies of samples in [-1, 1].
    pub fn compute(&self, audio: &[f32]) -> Vec<[f32; MELS]> {
        if audio.len() < FRAME {
            return Vec::new();
        }
        let frames = 1 + (audio.len() - FRAME) / SHIFT;
        let mut buf = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        let mut out = Vec::with_capacity(frames);
        for i in 0..frames {
            let x: Vec<f64> = audio[i * SHIFT..i * SHIFT + FRAME]
                .iter()
                .map(|&s| s as f64 * 32768.0)
                .collect();
            let mean = x.iter().sum::<f64>() / FRAME as f64;
            buf.fill(0.0);
            for n in (0..FRAME).rev() {
                let prev = if n > 0 { x[n - 1] - mean } else { x[0] - mean };
                buf[n] = ((x[n] - mean) - 0.97 * prev) * self.window[n];
            }
            self.fft.process(&mut buf, &mut spec).expect("fft sizes");
            let mut row = [0f32; MELS];
            for (m, (first, w)) in self.banks.iter().enumerate() {
                let e: f64 = w
                    .iter()
                    .enumerate()
                    .map(|(j, &wj)| wj * spec[first + j].norm_sqr())
                    .sum();
                row[m] = e.max(f32::EPSILON as f64).ln() as f32;
            }
            out.push(row);
        }
        out
    }
}

pub struct Speaker {
    session: Session,
    fbank: Fbank,
}

/// Shortest audio worth embedding (shorter utterances say little about the voice).
pub const MIN_SECONDS: f64 = 0.5;

impl Speaker {
    pub fn new(env: &Environment, models: &Path) -> Result<Speaker> {
        let path = models.join(MODEL_FILE);
        let e = |e: ort::Error<_>| anyhow!("{e}");
        let session = Session::builder(env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(e)?
            .with_intra_threads(2)
            .map_err(e)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(e)?
            .commit_from_file(&path)
            .with_context(|| format!("loading {} (run scripts/get-stt.sh)", path.display()))?;
        Ok(Speaker {
            session,
            fbank: Fbank::default(),
        })
    }

    /// Unit-length voice embedding of 16 kHz mono audio.
    pub fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        if (audio.len() as f64) < MIN_SECONDS * RATE as f64 {
            bail!("too short to recognise a voice");
        }
        let mut feats = self.fbank.compute(audio);
        // Cepstral mean normalisation over the utterance.
        let n = feats.len() as f32;
        for m in 0..MELS {
            let mean = feats.iter().map(|r| r[m]).sum::<f32>() / n;
            for r in &mut feats {
                r[m] -= mean;
            }
        }
        let flat: Vec<f32> = feats.iter().flatten().copied().collect();
        let input = Tensor::from_array(([1usize, feats.len(), MELS], flat))?;
        let out = self.session.run(ort::inputs!["feats" => input])?;
        let (_, e) = out["embs"].try_extract_tensor::<f32>()?;
        let norm = e.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        Ok(e.iter().map(|x| x / norm).collect())
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The enrolled user's voice: the normalised mean of their utterances' embeddings.
pub struct VoicePrint {
    pub embedding: Vec<f32>,
    /// Similarity at or above which an utterance counts as the user's.
    pub threshold: f32,
}

impl VoicePrint {
    pub fn from_embeddings(embs: &[Vec<f32>], threshold: f32) -> VoicePrint {
        let mut m = vec![0f32; embs[0].len()];
        for e in embs {
            for (a, b) in m.iter_mut().zip(e) {
                *a += b;
            }
        }
        let norm = m.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        VoicePrint {
            embedding: m.iter().map(|x| x / norm).collect(),
            threshold,
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let v = serde_json::json!({
            "model": MODEL_FILE,
            "threshold": self.threshold,
            "embedding": self.embedding,
        });
        std::fs::write(path, serde_json::to_string(&v)?)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<VoicePrint> {
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(path).with_context(|| path.display().to_string())?,
        )?;
        if v["model"] != MODEL_FILE {
            bail!(
                "{} was made with another model: enroll again",
                path.display()
            );
        }
        Ok(VoicePrint {
            embedding: v["embedding"]
                .as_array()
                .context("embedding")?
                .iter()
                .filter_map(|x| x.as_f64().map(|x| x as f32))
                .collect(),
            threshold: v["threshold"].as_f64().context("threshold")? as f32,
        })
    }

    pub fn score(&self, emb: &[f32]) -> f32 {
        cosine(&self.embedding, emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_shape_and_tone_peak() {
        // A 1 kHz tone: the mel bin covering 1 kHz is the loudest.
        let audio: Vec<f32> = (0..RATE)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / RATE as f32).sin())
            .collect();
        let f = Fbank::default().compute(&audio);
        assert_eq!(f.len(), 1 + (RATE - FRAME) / SHIFT);
        let row = f[50];
        let peak = (0..MELS)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap();
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let delta = (mel(8000.0) - mel(20.0)) / 81.0;
        let expect = ((mel(1000.0) - mel(20.0)) / delta - 1.0).round() as usize;
        assert!(
            peak.abs_diff(expect) <= 1,
            "peak bin {peak}, expected about {expect}"
        );
    }

    #[test]
    #[ignore = "needs the downloaded model and macOS `say`"]
    fn same_voice_scores_higher_than_another() {
        use crate::voice::model_tests::say_as;
        let env = ort::init().with_name("test").build().unwrap();
        let mut s = Speaker::new(&env, Path::new("models")).unwrap();
        let lines = [
            "Run the tests again and show me what failed.",
            "Open the configuration file and change the port.",
            "What does this function return when the list is empty?",
        ];
        let mut emb = |v: &str, t: &str| s.embed(&say_as(Some(v), t)).unwrap();
        let a: Vec<_> = lines.iter().map(|t| emb("Samantha", t)).collect();
        let b: Vec<_> = lines.iter().map(|t| emb("Daniel", t)).collect();
        let print = VoicePrint::from_embeddings(&a[..2], 0.5);
        let same = print.score(&a[2]);
        let other: Vec<f32> = b.iter().map(|e| print.score(e)).collect();
        println!("same voice {same:.3}, other voice {other:?}");
        assert!(other.iter().all(|&o| o < same - 0.2), "{same} vs {other:?}");
    }
}
