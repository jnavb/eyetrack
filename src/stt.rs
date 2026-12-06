//! Speech to text with NVIDIA Parakeet TDT 0.6B v3 (int8 ONNX, CPU): 25 European languages,
//! detected automatically, with punctuation and capitals. `scripts/get-stt.sh` downloads it.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use ort::environment::Environment;
use parakeet_rs::{ExecutionConfig, ParakeetTDT, Transcriber};

use crate::voice::RATE;

pub const MODEL_DIR: &str = "parakeet-tdt-0.6b-v3";

pub struct Stt {
    model: ParakeetTDT,
}

impl Stt {
    pub fn new(env: &Environment, models: &Path) -> Result<Stt> {
        let dir = models.join(MODEL_DIR);
        let t = Instant::now();
        let config = ExecutionConfig::new()
            .with_intra_threads(4)
            .with_environment(env.clone());
        let model = ParakeetTDT::from_pretrained(&dir, Some(config))
            .with_context(|| format!("loading {} (run scripts/get-stt.sh)", dir.display()))?;
        println!(
            "speech-to-text loaded in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        Ok(Stt { model })
    }

    /// Text of 16 kHz mono audio.
    pub fn transcribe(&mut self, audio: &[f32]) -> Result<String> {
        let r = self
            .model
            .transcribe_samples(audio.to_vec(), RATE as u32, 1, None)
            .context("transcribing")?;
        Ok(r.text.trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the downloaded model and macOS `say`"]
    fn transcribes_a_spoken_sentence() {
        let audio = crate::voice::model_tests::say("Run the tests again and show me what failed.");
        let env = ort::init().with_name("test").build().unwrap();
        let mut stt = Stt::new(&env, Path::new("models")).unwrap();
        let t = Instant::now();
        let text = stt.transcribe(&audio).unwrap();
        println!(
            "{:.1} s of audio in {:.0} ms: {text:?}",
            audio.len() as f64 / RATE as f64,
            t.elapsed().as_secs_f64() * 1000.0
        );
        let words = text.to_lowercase();
        assert!(
            words.contains("tests") && words.contains("failed"),
            "{text}"
        );
    }
}
