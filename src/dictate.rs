//! Dictation: after an utterance aimed at a pane ends, check that it is the user's voice, turn it
//! into text and type it into the pane. Runs on its own thread so the gaze overlay never waits.
//!
//! Rules (hands-free, nothing runs by accident):
//! - Text is pasted, never followed by Enter.
//! - Saying just "send" (or "send it", "submit") presses Enter, but only in an agent's pane
//!   (Claude Code and the like); in a shell, Enter is never pressed for you.
//! - Consecutive utterances into the same pane are joined with a space.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, Instant};

use anyhow::Result;
use ort::environment::Environment;

use crate::rex;
use crate::speaker::{self, Speaker, VoicePrint};
use crate::stt::Stt;
use crate::voice::RATE;

pub struct Job {
    pub session_id: String,
    pub block_id: String,
    pub audio: Vec<f32>,
    /// When the speech began (for log times).
    pub onset: Instant,
    /// How long the speech lasted (the audio has some padding around it).
    pub speech: Duration,
    /// Lip activity over the whole utterance (None if the face was not seen).
    pub lips: Option<f64>,
}

/// Below this much speech, a voice embedding is unreliable: own short words ("hello", "send")
/// scored 0.27–0.50 against a print that long sentences match at 0.64–0.88.
const SHORT_SPEECH: Duration = Duration::from_millis(2000);
/// For short speech with clearly moving lips, this lower similarity is enough (other voices
/// score about 0.0–0.05).
const SHORT_FLOOR: f32 = 0.15;
/// Lip activity that counts as clearly speaking (as `focus::LIPS_SURE`).
const LIPS_CLEAR: f64 = 0.004;

/// Whether an utterance is the user's, from its similarity to the voice print, its length and
/// the lip movement seen during it.
pub fn accept(score: f32, threshold: f32, speech: Duration, lips: Option<f64>) -> bool {
    score >= threshold
        || (speech < SHORT_SPEECH && lips.is_some_and(|l| l >= LIPS_CLEAR) && score >= SHORT_FLOOR)
}

/// Programs whose pane counts as an agent's: a spoken "send" may submit there.
const AGENTS: &[&str] = &[
    "claude",
    "codex",
    "gemini",
    "aider",
    "opencode",
    "amp",
    "goose",
    "cursor-agent",
    "crush",
];

/// Utterances that mean "press Enter" (after lower-casing and dropping punctuation).
/// "sent" too: Parakeet often hears a lone "send" as "Sent."
const SEND_WORDS: &[&str] = &[
    "send",
    "sent",
    "send it",
    "sent it",
    "send that",
    "send now",
    "submit",
    "submit it",
];

/// A following utterance within this time continues the same text (joined with a space).
const CONTINUE_WITHIN: Duration = Duration::from_secs(120);

#[derive(Debug, PartialEq)]
pub enum Action {
    Paste(String),
    Enter,
    /// "send" in a pane that is not an agent's: refused.
    RefuseEnter,
    Nothing,
}

/// What to do with a transcript in a pane running `program`; `continues` if the last text typed
/// into this pane was recent and not yet sent.
pub fn action(text: &str, program: &str, continues: bool) -> Action {
    let words: String = text
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let words = words.split_whitespace().collect::<Vec<_>>().join(" ");
    if words.is_empty() {
        return Action::Nothing;
    }
    if SEND_WORDS.contains(&words.as_str()) {
        return if AGENTS.contains(&program) {
            Action::Enter
        } else {
            Action::RefuseEnter
        };
    }
    Action::Paste(if continues {
        format!(" {text}")
    } else {
        text.to_string()
    })
}

pub fn voiceprint_path(runs: &Path) -> PathBuf {
    runs.join(speaker::VOICEPRINT_FILE)
}

pub fn thread(
    env: Environment,
    models: PathBuf,
    runs: PathBuf,
    jobs: Receiver<Job>,
    started: Instant,
    ready: Sender<Result<()>>,
) {
    let init = || -> Result<(Stt, Speaker, Option<VoicePrint>)> {
        let stt = Stt::new(&env, &models)?;
        let spk = Speaker::new(&env, &models)?;
        let path = voiceprint_path(&runs);
        let print = if path.exists() {
            Some(VoicePrint::load(&path)?)
        } else {
            None
        };
        Ok((stt, spk, print))
    };
    let (mut stt, mut spk, print) = match init() {
        Ok(x) => {
            let _ = ready.send(Ok(()));
            x
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    if print.is_none() {
        println!("no voice print yet (run --enroll-voice): any voice aimed at a pane is typed");
    }
    // Last text typed per pane, to join follow-ups.
    let mut last: Option<(String, Instant)> = None;
    for job in jobs {
        let at = job.onset.saturating_duration_since(started).as_secs_f64();
        let secs = job.audio.len() as f64 / RATE as f64;
        if let Some(p) = &print {
            match spk.embed(&job.audio) {
                Ok(e) => {
                    let score = p.score(&e);
                    if !accept(score, p.threshold, job.speech, job.lips) {
                        crate::teaser::event(Instant::now(), "voice", serde_json::json!({"score": score, "yours": false}));
                        println!(
                            "[{at:.1}s] ✗ not your voice ({score:.2} < {:.2}): nothing typed",
                            p.threshold
                        );
                        continue;
                    }
                    crate::teaser::event(Instant::now(), "voice", serde_json::json!({"score": score, "yours": true}));
                    println!("[{at:.1}s] voice: yours ({score:.2})");
                }
                Err(e) => {
                    println!("[{at:.1}s] ✗ voice check: {e:#}: nothing typed");
                    continue;
                }
            }
        }
        let t = Instant::now();
        let text = match stt.transcribe(&job.audio) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("speech-to-text failed: {e:#}");
                continue;
            }
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let program = rex::foreground(&job.session_id, &job.block_id).unwrap_or_default();
        let continues = last
            .as_ref()
            .is_some_and(|(b, when)| *b == job.block_id && when.elapsed() < CONTINUE_WITHIN);
        let short = &job.block_id[job.block_id.len().saturating_sub(6)..];
        let result = match action(&text, &program, continues) {
            Action::Paste(s) => {
                crate::teaser::event(Instant::now(), "typed", serde_json::json!({"text": s, "block": job.block_id, "onset_ago": job.onset.elapsed().as_secs_f64()}));
                println!("[{at:.1}s] ✎ {short} ({program}): {text:?} · {secs:.1} s in {ms:.0} ms");
                last = Some((job.block_id.clone(), Instant::now()));
                rex::paste(&job.session_id, &job.block_id, &s)
            }
            Action::Enter => {
                crate::teaser::event(Instant::now(), "enter", serde_json::json!({"block": job.block_id}));
                println!("[{at:.1}s] ⏎ {short} ({program}): sent");
                last = None;
                rex::press_enter(&job.session_id, &job.block_id)
            }
            Action::RefuseEnter => {
                println!(
                    "[{at:.1}s] \"{text}\" in {short} ({program}): Enter is pressed only in agent panes"
                );
                Ok(())
            }
            Action::Nothing => Ok(()),
        };
        if let Err(e) = result {
            eprintln!("typing into {short} failed: {e:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_rules() {
        assert_eq!(action("Send.", "claude", false), Action::Enter);
        assert_eq!(action("Send it!", "codex", true), Action::Enter);
        assert_eq!(action("send", "fish", false), Action::RefuseEnter);
        assert_eq!(
            action("Please send the report.", "claude", false),
            Action::Paste("Please send the report.".into())
        );
        assert_eq!(
            action("And the tests.", "fish", true),
            Action::Paste(" And the tests.".into())
        );
        assert_eq!(action(" . ", "claude", false), Action::Nothing);
        assert_eq!(action("Sent.", "claude", false), Action::Enter);
    }

    #[test]
    fn short_speech_needs_moving_lips() {
        let short = Duration::from_millis(700);
        let long = Duration::from_secs(3);
        assert!(accept(0.64, 0.38, long, None));
        assert!(!accept(0.30, 0.38, long, Some(0.04)));
        assert!(accept(0.27, 0.38, short, Some(0.036)));
        assert!(
            !accept(0.27, 0.38, short, Some(0.001)),
            "lips still: a video"
        );
        assert!(!accept(0.27, 0.38, short, None));
        assert!(
            !accept(0.03, 0.38, short, Some(0.04)),
            "another voice while you chew"
        );
    }
}
