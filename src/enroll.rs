//! `--enroll-voice`: record the user's voice print for speaker verification (about a minute).
//! The user reads sentences aloud; then the computer speaks a few with other voices through the
//! speakers (as a video or a colleague would sound) while the user stays silent. The voice print
//! is the mean of the user's utterance embeddings; the acceptance threshold sits between the
//! user's lowest (leave-one-out) score and the other voices' highest.

use std::path::Path;
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::dictate;
use crate::speaker::{Speaker, VoicePrint, cosine};
use crate::voice::{self, RATE, VoiceEvent};

const SENTENCES: &[&str] = &[
    "Run the tests again and show me which ones failed.",
    "Open the configuration file and change the port to eight thousand.",
    "What does this function return when the list is empty?",
    "Let's split this module in two before we add the new feature.",
    "Check the build logs and summarise the errors for me, please.",
    "Rename this variable and update every place that uses it.",
];

const OTHERS: &[(&str, &str)] = &[
    (
        "Daniel",
        "The deployment finished, but two health checks are still failing.",
    ),
    (
        "Samantha",
        "Please summarise the last three commits and list the files.",
    ),
    (
        "Fred",
        "I think we should refactor the parser before the release.",
    ),
];

/// Speech of at least `min` seconds, gathered from consecutive utterances, within `timeout`.
fn utterance(rx: &Receiver<VoiceEvent>, min: f64, timeout: Duration) -> Option<Vec<f32>> {
    let until = Instant::now() + timeout;
    let mut audio = Vec::new();
    while Instant::now() < until {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(VoiceEvent::End { audio: a, .. }) => {
                audio.extend(a);
                if audio.len() as f64 >= min * RATE as f64 {
                    return Some(audio);
                }
            }
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
        }
    }
    (!audio.is_empty()).then_some(audio)
}

fn drain(rx: &Receiver<VoiceEvent>) {
    while rx.try_recv().is_ok() {}
}

pub fn run(models: &Path, runs: &Path) -> Result<()> {
    let env = ort::init().with_name("eyetrack").build()?;
    let mut spk = Speaker::new(&env, models)?;
    let (tx, rx) = mpsc::channel();
    let _voice = voice::spawn(&env, models, tx, false)?;
    println!("voice enrolment: read each sentence aloud in your normal voice, as when dictating.");
    std::thread::sleep(Duration::from_secs(2));
    drain(&rx);

    let mut mine = Vec::new();
    for (i, s) in SENTENCES.iter().enumerate() {
        println!("\n[{}/{}] Read aloud:  {s}", i + 1, SENTENCES.len());
        match utterance(&rx, 1.5, Duration::from_secs(15)) {
            Some(a) => {
                println!("  got {:.1} s", a.len() as f64 / RATE as f64);
                mine.push(spk.embed(&a)?);
            }
            None => println!("  heard nothing, skipping"),
        }
        std::thread::sleep(Duration::from_millis(400));
        drain(&rx);
    }
    if mine.len() < 4 {
        bail!("only {} sentences heard: try again", mine.len());
    }

    println!(
        "\nNow stay silent: the computer speaks {} sentences.",
        OTHERS.len()
    );
    std::thread::sleep(Duration::from_secs(2));
    drain(&rx);
    let mut others = Vec::new();
    for (v, s) in OTHERS {
        let mut say = Command::new("say")
            .args(["-v", v, s])
            .spawn()
            .context("say")?;
        let heard = utterance(&rx, 1.5, Duration::from_secs(10));
        say.wait()?;
        std::thread::sleep(Duration::from_millis(1000));
        drain(&rx);
        match heard {
            Some(a) => others.push((v, spk.embed(&a)?)),
            None => println!("  ({v}: not heard by the microphone)"),
        }
    }

    // Each of your sentences against a print made of the others.
    let loo: Vec<f32> = (0..mine.len())
        .map(|i| {
            let rest: Vec<Vec<f32>> = (0..mine.len())
                .filter(|&j| j != i)
                .map(|j| mine[j].clone())
                .collect();
            cosine(&VoicePrint::from_embeddings(&rest, 0.0).embedding, &mine[i])
        })
        .collect();
    let print = VoicePrint::from_embeddings(&mine, 0.0);
    let other_scores: Vec<(&str, f32)> =
        others.iter().map(|(v, e)| (**v, print.score(e))).collect();
    let low_self = loo.iter().copied().fold(f32::INFINITY, f32::min);
    let high_other = other_scores.iter().map(|x| x.1).fold(0.1f32, f32::max);
    println!(
        "\nyour sentences vs the rest of your voice: {}",
        loo.iter()
            .map(|x| format!("{x:.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    for (v, s) in &other_scores {
        println!("other voice {v}: {s:.2}");
    }
    if low_self <= high_other {
        bail!(
            "your voice and the other voices overlap ({low_self:.2} ≤ {high_other:.2}): try again in a quieter room"
        );
    }
    // Nearer the other voices: your own dictation varies more than these sentences.
    let threshold = (high_other + 0.4 * (low_self - high_other)).clamp(0.25, 0.6);
    let print = VoicePrint::from_embeddings(&mine, threshold);
    std::fs::create_dir_all(runs)?;
    let path = dictate::voiceprint_path(runs);
    print.save(&path)?;
    println!(
        "threshold {threshold:.2}; voice print saved to {}",
        path.display()
    );
    Ok(())
}
