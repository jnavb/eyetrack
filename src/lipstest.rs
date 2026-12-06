//! `--lips-test`: a guided ~90 s recording to learn how to tell your own speech from other
//! voices. It prompts you to read sentences aloud, to stay silent (still, or moving your mouth)
//! while the computer speaks, and records every face frame's mouth shape and every audio
//! chunk's speech probability and level, labelled by what was asked. Written to
//! `runs/lips-<unix time>.csv` for offline analysis.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command};
use std::sync::mpsc::{self, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

use crate::focus::{self, FaceMsg, MOUTH_PAIRS};
use crate::voice::{self, VoiceEvent};

/// One step of the script: label, instruction, and what the computer says (if anything).
struct Step {
    label: &'static str,
    prompt: &'static str,
    secs: f64,
    say: Option<&'static str>,
}

const fn you(prompt: &'static str) -> Step {
    Step {
        label: "self",
        prompt,
        secs: 6.0,
        say: None,
    }
}

const fn other(label: &'static str, prompt: &'static str, say: &'static str) -> Step {
    Step {
        label,
        prompt,
        secs: 0.0,
        say: Some(say),
    }
}

const STEPS: &[Step] = &[
    Step {
        label: "quiet",
        prompt: "Look at the screen, mouth relaxed, stay silent",
        secs: 6.0,
        say: None,
    },
    you("Read aloud: \"Run the tests again and show me what failed.\""),
    other(
        "other",
        "Stay silent and still: the computer speaks",
        "Open the configuration file and change the port number to eight thousand.",
    ),
    you("Read aloud: \"What does this function return when the list is empty?\""),
    Step {
        label: "mouth",
        prompt: "Stay silent, but chew, smile or mouth words without sound",
        secs: 6.0,
        say: None,
    },
    other(
        "other",
        "Stay silent and still: the computer speaks",
        "Let us commit this change and push it to the feature branch.",
    ),
    you(
        "Read aloud, quietly, as to a colleague next to you: \"Can you check the build logs for me?\"",
    ),
    other(
        "other_moving",
        "Stay silent, but smile, nod or chew while the computer speaks",
        "The deployment finished, but two of the health checks are still failing.",
    ),
    you("Read aloud: \"Rename this variable and update every place that uses it.\""),
    other(
        "other",
        "Stay silent and still: the computer speaks",
        "Please summarise the last three commits and list the files they touched.",
    ),
    you("Read aloud, quietly: \"Okay, send it.\""),
    other(
        "other_moving",
        "Stay silent, but smile, nod or chew while the computer speaks",
        "I think we should split this module in two before adding the new feature.",
    ),
    you(
        "Read aloud, while looking at another part of the screen: \"Show me the open pull requests.\"",
    ),
    Step {
        label: "quiet",
        prompt: "Stay silent, relaxed",
        secs: 5.0,
        say: None,
    },
];

pub fn run(opts: focus::Options, runs: &Path) -> Result<()> {
    let env = ort::init().with_name("eyetrack").build()?;
    let models = opts.models.clone();
    let gaze_env = env.clone();
    let (tx, rx) = mpsc::channel::<FaceMsg>();
    std::thread::Builder::new()
        .name("gaze".into())
        .spawn(move || focus::gaze_thread(&opts, &gaze_env, tx))?;
    let (vtx, vrx) = mpsc::channel::<VoiceEvent>();
    let voice_thread = voice::spawn(&env, &models, vtx, false)?;

    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    std::fs::create_dir_all(runs)?;
    let path = runs.join(format!("lips-{stamp}.csv"));
    let mut out = BufWriter::new(File::create(&path).with_context(|| path.display().to_string())?);
    let names: Vec<String> = MOUTH_PAIRS
        .iter()
        .map(|(a, b)| format!("d{a}_{b}"))
        .collect();
    writeln!(out, "kind,t,label,step,{},prob,rms", names.join(","))?;

    let start = Instant::now();
    let faces = std::cell::Cell::new(0usize);
    // Drain both streams into the CSV until `until` (and, if given, `say` has finished).
    let pump = |until: Instant,
                say: &mut Option<Child>,
                label: &str,
                step_no: usize,
                out: &mut BufWriter<File>|
     -> Result<()> {
        loop {
            loop {
                match rx.try_recv() {
                    Ok(FaceMsg::Mouth { t, shape }) => {
                        faces.set(faces.get() + 1);
                        let v: Vec<String> = shape.iter().map(|x| format!("{x:.5}")).collect();
                        let ts = t.saturating_duration_since(start).as_secs_f64();
                        writeln!(out, "face,{ts:.4},{label},{step_no},{},,", v.join(","))?;
                    }
                    Ok(FaceMsg::Gaze(_)) => {}
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => anyhow::bail!("gaze thread stopped"),
                }
            }
            while let Ok(ev) = vrx.try_recv() {
                if let VoiceEvent::Level { t, prob, rms } = ev {
                    let ts = t.saturating_duration_since(start).as_secs_f64();
                    let blanks = ",".repeat(MOUTH_PAIRS.len() - 1);
                    writeln!(
                        out,
                        "audio,{ts:.4},{label},{step_no},{blanks},{prob:.4},{rms:.6}"
                    )?;
                }
            }
            if voice_thread.is_finished() {
                anyhow::bail!("voice thread stopped");
            }
            let said = match say {
                Some(c) => c.try_wait()?.is_some(),
                None => true,
            };
            if Instant::now() >= until && said {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    };

    println!("lips test: about 90 s. Follow the prompts; each starts after a 2 s countdown.");
    println!("Use speakers (not headphones), as you normally would.");
    pump(
        Instant::now() + Duration::from_secs(4),
        &mut None,
        "none",
        0,
        &mut out,
    )?;
    if faces.get() == 0 {
        println!("(waiting for the camera to see your face…)");
        while faces.get() == 0 {
            pump(
                Instant::now() + Duration::from_millis(200),
                &mut None,
                "none",
                0,
                &mut out,
            )?;
        }
    }
    for (i, step) in STEPS.iter().enumerate() {
        println!();
        println!("[{}/{}] {}", i + 1, STEPS.len(), step.prompt);
        for n in (1..=2).rev() {
            print!("  {n}… ");
            std::io::stdout().flush()?;
            pump(
                Instant::now() + Duration::from_secs(1),
                &mut None,
                "none",
                0,
                &mut out,
            )?;
        }
        println!("now");
        let (label, step_no) = (step.label, i + 1);
        let mut say = match step.say {
            Some(text) => Some(
                Command::new("say")
                    .arg(text)
                    .spawn()
                    .context("running say")?,
            ),
            None => None,
        };
        let until = Instant::now() + Duration::from_secs_f64(step.secs);
        pump(until, &mut say, label, step_no, &mut out)?;
        // A short tail: speech that runs a little over still belongs to the step.
        pump(
            Instant::now() + Duration::from_millis(500),
            &mut None,
            label,
            step_no,
            &mut out,
        )?;
    }
    out.flush()?;
    println!();
    println!(
        "done: {} face frames recorded in {}",
        faces.get(),
        path.display()
    );
    Ok(())
}
