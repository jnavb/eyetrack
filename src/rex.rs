//! Rex terminal: which panes the visible window shows and where, and focusing one. Talks to the
//! Rex server through its `rex api` CLI, so nothing here depends on Rex internals.

use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// Height of the Rex window's tab bar (points): pane rectangles are relative to the area below.
pub const TOP_BAR_PT: f64 = 40.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Pane {
    pub block_id: String,
    pub label: String,
    /// x, y, width, height as fractions of the window's content area.
    pub rect: [f64; 4],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub session_id: String,
    /// Process of the Rex app showing the session (to find its window on screen).
    pub app_pid: i32,
    pub focused: Option<String>,
    pub panes: Vec<Pane>,
}

fn api(session: Option<&str>, method: &str, args: Option<&str>) -> Result<Value> {
    let mut cmd = Command::new("rex");
    cmd.args(["api", "call"]);
    if let Some(s) = session {
        cmd.args(["-s", s]);
    }
    cmd.arg(method);
    if let Some(a) = args {
        cmd.arg(a);
    }
    let out = cmd.output().context("running rex")?;
    if !out.status.success() {
        bail!(
            "rex api call {method}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}

/// The session the Rex app shows, and the app's process.
fn app_session() -> Result<(String, i32)> {
    let v = api(None, "client.list", None)?;
    for c in v["clients"].as_array().into_iter().flatten() {
        if c["info"]["kind"] == "app"
            && c["connection_state"] == "connected"
            && let Some(s) = c["session_ids"].get(0).and_then(Value::as_str)
        {
            let pid = c["principal"]["pid"].as_i64().unwrap_or(0) as i32;
            return Ok((s.to_string(), pid));
        }
    }
    bail!("no Rex app is connected")
}

fn collect(node: &Value, labels: &Value, out: &mut Vec<Pane>) {
    if let Some(id) = node["block_id"].as_str() {
        let r: Vec<f64> = node["rect"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        if r.len() == 4 {
            let label = labels
                .as_array()
                .into_iter()
                .flatten()
                .find(|b| b["block_id"] == id)
                .and_then(|b| b["label"].as_str())
                .unwrap_or("")
                .to_string();
            out.push(Pane {
                block_id: id.to_string(),
                label,
                rect: [r[0], r[1], r[2], r[3]],
            });
        }
    }
    for child in ["before", "after"] {
        if node.get(child).is_some() {
            collect(&node[child], labels, out);
        }
    }
    if node.get("split").is_some() {
        collect(&node["split"], labels, out);
    }
}

/// Panes of the active window (tiled layers; floating layers are left out).
pub fn layout() -> Result<Layout> {
    let (session_id, app_pid) = app_session()?;
    let v = api(Some(&session_id), "session.view", None)?;
    let active = v["active_window_id"].as_str().context("no active window")?;
    let window = v["windows"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|w| w["window_id"] == active)
        .context("active window missing")?;
    let mut panes = Vec::new();
    for layer in window["layers"].as_array().into_iter().flatten() {
        if layer["kind"] == "tiled" {
            collect(&layer["layout"], &window["blocks"], &mut panes);
        }
    }
    Ok(Layout {
        session_id,
        app_pid,
        focused: window["focused_block_id"].as_str().map(str::to_string),
        panes,
    })
}

pub fn focus(session_id: &str, block_id: &str) -> Result<()> {
    let args = serde_json::json!({ "block_id": block_id }).to_string();
    api(Some(session_id), "session.focus_block", Some(&args))?;
    Ok(())
}

/// Type text into a pane as a paste: shells and editors with bracketed paste take it as text,
/// so a newline in it never runs anything.
pub fn paste(session_id: &str, block_id: &str, text: &str) -> Result<()> {
    let args = serde_json::json!({
        "block_id": block_id,
        "event": { "type": "paste", "payload": { "text": text } },
    })
    .to_string();
    api(Some(session_id), "block.event", Some(&args))?;
    Ok(())
}

/// Press Enter in a pane.
pub fn press_enter(session_id: &str, block_id: &str) -> Result<()> {
    let out = Command::new("rex")
        .args(["send-key", "-s", session_id, "-b", block_id, "enter"])
        .output()
        .context("running rex")?;
    if !out.status.success() {
        bail!(
            "rex send-key: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Name of the program in the foreground of a terminal pane, such as `fish` or `claude`.
pub fn foreground(session_id: &str, block_id: &str) -> Result<String> {
    let args = serde_json::json!({ "block_id": block_id, "method": "process" }).to_string();
    let v = api(Some(session_id), "block.method", Some(&args))?;
    let fg = &v["foreground"];
    let name = ["argv0", "name"]
        .iter()
        .find_map(|k| fg[*k].as_str())
        .context("no foreground process")?;
    // Login shells show as "-fish"; paths as their file name.
    let name = name.trim_start_matches('-');
    Ok(name.rsplit('/').next().unwrap_or(name).to_string())
}

impl Layout {
    /// The pane under a point, given the Rex window's bounds (global points), and how far the
    /// point is from the pane's nearest shared edge, horizontally and vertically (points). Edges
    /// on the window's border have no neighbour to confuse, so they do not count (infinite).
    pub fn pane_at(&self, window: [f64; 4], p: [f64; 2]) -> Option<(&Pane, [f64; 2])> {
        const EPS: f64 = 1e-3;
        self.panes.iter().find_map(|pane| {
            let [x, y, w, h] = self.screen_rect(pane, window);
            let inside = p[0] >= x && p[0] < x + w && p[1] >= y && p[1] < y + h;
            let [rx, ry, rw, rh] = pane.rect;
            let edge = |d: f64, on_border: bool| if on_border { f64::INFINITY } else { d };
            inside.then(|| {
                let mx = edge(p[0] - x, rx < EPS).min(edge(x + w - p[0], rx + rw > 1.0 - EPS));
                let my = edge(p[1] - y, ry < EPS).min(edge(y + h - p[1], ry + rh > 1.0 - EPS));
                (pane, [mx, my])
            })
        })
    }

    /// A pane's rectangle in global points.
    pub fn screen_rect(&self, pane: &Pane, window: [f64; 4]) -> [f64; 4] {
        let [wx, wy, ww, wh] = window;
        let (cy, ch) = (wy + TOP_BAR_PT, wh - TOP_BAR_PT);
        let [x, y, w, h] = pane.rect;
        [wx + x * ww, cy + y * ch, w * ww, h * ch]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_tree() {
        let window: Value = serde_json::from_str(
            r#"{"layout": {"rect": [0,0,1,1], "split": {"direction": "vertical", "ratio": 0.5,
                "before": {"rect": [0,0,1,0.5], "block_id": "a"},
                "after": {"rect": [0,0.5,1,0.5], "split": {"direction": "horizontal", "ratio": 0.5,
                    "before": {"rect": [0,0.5,0.5,0.5], "block_id": "b"},
                    "after": {"rect": [0.5,0.5,0.5,0.5], "block_id": "c"}}}}},
               "blocks": [{"block_id": "b", "label": "shell"}]}"#,
        )
        .unwrap();
        let mut panes = Vec::new();
        collect(&window["layout"], &window["blocks"], &mut panes);
        let ids: Vec<&str> = panes.iter().map(|p| p.block_id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
        assert_eq!(panes[1].label, "shell");

        let layout = Layout {
            session_id: "s".into(),
            app_pid: 1,
            focused: None,
            panes,
        };
        let window = [0.0, 0.0, 1000.0, 840.0];
        // c is bottom right: shared edges are its left (x = 500) and its top (y = 440).
        let (p, margin) = layout.pane_at(window, [750.0, 700.0]).unwrap();
        assert_eq!(p.block_id, "c");
        assert!((margin[0] - 250.0).abs() < 1e-9, "{margin:?}");
        assert!((margin[1] - 260.0).abs() < 1e-9, "{margin:?}");
        // a spans the full width: no shared vertical edge.
        let (_, m) = layout.pane_at(window, [10.0, 100.0]).unwrap();
        assert!(m[0].is_infinite() && (m[1] - 340.0).abs() < 1e-9, "{m:?}");
        assert_eq!(
            layout.pane_at(window, [10.0, 100.0]).unwrap().0.block_id,
            "a"
        );
        assert!(
            layout.pane_at(window, [10.0, 20.0]).is_none(),
            "tab bar is no pane"
        );
    }

    #[test]
    #[ignore = "needs a Rex block: REX_TEST=\"<session> <block>\""]
    fn pastes_without_running() {
        let v = std::env::var("REX_TEST").unwrap();
        let (session, block) = v.split_once(' ').unwrap();
        println!("foreground: {}", foreground(session, block).unwrap());
        paste(session, block, "echo pasted-by-dictation").unwrap();
    }
}
