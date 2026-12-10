# Teaser take: coffee vs code

Rex session `teaser-demo`: three Claude Code panes in `~/fun/teaser-demo-project`.

| Pane | Agent's job |
|---|---|
| left | `clean.py`: loads and cleans the coffee log |
| middle | `chart.py`: terminal bar chart and sparkline |
| right | `REPORT.md`: findings |

What each line shows on screen: the middle agent draws a second bar chart, the left one answers in its
pane (a date and a number of cups), the right one edits `REPORT.md` and shows its new first line.

## Before each take

1. `scripts/teaser-reset.sh`: the project goes back to its baseline and each pane starts a fresh conversation.
2. Show `teaser-demo` in the Rex app. You can start the recording from any pane or session: the tracker
   uses the session the Rex window shows (named at the end of its title), and types nowhere if it
   can't tell.
3. Start recording:
   `cargo run --release -- --rex --fps 30 --teaser runs/teaser-takeN`
4. Wait until the terminal prints `gaze tracking started`.

## The take (about 40 seconds)

Speak normally, at your usual volume. Before saying "send", leave a short pause (half a second).

| # | Look at | Say | Then |
|---|---|---|---|
| 1 | the camera | nothing, 2 seconds | |
| 2 | middle pane, for 1 second | "Add a chart of bugs fixed by cups and run it." | pause, "send" |
| 3 | left pane, for 1 second | "Which day did I drink the most coffee?" | pause, "send" |
| 4 | right pane, for 1 second | "Put a one-line verdict at the top." | pause, "send" |
| 5 | the camera | nothing, 2 seconds | Ctrl-C in the recording terminal |

Rules that keep it working:

- Keep looking at the pane while you talk: the pane is chosen from where you look just before you speak.
- Say "send" on its own. It's what presses Enter, and only in agent panes.
- If a line lands in the wrong pane, don't fix it mid-take. Finish, reset, and do another take.

## After

`scripts/teaser-media.sh runs/teaser-takeN` joins video and audio into `take.mp4` to check the take. The screen is
recorded too (`screen.mp4`); `sync.json` says how it lines up with the camera.

Light the face: in a dim room the MX Brio drops to about 20 fps.
