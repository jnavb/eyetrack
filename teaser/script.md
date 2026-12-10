# Teaser take: Pulseboard (mock SaaS)

Rex session `teaser-demo`: three Claude Code panes, each primed with a role in a mock conversation about
**Pulseboard**, a fictional SaaS for uptime monitoring and status pages (`teaser/primers/`). They answer in
character, with plausible code and output, and touch no files, so you can improvise anything.

| Pane | Role | Opens with |
|---|---|---|
| left | backend engineer, alerting API | status: rule cooldowns done, webhook retries in progress, Slack buttons next |
| middle | frontend engineer, dashboard | the `IncidentTimeline` component, with what's left on it |
| right | release manager, version 2.4 | CI table (the incident-timeline integration test fails) and draft release notes |

Ideas to improvise from (each answer comes back in a few seconds):

- left: "Finish the webhook retries and show me the test run."
- middle: "Add the empty state and group the timeline by day."
- right: "Triage the failing timeline test and tell the frontend what to fix."
- right, at the end: "Ship 2.4."

## Before each take

1. `scripts/teaser-reset.sh` (about 15 s): each pane starts a fresh conversation and is primed with its role.
2. Show `teaser-demo` in the Rex app. You can start the recording from any pane or session: the tracker
   uses the session the Rex window shows (named at the end of its title), and types nowhere if it
   can't tell.
3. Start recording:
   `cargo run --release -- --rex --fps 30 --teaser runs/teaser-takeN`
4. Wait until the terminal prints `gaze tracking started`.

## The take (about 40 seconds)

| # | Look at | Do |
|---|---|---|
| 1 | the camera | nothing, 2 seconds |
| 2 | a pane, for 1 second | say your line, a full second of silence, then "send" |
| 3 | another pane | the same; two or three panes in all |
| 4 | the camera | nothing, 2 seconds, then stop (below) |

To stop: Ctrl-C in the terminal running the recording, or from any other terminal
`scripts/teaser-stop.sh`, which does the same (tracker and screen recorder both stop and finish their files).

Rules that keep it working:

- Keep looking at the pane while you talk: the pane is chosen from where you look just before you speak.
- "send" presses Enter in the pane that just got your words, even if you're already looking at the
  camera. Say it on its own, or as its own short sentence at the end ("…for that? Send.").
- Once you've started a sentence, look wherever you like: it goes to the pane you looked at when
  you began. Pausing to think (up to 1.5 s) keeps the rest in the same pane.
- Short, plain words transcribe best ("bug fixes" came out as "bucks fixed").
- If a line lands in the wrong pane, don't fix it mid-take. Finish, reset, and do another take.

## After

`scripts/teaser-media.sh runs/teaser-takeN` joins video and audio into `take.mp4` to check the take. The screen is
recorded too (`screen.mp4`); `sync.json` says how it lines up with the camera.

Light the face: in a dim room the MX Brio drops to about 20 fps.
