#!/bin/sh
# Between teaser takes: put the demo project back to its baseline (tag `baseline`), give each Claude
# Code pane in the demo's Rex session a fresh conversation (/clear), then prime it with its role from
# teaser/primers/{left,middle,right}.txt (a mock Pulseboard conversation, no tools) and wait until all
# three have answered, so every take starts from the same busy-looking state.
#
# The session is found by the ID in the project's `.rex-session` (agents rename sessions, so a label
# isn't reliable); panes are told apart by their position in the layout, left to right.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
project=${TEASER_PROJECT:-$HOME/fun/teaser-demo-project}
git -C "$project" reset -q --hard baseline
git -C "$project" clean -qfd
session=$(cat "$project/.rex-session")

panes=$(rex api call -s "$session" session.view |
    jq -r '[.windows[0].layers[] | select(.kind == "tiled") | .layout | .. | objects
            | select(has("block_id") and has("rect"))] | sort_by(.rect[0]) | .[].block_id')
set -- $panes
[ $# -eq 3 ] || { echo "expected 3 panes in $session, found $#" >&2; exit 1; }

busy() { rex capture -s "$session" -b "$1" --trim | tail -3 | grep -q "esc to interrupt"; }

for block in "$@"; do
    rex send -s "$session" -b "$block" '/clear'
    rex send-key -s "$session" -b "$block" enter
done
sleep 2
for role in left middle right; do
    block=$1
    shift
    rex send -s "$session" -b "$block" "$(cat "$repo/teaser/primers/$role.txt")"
    sleep 0.5
    rex send-key -s "$session" -b "$block" enter
    set -- "$@" "$block"
done
sleep 3
while busy "$1" || busy "$2" || busy "$3"; do sleep 2; done
echo "teaser-demo: project at baseline, panes primed (left: backend, middle: frontend, right: release)"
