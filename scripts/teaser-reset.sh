#!/bin/sh
# Between teaser takes: put the demo project back to its baseline (tag `baseline`) and give each Claude
# Code pane in the demo's Rex session a fresh conversation (/clear). The session is found by the ID in
# the project's `.rex-session` (agents rename sessions, so a label isn't reliable).
set -eu
project=${TEASER_PROJECT:-$HOME/fun/teaser-demo-project}
git -C "$project" reset -q --hard baseline
git -C "$project" clean -qfd
session=$(cat "$project/.rex-session")
for block in $(rex block ls -s "$session" --json | jq -r '.blocks[].block_id'); do
    rex send -s "$session" -b "$block" '/clear'
    rex send-key -s "$session" -b "$block" enter
done
echo "teaser-demo: project at baseline, panes cleared"
