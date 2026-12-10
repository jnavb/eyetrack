#!/bin/sh
# Stop a --teaser recording from any terminal, as Ctrl-C in its own terminal would: SIGINT to the
# recording's whole process group (cargo, eyetrack and the screen recorder; the camera encoder
# then gets end-of-input and finishes its file).
set -eu
pid=$(pgrep -f 'eyetrack .*--teaser' | head -1) || { echo "no teaser recording running"; exit 0; }
pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
kill -INT -- "-$pgid"
while pgrep -f 'Capture screen 0' >/dev/null || kill -0 "$pid" 2>/dev/null; do sleep 0.5; done
echo "teaser recording stopped"
