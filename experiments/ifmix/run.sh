#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>>"$MIX_RUN/train.lock"
flock -n 9 || exit 75
echo $$ > "$MIX_RUN/launcher.pid"
trap 'echo $? > "$MIX_RUN/exit.status"' EXIT
date
"$TRAIN_PY" -Bu -m "$PKG.launch" train
date
