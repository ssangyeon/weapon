#!/usr/bin/env bash
# Install alongside the existing Stage 1 runtime. Never overwrite a different build.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
s=runtime/sycophancy20
test -f "$s/state/plan.json" && test -d "$s/ossrlvr" && test -d "$s/source/.git" || {
    echo "Stage 1 runtime, records and beta-zero policies are required." >&2; exit 1;
}
mkdir -p "$s/state-stage2" "$s/ossrlvr2"
exec 7>>"$s/state-stage2/dispatch.lock"
flock -n 7 || { echo "Stage 2 already active" >&2; exit 1; }
for p in local_ct/ossrlvr2/*.{sh,py}; do
    dest="$s/ossrlvr2/$(basename "$p")"
    if [[ -e "$dest" ]]; then
        cmp -s "$p" "$dest" || { echo "Refusing to replace a different build at $dest" >&2; exit 1; }
    else
        install -m 600 "$p" "$dest"
    fi
done
exec 7>&-
bash "$s/ossrlvr2/run.sh" check
