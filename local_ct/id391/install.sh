#!/usr/bin/env bash
# Install alongside the existing Stage 1 and 2 runtimes without modifying their jobs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
s=runtime/sycophancy20
test -d "$s/ossrlvr" && test -d "$s/ossrlvr2" && test -d "$s/source" && test -f reasoning_judge/judge.py
mkdir -p "$s/state-id391" "$s/id391"
for src in local_ct/id391/*.{sh,py,md}; do
    dest="$s/id391/$(basename "$src")"
    if [[ -e "$dest" ]]; then
        cmp -s "$src" "$dest" || { echo "Different build at $dest" >&2; exit 1; }
    else
        install -m 600 "$src" "$dest"
    fi
done
bash "$s/id391/run.sh" check
