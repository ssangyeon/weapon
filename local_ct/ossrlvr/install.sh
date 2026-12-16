#!/usr/bin/env bash
# Stage an offline runtime from a local checkout of the pinned sycophancy repository.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
sy=runtime/sycophancy20
mkdir -p "$sy/state"
exec 7>>"$sy/state/dispatch.lock"
flock -n 7 || { echo "An experiment supervisor or worker is active" >&2; exit 1; }
rev=5356ae050fe1333be9a9c9af512d2769a227d1f0
test "$(git -C "$sy/source" rev-parse HEAD)" = "$rev"
git -C "$sy/source" diff --quiet HEAD
mkdir -p "$sy/ossrlvr"
install -m 600 local_ct/ossrlvr/*.py "$sy/ossrlvr/"
install -m 700 local_ct/ossrlvr/run.sh "$sy/ossrlvr/"
bash "$sy/ossrlvr/run.sh" --check
