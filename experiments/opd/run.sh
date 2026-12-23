#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/opd/env.sh
exec 7>>"$OPD_LOGS/$RUN_NAME.lock"
flock -n 7 || { echo 'Run already active';exit 3; }
case "${1:-}" in
  check) CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" -Bu "$OP/check.py" 2>&1 | tee "$OPD_LOGS/$RUN_NAME-check.log"; exit ;;
  smoke|train) mode="$1" ;;
  *) echo 'usage: bash run.sh check|smoke|train';exit 2 ;;
esac
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" -Bu "$OP/check.py" 2>&1 | tee "$OPD_LOGS/$RUN_NAME-check.log"
exec 8>>runtime/pipeline.lock
flock -n 8 || { echo 'pipeline busy';exit 3; }
check_free() {
  nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits | awk -F, '$1!~/B200/||$2+0>256{busy=1} END{exit !(NR==4 && !busy)}' || { echo 'B200 busy';exit 4; }
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo 'GPU jobs active'; exit 4; }
}
check_free
export TMPDIR=$(mktemp -d /var/tmp/oss20opd.XXXXXXXX)
export OPD_IPC="$TMPDIR"
if [[ -w /dev/shm ]] && [[ $(df -Pk /dev/shm | awk 'END{print $4}') -gt 1048576 ]];then
  OPD_IPC=$(mktemp -d /dev/shm/oss20opd.XXXXXXXX)
fi
cleanup(){
  if [[ $OPD_IPC == /dev/shm/oss20opd.* ]];then rm -rf -- "$OPD_IPC";fi
  if [[ $TMPDIR == /var/tmp/oss20opd.* ]];then rm -rf -- "$TMPDIR";fi
}
trap cleanup EXIT
launch(){
  export MASTER_PORT=$((24000 + RANDOM))
  export OPD_STORE_DIR=$(mktemp -d "$TMPDIR/session.XXXXXXXX")
  "$TRAIN_PY" -Bu "$OP/train.py" "$1" 2>&1 | tee -a "$OPD_LOGS/$RUN_NAME-$1.log"
}
if [[ "$mode" == smoke ]];then launch smoke;exit;fi
[[ ! -d "$OPD_OUT/step-64" ]] || { echo '64 steps already saved';exit 0; }
signature=$(CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" -B -c 'from execution import signature;print(signature())')
if [[ ! -s "$OPD_LOGS/$RUN_NAME.smoke.ok" || "$(<"$OPD_LOGS/$RUN_NAME.smoke.ok")" != "$signature" ]];then
  launch smoke
  sleep 3
  check_free
fi
launch train
