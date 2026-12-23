set -euo pipefail
umask 077
source local_ct/env.sh
export OP="$CT_ROOT/experiments/opd"
export PYTHONPATH="$OP:$CT_ROOT" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
unset OPENAI_API_KEY OPENROUTER_API_KEY ANTHROPIC_API_KEY TINKER_API_KEY CT_ALLOW_BILLING
export OPD_TEACHER=${OPD_TEACHER:-original}
export OPD_GROUP=${OPD_GROUP:-1}
case "$OPD_TEACHER" in original|rerun|local) ;; *) echo 'Expected original, rerun or local'; exit 2;; esac
case "$OPD_GROUP" in
  16) export OPD_SEQS=${OPD_SEQS:-192} OPD_KV_GIB=${OPD_KV_GIB:-20} ;;
  1)  export OPD_SEQS=${OPD_SEQS:-24} OPD_KV_GIB=${OPD_KV_GIB:-12} ;;
  *) echo 'Expected 16 or 1 rollouts per prompt'; exit 2;;
esac
export OPD_TOKENS=${OPD_TOKENS:-12288}
export OPD_HEAD=${OPD_HEAD:-512}
export RUN_NAME="$OPD_TEACHER-b96x$OPD_GROUP"
export OPD_LOGS="$CT_ROOT/results/oss20-ifopd/logs"
mkdir -p "$OPD_LOGS"
export OPD_OUT="$CT_ROOT/results/oss20-ifopd/$RUN_NAME"
export PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
