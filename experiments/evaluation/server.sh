set -euo pipefail
umask 077

model=$1; gpu=$2; port=$3; name=$4
[[ "$gpu" =~ ^[0-3]$ && "$port" == "$((18591+gpu))" ]]
export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING VLLM_ENABLE_V1_MULTIPROCESSING
exec "$TRAIN_PY" -Bu "$(dirname "$0")/serve_harmony.py" --model "$model" --served-model-name "$name" \
    --host 127.0.0.1 --port "$port" --tensor-parallel-size 1 --gpu-memory-utilization 0.80 \
    --max-num-seqs 64 --max-model-len 32768 --max-num-batched-tokens 16384 --enforce-eager \
    --generation-config vllm --reasoning-parser openai_gptoss --enable-auto-tool-choice --tool-call-parser openai \
    --disable-log-requests --seed 42
