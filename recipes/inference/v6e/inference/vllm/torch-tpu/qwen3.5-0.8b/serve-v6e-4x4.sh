#!/usr/bin/env bash
# Qwen/Qwen3.5-0.8B on Cloud TPU v6e 4x4 (16 chips = 4 VMs x 4 chips)
# Topology: TP=1, DP=16 (4 local replicas per VM x 4 VMs, zero cross-host collectives)
#
# Usage (run on each VM in the v6e-16 slice, or single-host with NUM_HOSTS=1):
#   HOST_RANK=0 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
#   HOST_RANK=1 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
#   HOST_RANK=2 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
#   HOST_RANK=3 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-0.8B}"
NUM_HOSTS="${NUM_HOSTS:-4}"
HOST_RANK="${HOST_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
VLLM_BIN="${VLLM_BIN:-vllm}"

DP_LOCAL=4
DP_TOTAL=$((NUM_HOSTS * DP_LOCAL))
DP_START_RANK=$((HOST_RANK * DP_LOCAL))

HOST_FLAGS=()
if [ "${HOST_RANK}" -eq 0 ]; then
  HOST_FLAGS+=(--host 0.0.0.0 --port "${PORT}")
else
  HOST_FLAGS+=(--headless)
fi

MULTIHOST_DP_FLAGS=()
if [ "${NUM_HOSTS}" -gt 1 ]; then
  MULTIHOST_DP_FLAGS+=(
    --data-parallel-size-local "${DP_LOCAL}"
    --data-parallel-start-rank "${DP_START_RANK}"
    --data-parallel-address "${MASTER_ADDR}"
    --data-parallel-rpc-port "${DP_RPC_PORT}"
  )
fi

read -r -a MAMBA_FLAGS <<< "$(detect_mamba_cache_flags "${VLLM_BIN}")"

exec "${VLLM_BIN}" serve "${MODEL_ID}" \
  --served-model-name "${MODEL_ID}" \
  "${HOST_FLAGS[@]}" \
  --tensor-parallel-size 1 \
  --data-parallel-size "${DP_TOTAL}" \
  "${MULTIHOST_DP_FLAGS[@]}" \
  --trust-remote-code \
  --attention-backend CUSTOM \
  --kv-cache-dtype auto \
  --gpu-memory-utilization 0.90 \
  --block-size 128 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs 64 \
  --max-num-batched-tokens 16384 \
  --async-scheduling \
  --enable-prefix-caching \
  "${MAMBA_FLAGS[@]}" \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}'
