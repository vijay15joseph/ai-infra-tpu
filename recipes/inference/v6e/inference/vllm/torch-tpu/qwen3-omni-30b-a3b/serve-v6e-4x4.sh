#!/usr/bin/env bash
# Qwen/Qwen3-Omni-30B-A3B-Instruct on Cloud TPU v6e 4x4 (16 chips = 4 VMs x 4 chips)
# Topology: TP=4, EP=4, DP=4 (1 local replica per 4-chip VM x 4 VMs)
# Native context length: 65,536 tokens
#
# Live v6e benchmark impact: +13.9% peak throughput vs. untuned baseline (448.69 out tok/s per VM)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}"
NUM_HOSTS="${NUM_HOSTS:-4}"
HOST_RANK="${HOST_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
PORT="${PORT:-8000}"
VLLM_BIN="${VLLM_BIN:-vllm}"

HOST_FLAGS=()
if [ "${HOST_RANK}" -eq 0 ]; then
  HOST_FLAGS+=(--host 0.0.0.0 --port "${PORT}")
else
  HOST_FLAGS+=(--headless)
fi

MULTIHOST_DP_FLAGS=()
if [ "${NUM_HOSTS}" -gt 1 ]; then
  MULTIHOST_DP_FLAGS+=(
    --data-parallel-size-local 1
    --data-parallel-start-rank "${HOST_RANK}"
    --data-parallel-address "${MASTER_ADDR}"
    --data-parallel-rpc-port "${DP_RPC_PORT}"
  )
fi

exec "${VLLM_BIN}" serve "${MODEL_ID}" \
  --served-model-name "${MODEL_ID}" \
  "${HOST_FLAGS[@]}" \
  --tensor-parallel-size 4 \
  --data-parallel-size "${NUM_HOSTS}" \
  "${MULTIHOST_DP_FLAGS[@]}" \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --trust-remote-code \
  --attention-backend CUSTOM \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --block-size 256 \
  --max-model-len 65536 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --async-scheduling \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'
