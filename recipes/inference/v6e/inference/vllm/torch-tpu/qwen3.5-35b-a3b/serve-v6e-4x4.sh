#!/usr/bin/env bash
# Qwen/Qwen3.5-35B-A3B-FP8 (or BF16) on Cloud TPU v6e 4x4 (16 chips = 4 VMs x 4 chips)
#
# Empirical Sharding Crossover (live-benchmarked on 4x v6e):
#   MODE=tp4-ep4 (default): TP=4, EP=4 per VM (DP=4 across 4 VMs).
#     Best for c=1..16 per VM & long-context TTFT: 531.18 out tok/s @ 32K c=16,
#     2.4x-4.9x faster TTFT than dp4-ep4.
#   MODE=dp4-ep4: TP=1, DP=4, EP=4 per VM (DP=16, EP=16 across 4 VMs).
#     Best for very high concurrency (c>=32-64+ per VM / c>=128-256 across 4x4):
#     539.99 out tok/s @ 32K c=32 (282,553 out tok/$) & lower 64K c=16 TPOT (41.19 ms).
#
# Usage:
#   HOST_RANK=0 MASTER_ADDR=<WORKER_0_INT_IP> ./serve-v6e-4x4.sh
#   MODE=dp4-ep4 NUM_HOSTS=1 ./serve-v6e-4x4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"
sync_compile_cache_from_gcs

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-35B-A3B-FP8}"
MODE="${MODE:-tp4-ep4}"                # "tp4-ep4" (c=1..16 & TTFT) or "dp4-ep4" (c>=32+ per VM)
INT8_REQUANTIZE="${INT8_REQUANTIZE:-1}" # Default 1: +39.9% to +48.9% speedup on v6e (743.37 out tok/s @ 32K c=16)
NUM_HOSTS="${NUM_HOSTS:-4}"
HOST_RANK="${HOST_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
VLLM_BIN="${VLLM_BIN:-vllm}"

# TPU v6e INT8 load-time weight requantization (unlocks 1,836 TOPs INT8 MXU = 2x BF16/FP8)
if [ "${INT8_REQUANTIZE}" = "1" ]; then
  export ENABLE_QUANTIZED_MATMUL_KERNEL="1"
  export REQUANTIZE_WEIGHT_DTYPE="int8"
  export REQUANTIZE_BLOCK_SIZE="128"
fi

if [ "${MODE}" = "dp4-ep4" ]; then
  TP=1
  DP_LOCAL=4
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"   # Per DP rank (64 total per VM)
else
  TP=4
  DP_LOCAL=1
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
fi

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
  --tensor-parallel-size "${TP}" \
  --data-parallel-size "${DP_TOTAL}" \
  "${MULTIHOST_DP_FLAGS[@]}" \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --trust-remote-code \
  --attention-backend CUSTOM \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --block-size 256 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens 8192 \
  --async-scheduling \
  --enable-prefix-caching \
  "${MAMBA_FLAGS[@]}" \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
