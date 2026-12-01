#!/usr/bin/env bash
# Qwen3.5-27B / Qwen3.6-27B / Qwen3.8-27B (up to 262K ctx) on Cloud TPU v6e 4x4
# Topology: TP=4, DP=4 (1 local replica per 4-chip VM x 4 VMs)
#
# Empirical v6e note:
#   - At <=128K context, BF16 KV (KV_DTYPE=auto, BLOCK_SIZE=128, MAX_BATCHED=16384)
#     is +6.3% to +7.8% faster than FP8 KV on dense hybrid Gated-DeltaNet.
#   - At 262K context (MAX_MODEL_LEN=262144), use KV_DTYPE=fp8 (default below)
#     to double KV block capacity within 128 GiB HBM per host.
#
# Usage:
#   MODEL_ID=Qwen/Qwen3.6-27B HOST_RANK=0 MASTER_ADDR=<WORKER_0_INT_IP> ./serve-v6e-4x4.sh
#   MODEL_ID=Qwen/Qwen3.5-27B MODE=128k-throughput NUM_HOSTS=1 ./serve-v6e-4x4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-27B}"
MODE="${MODE:-262k}"   # "262k" (FP8 KV) or "128k-throughput" (BF16 KV, peak tok/s)
NUM_HOSTS="${NUM_HOSTS:-4}"
HOST_RANK="${HOST_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
PORT="${PORT:-8000}"
VLLM_BIN="${VLLM_BIN:-vllm}"

if [ "${MODE}" = "128k-throughput" ]; then
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
  KV_DTYPE="${KV_DTYPE:-auto}"
  BLOCK_SIZE="${BLOCK_SIZE:-128}"
  MAX_BATCHED="${MAX_BATCHED:-16384}"
  GPU_UTIL="${GPU_UTIL:-0.90}"
else
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
  KV_DTYPE="${KV_DTYPE:-fp8}"
  BLOCK_SIZE="${BLOCK_SIZE:-256}"
  MAX_BATCHED="${MAX_BATCHED:-8192}"
  GPU_UTIL="${GPU_UTIL:-0.92}"
fi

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

read -r -a MAMBA_FLAGS <<< "$(detect_mamba_cache_flags "${VLLM_BIN}")"

exec "${VLLM_BIN}" serve "${MODEL_ID}" \
  --served-model-name "${MODEL_ID}" \
  "${HOST_FLAGS[@]}" \
  --tensor-parallel-size 4 \
  --data-parallel-size "${NUM_HOSTS}" \
  "${MULTIHOST_DP_FLAGS[@]}" \
  --trust-remote-code \
  --attention-backend CUSTOM \
  --kv-cache-dtype "${KV_DTYPE}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --block-size "${BLOCK_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_BATCHED}" \
  --async-scheduling \
  --enable-prefix-caching \
  "${MAMBA_FLAGS[@]}" \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3
