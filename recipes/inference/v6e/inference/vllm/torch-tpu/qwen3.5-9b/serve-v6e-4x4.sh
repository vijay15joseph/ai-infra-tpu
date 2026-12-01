#!/usr/bin/env bash
# Qwen/Qwen3.5-9B on Cloud TPU v6e 4x4 (16 chips = 4 VMs x 4 chips)
#
# Important v6e / torch_tpu topology note:
#   TP=2 is NOT supported on TPU v6e (torch_tpu raises:
#   `RuntimeError: No TPU topology found for count: 2`).
#   Valid intra-host TP sizes on ct6e-standard-4t are TP=1 and TP=4.
#
# Modes:
#   MODE=262k (default): TP=4, DP=4 (1 replica/VM x 4 VMs) -> ~4.5 GiB/chip weights,
#                        ~98 GiB/VM KV headroom, full 262,144 native context.
#   MODE=64k-throughput: TP=1, DP=16 (4 replicas/VM x 4 VMs) -> ~18 GiB/chip weights,
#                        max slice throughput for <=65,536 context with FP8 KV.
#
# Usage:
#   HOST_RANK=0 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
#   MODE=64k-throughput HOST_RANK=0 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-9B}"
MODE="${MODE:-262k}"   # "262k" (TP=4, DP=4) or "64k-throughput" (TP=1, DP=16)
NUM_HOSTS="${NUM_HOSTS:-4}"
HOST_RANK="${HOST_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"
PORT="${PORT:-8000}"
VLLM_BIN="${VLLM_BIN:-vllm}"

if [ "${MODE}" = "64k-throughput" ]; then
  TP=1
  DP_LOCAL=4
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
else
  TP=4
  DP_LOCAL=1
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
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
  --limit-mm-per-prompt '{"image":0,"video":0}'
