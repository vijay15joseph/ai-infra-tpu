#!/usr/bin/env bash
# Qwen/Qwen3.5-397B-A17B-FP8 on Cloud TPU v6e 4x4 (16 chips = 4 VMs x 4 chips = 512 GiB HBM)
# Topology: Multi-Host TP=16, EP=16 (--nnodes=4) using native multiprocessing (no Ray required)
#
# HBM Envelope:
#   - FP8 safetensors = 378.26 GiB -> 23.64 GiB/chip (leaves ~5.8 GiB/chip at 0.92 util)
#   - BF16 (~794 GiB) cannot fit on v6e 4x4; FP8 weights + FP8 KV are mandatory.
#   - Disk: requires >=600 GiB disk per VM (CACHE_ROOT=/data; will NOT fit in 355 GiB /dev/shm).
#
# Usage (run simultaneously on all 4 VMs of the v6e-16 slice):
#   CACHE_ROOT=/data HOST_RANK=0 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4-mp.sh
#   CACHE_ROOT=/data HOST_RANK=1 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4-mp.sh
#   CACHE_ROOT=/data HOST_RANK=2 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4-mp.sh
#   CACHE_ROOT=/data HOST_RANK=3 MASTER_ADDR=<WORKER_0_INTERNAL_IP> ./serve-v6e-4x4-mp.sh
set -euo pipefail

export CACHE_ROOT="${CACHE_ROOT:-/data}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
export VLLM_XLA_CHECK_RECOMPILATION="0"
export LIBTPU_INIT_ARGS="--xla_tpu_use_minor_sharding_for_major_trivial_input=true --xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false --xla_tpu_ars_combiner_threshold_in_bytes=0 --xla_tpu_enable_async_collective_merger=false"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../../../../../common/env-v6e.sh
source "${SCRIPT_DIR}/../../../../../../../common/env-v6e.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-397B-A17B-FP8}"
HOST_RANK="${HOST_RANK:?Set HOST_RANK=0, 1, 2, or 3}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR=<WORKER_0_INTERNAL_IP>}"
MASTER_PORT="${MASTER_PORT:-29500}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"   # Safe default for 512 GiB HBM; use 131072 with MAX_NUM_SEQS=8
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
VLLM_BIN="${VLLM_BIN:-vllm}"

HOST_FLAGS=()
if [ "${HOST_RANK}" -eq 0 ]; then
  HOST_FLAGS+=(--host 0.0.0.0 --port "${PORT}")
else
  HOST_FLAGS+=(--headless)
fi

read -r -a MAMBA_FLAGS <<< "$(detect_mamba_cache_flags "${VLLM_BIN}")"

exec "${VLLM_BIN}" serve "${MODEL_ID}" \
  --served-model-name "${MODEL_ID}" \
  "${HOST_FLAGS[@]}" \
  --nnodes 4 \
  --node-rank "${HOST_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-ep-weight-filter \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92 \
  --block-size 256 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens 8192 \
  --async-scheduling \
  --enable-prefix-caching \
  "${MAMBA_FLAGS[@]}" \
  --attention-backend CUSTOM \
  --language-model-only \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-remote-code
