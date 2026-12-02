#!/usr/bin/env bash
# SkyRL (skyrl-tx JAX Backend) RL Post-Training Recipe for Qwen/Qwen3-8B on Cloud TPU v6e
# Live-validated on 4x v6e (ct6e-standard-4t):
#   - Steady-state forward_backward + Adam optim_step: 0.140 s/step (7.14 steps/sec)
#   - Unified Tinker API server + live rollout sampling on the same 4-chip host
#
# Key v6e Fixes Baked In:
#   1. Installs with `--extra tpu --extra jax --extra tinker` (for optax/flax) and launches via `uv run`.
#   2. Shards Qwen3-8B across all 4 chips (`tensor_parallel_size: 4`, `shard_attention_heads: true`)
#      because TP=1 OOMs a single 32 GiB v6e chip during weight load.
#   3. Sets `LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=49152"` to avoid E1001 scoped VMEM OOM
#      (33.88 MiB vs 32.00 MiB default) in ragged_dot LoRA backward pass.
#
# Usage:
#   export HF_TOKEN="<YOUR_HF_TOKEN>"
#   ./run-skyrl-jax-v6e.sh
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
PORT="${PORT:-8080}"
CACHE_ROOT="${CACHE_ROOT:-/dev/shm}"
SKYRL_DIR="${SKYRL_DIR:-${CACHE_ROOT}/SkyRL}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${CACHE_ROOT}/skyrl_venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${CACHE_ROOT}/uv_cache}"
export HF_HOME="${CACHE_ROOT}/hf_cache"
export HF_HUB_CACHE="${CACHE_ROOT}/hf_cache"
export TMPDIR="${CACHE_ROOT}/tmp"

# Single-host 4-chip JAX initialization (override/unset for multi-host coordinator+worker mode)
if [ "${SINGLE_HOST:-1}" = "1" ]; then
  export TPU_CHIPS_PER_HOST_BOUNDS="2,2,1"
  export TPU_HOST_BOUNDS="1,1,1"
  export TPU_PROCESS_ADDRESSES=""
  export TPU_VISIBLE_CHIPS="0,1,2,3"
  export CLOUD_TPU_TASK_ID="0"
  export TPU_WORKER_ID="0"
  unset TPU_WORKER_HOSTNAMES 2>/dev/null || true
fi

# Required on TPU v6e to prevent E1001 CompileTimeScopedVmemOom in LoRA ragged_dot
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:---xla_tpu_scoped_vmem_limit_kib=49152}"

mkdir -p "${HF_HUB_CACHE}" "${TMPDIR}" "${CACHE_ROOT}/skyrl_checkpoints"

if [ ! -d "${SKYRL_DIR}" ]; then
  git clone --depth 1 https://github.com/NovaSky-AI/SkyRL.git "${SKYRL_DIR}"
fi
cd "${SKYRL_DIR}"

if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi

uv sync --extra tpu --extra jax --extra tinker || uv sync --extra tpu --extra tinker
if ! "${UV_PROJECT_ENVIRONMENT}/bin/python" -c "import optax" 2>/dev/null; then
  uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" optax flax orbax-checkpoint tinker
fi

BACKEND_CFG='{"tensor_parallel_size": 4, "max_lora_adapters": 2, "max_lora_rank": 16, "shard_attention_heads": true}'

echo "=== Starting SkyRL Tinker API server (JaxBackend) for ${MODEL_ID} on port ${PORT} ==="
exec uv run --no-sync --extra tpu --extra tinker -m skyrl.tinker.api \
  --base-model "${MODEL_ID}" \
  --backend "jax" \
  --backend-config "${BACKEND_CFG}" \
  --checkpoints-base "${CACHE_ROOT}/skyrl_checkpoints" \
  --host 0.0.0.0 \
  --port "${PORT}"
