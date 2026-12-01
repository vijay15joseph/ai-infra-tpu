#!/usr/bin/env bash
# Shared environment variables, GCS compilation cache sync, and XProf profiling helpers
# for vLLM-TorchTPU on Cloud TPU v6e (Trillium) 4x4 slices.
# Source this file before launching any recipe: `source common/env-v6e.sh`

# Core vLLM-TorchTPU runtime
export VLLM_PLUGINS="torchtpu"
export VLLM_TARGET_DEVICE="tpu"
export PJRT_DEVICE="TPU"
export TPU_EVICT_WEIGHTS_PAGE_CACHE="1"
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS="false"
export TORCHINDUCTOR_AUTOGRAD_CACHE="0"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"

# Required when using --enable-prefix-caching on hybrid Gated-DeltaNet (Qwen3.5/3.6/3.8)
export TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL="1"

# MoE SparseCore acceleration on TPU v6e (empirically 6%-21% faster than experimental Fused EP on v6e)
export USE_MOE_SPARSE_CORE="1"

# Cache root: defaults to /dev/shm (355+ GiB tmpfs on ct6e-standard-4t).
# For Qwen3.5-397B-A17B-FP8 or persistent GKE Hyperdisk, override CACHE_ROOT=/data.
export CACHE_ROOT="${CACHE_ROOT:-/dev/shm}"
export HF_HOME="${CACHE_ROOT}/hf_cache"
export HF_HUB_CACHE="${CACHE_ROOT}/hf_cache"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm_cache"
export VLLM_TORCH_COMPILE_CACHE_DIR="${CACHE_ROOT}/vllm_cache/torch_compile_cache"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_ROOT}/inductor_cache"
# Note: vllm-torchtpu uses Tier-2 + Tier-3 compilation caches (VLLM_XLA_CACHE_PATH is not read).
export TORCH_TPU_TIER2_COMPILATION_CACHE="tpu_tier2_cache"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${CACHE_ROOT}/torch_tpu_cache"
export TMPDIR="${CACHE_ROOT}/tmp"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg_cache"

mkdir -p \
  "${HF_HUB_CACHE}" \
  "${VLLM_CACHE_ROOT}" \
  "${VLLM_TORCH_COMPILE_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" \
  "${TMPDIR}" \
  "${XDG_CACHE_HOME}"

# Optional XProf profiler hook: set ENABLE_XPROF=1 to enable /start_profile and /stop_profile endpoints
if [ "${ENABLE_XPROF:-0}" = "1" ]; then
  export XPROF_DIR="${XPROF_DIR:-${CACHE_ROOT}/xprof_traces}"
  export VLLM_TORCH_PROFILER_DIR="${XPROF_DIR}"
  mkdir -p "${XPROF_DIR}"
fi

# Auto-detect --mamba-cache-mode support across vllm-torchtpu versions (present in some
# v0.29.0/upstream builds, omitted in v0.32.0 where unified block pool handles hybrid state).
detect_mamba_cache_flags() {
  local vllm_bin="${1:-vllm}"
  if "${vllm_bin}" serve --help 2>&1 | grep -q -- "--mamba-cache-mode"; then
    echo "--mamba-cache-mode align"
  fi
}

# Optional GCS compilation cache sync (cuts cold restarts from ~15 min to seconds).
# Usage: export GCS_CACHE_BUCKET="gs://my-bucket/v6e-compile-cache"
sync_compile_cache_from_gcs() {
  if [ -n "${GCS_CACHE_BUCKET:-}" ] && command -v gcloud >/dev/null 2>&1; then
    echo "[env-v6e] Pulling Tier-3 & torch.compile caches from ${GCS_CACHE_BUCKET} ..."
    gcloud storage rsync -r "${GCS_CACHE_BUCKET}/torch_tpu_cache" "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" || true
    gcloud storage rsync -r "${GCS_CACHE_BUCKET}/torch_compile_cache" "${VLLM_TORCH_COMPILE_CACHE_DIR}" || true
  fi
}

sync_compile_cache_to_gcs() {
  if [ -n "${GCS_CACHE_BUCKET:-}" ] && command -v gcloud >/dev/null 2>&1; then
    echo "[env-v6e] Uploading Tier-3 & torch.compile caches to ${GCS_CACHE_BUCKET} ..."
    gcloud storage rsync -r "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${GCS_CACHE_BUCKET}/torch_tpu_cache" || true
    gcloud storage rsync -r "${VLLM_TORCH_COMPILE_CACHE_DIR}" "${GCS_CACHE_BUCKET}/torch_compile_cache" || true
  fi
}

# Capture a steady-state XProf trace after warmup (requires ENABLE_XPROF=1 when starting vllm serve)
capture_xprof_trace() {
  local base_url="${1:-http://127.0.0.1:8000}"
  local duration_s="${2:-10}"
  echo "[xprof] Starting ${duration_s}s steady-state trace on ${base_url} ..."
  curl -sf -X POST "${base_url}/start_profile" >/dev/null
  sleep "${duration_s}"
  curl -sf -X POST "${base_url}/stop_profile" >/dev/null
  echo "[xprof] Trace saved under ${XPROF_DIR:-${CACHE_ROOT}/xprof_traces}"
  if [ -n "${XPROF_GCS_URI:-}" ] && command -v gcloud >/dev/null 2>&1; then
    echo "[xprof] Uploading trace to ${XPROF_GCS_URI} ..."
    gcloud storage rsync -r "${XPROF_DIR:-${CACHE_ROOT}/xprof_traces}" "${XPROF_GCS_URI}"
  fi
}
