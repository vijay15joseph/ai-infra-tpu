#!/usr/bin/env bash
# AgentX-Style Multi-Turn Prefix-Caching Benchmark Runner for Cloud TPU v6e
# Supports two modes:
#   MODE=prefix-rep (default, zero extra deps):
#     1. Runs a 2-turn 44.8K-token prefix-cache hit verification (Turn 1 cold -> Turn 2 cached).
#     2. Runs vllm bench serve --dataset-name prefix_repetition (~90.6% KV-cache reuse)
#        across 32K c=16, 64K c=16, and 32K c=32.
#   MODE=aiperf (official InferenceX AgentX trace replay):
#     Runs AIPerf against semianalysisai/cc-traces-weka-062126-256k (requires aiperf + HF_TOKEN).
#
# Server prerequisites:
#   --enable-prefix-caching --enable-prompt-tokens-details
#   TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL=1 (already set in common/env-v6e.sh)
#
# Usage:
#   ./bench/agentx_bench.sh http://127.0.0.1:8000 Qwen/Qwen3.5-35B-A3B-FP8 ./results/agentx
#   MODE=aiperf CONCURRENCY=32 DURATION_S=3600 ./bench/agentx_bench.sh http://127.0.0.1:8000 Qwen/Qwen3.5-35B-A3B-FP8
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
MODEL_ID="${2:?Usage: $0 <BASE_URL> <MODEL_ID> [OUT_DIR]}"
OUT_DIR="${3:-./results/agentx_$(echo "${MODEL_ID}" | tr '/' '_')}"
MODE="${MODE:-prefix-rep}"
VLLM_BIN="${VLLM_BIN:-vllm}"

mkdir -p "${OUT_DIR}"

# Unset TPU plugin env vars for the CPU benchmark client process
unset VLLM_PLUGINS VLLM_TARGET_DEVICE PJRT_DEVICE 2>/dev/null || true
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_TARGET_DEVICE=cpu

if [ "${MODE}" = "aiperf" ]; then
  if ! command -v aiperf >/dev/null 2>&1; then
    echo "ERROR: 'aiperf' not found in PATH. Install InferenceX AIPerf or use MODE=prefix-rep." >&2
    exit 1
  fi
  CONCURRENCY="${CONCURRENCY:-32}"
  DURATION_S="${DURATION_S:-3600}"
  DATASET="${AGENTX_DATASET:-semianalysisai/cc-traces-weka-062126-256k}"
  echo "=== Running official InferenceX AgentX via AIPerf (dataset=${DATASET}, c=${CONCURRENCY}, duration=${DURATION_S}s) ==="
  exec aiperf profile \
    --model "${MODEL_ID}" \
    --url "${BASE_URL}" \
    --endpoint-type chat \
    --streaming \
    --input-dataset "${DATASET}" \
    --concurrency "${CONCURRENCY}" \
    --benchmark-duration "${DURATION_S}" \
    --artifact-dir "${OUT_DIR}"
fi

echo "=== [1/2] 2-Turn Prefix-Cache Hit Verification (~44.8K tokens) ==="
python3 - "${BASE_URL}" "${MODEL_ID}" << 'EOF' | tee "${OUT_DIR}/cache_verify.txt"
import json, sys, time, urllib.request

base_url, model_id = sys.argv[1], sys.argv[2]
prefix = ("def process_repository_module(idx, payload):\n    return {'id': idx, 'status': 'ok', 'data': payload}\n" * 1600)
for turn, suffix in [(1, "\n# Turn 1: Summarize module 10.\n"), (2, "\n# Turn 2: Refactor module 20 for async IO.\n")]:
    t0 = time.time()
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=json.dumps({
            "model": model_id,
            "prompt": prefix + suffix,
            "max_tokens": 16,
            "temperature": 0.0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = (time.time() - t0) * 1000.0
    u = d.get("usage", {})
    pt = u.get("prompt_tokens", 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"Turn {turn}: e2e={dt:.1f}ms | prompt_tokens={pt} | cached_tokens={cached} ({(cached/pt*100 if pt else 0):.1f}% hit)")
EOF

echo "=== [2/2] Multi-Turn ~90.6% Prefix-Reuse Sweeps (32K c=16, 64K c=16, 32K c=32) ==="
run_cell() {
  local NAME="$1" PFX="$2" SFX="$3" NPFX="$4" OSL="$5" NP="$6" CONC="$7" SEED="$8"
  echo "--- Running ${NAME} (prefix=${PFX}, suffix=${SFX}, num_prefixes=${NPFX}, np=${NP}, c=${CONC}) ---"
  "${VLLM_BIN}" bench serve \
    --backend vllm \
    --base-url "${BASE_URL}" \
    --model "${MODEL_ID}" \
    --dataset-name prefix_repetition \
    --prefix-repetition-prefix-len "${PFX}" \
    --prefix-repetition-suffix-len "${SFX}" \
    --prefix-repetition-num-prefixes "${NPFX}" \
    --prefix-repetition-output-len "${OSL}" \
    --num-prompts "${NP}" \
    --max-concurrency "${CONC}" \
    --seed "${SEED}" \
    --save-result \
    --result-dir "${OUT_DIR}" \
    --result-filename "${NAME}.json"
}

run_cell "agentx_32k_c16" 29696 3072 8  1024 32 16 42
run_cell "agentx_64k_c16" 59392 6144 8  1024 32 16 43
run_cell "agentx_32k_c32" 29696 3072 16 1024 64 32 44

echo "=== AgentX prefix-caching sweep complete. Results saved in ${OUT_DIR} ==="
