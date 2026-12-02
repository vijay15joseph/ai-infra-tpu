#!/usr/bin/env bash
# Turnkey Long-Context Concurrency Sweep Runner (32K / 64K / 128K in, 1K out, c=1..16)
# Works against any running vLLM-TorchTPU OpenAI-compatible server endpoint.
#
# Usage:
#   ./bench/concurrency_sweep.sh http://127.0.0.1:8000 Qwen/Qwen3.5-35B-A3B-FP8 ./results/35b-int8
#   SHAPES="32768:1024,65536:1024" CONCURRENCIES="1,4,16,32" ./bench/concurrency_sweep.sh http://127.0.0.1:8000 Qwen/Qwen3.5-35B-A3B-FP8
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
MODEL_ID="${2:?Usage: $0 <BASE_URL> <MODEL_ID> [OUT_DIR]}"
OUT_DIR="${3:-./results/$(echo "${MODEL_ID}" | tr '/' '_')}"
SHAPES="${SHAPES:-32768:1024,65536:1024,131072:1024}"
CONCURRENCIES="${CONCURRENCIES:-1,2,4,8,16}"
VLLM_BIN="${VLLM_BIN:-vllm}"

mkdir -p "${OUT_DIR}"

# Important: unset TPU plugin env vars for the CPU benchmark client process
unset VLLM_PLUGINS VLLM_TARGET_DEVICE PJRT_DEVICE 2>/dev/null || true
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export VLLM_TARGET_DEVICE=cpu

IFS=',' read -r -a SHAPE_ARR <<< "${SHAPES}"
IFS=',' read -r -a CONC_ARR <<< "${CONCURRENCIES}"

SEED=42
for shape in "${SHAPE_ARR[@]}"; do
  ISL="${shape%%:*}"
  OSL="${shape##*:}"
  for C in "${CONC_ARR[@]}"; do
    # Scale prompt count with concurrency so every cell reaches steady state
    if [ "${C}" -le 1 ]; then NP=4
    elif [ "${C}" -le 2 ]; then NP=6
    elif [ "${C}" -le 4 ]; then NP=12
    elif [ "${C}" -le 8 ]; then NP=24
    else NP=32
    fi
    FNAME="isl${ISL}_osl${OSL}_c${C}.json"
    echo "=== Running ${MODEL_ID}: ${FNAME} (num_prompts=${NP}, seed=${SEED}) ==="
    "${VLLM_BIN}" bench serve \
      --backend vllm \
      --base-url "${BASE_URL}" \
      --model "${MODEL_ID}" \
      --dataset-name random \
      --random-input-len "${ISL}" \
      --random-output-len "${OSL}" \
      --num-prompts "${NP}" \
      --max-concurrency "${C}" \
      --seed "${SEED}" \
      --save-result \
      --result-dir "${OUT_DIR}" \
      --result-filename "${FNAME}"
    SEED=$((SEED + 1))
  done
done

echo "=== Sweep complete. Results saved in ${OUT_DIR} ==="
