#!/usr/bin/env bash
# Lightweight Accuracy Parity Gate (Long-Context NIAH + optional lm-eval GSM8K/MMLU-Pro)
# Run after any performance tuning change before promoting to production baseline.
#
# Usage:
#   ./eval/accuracy_gate.sh http://127.0.0.1:8000 Qwen/Qwen3.5-35B-A3B-FP8 [32768]
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
MODEL_ID="${2:?Usage: $0 <BASE_URL> <MODEL_ID> [NIAH_CONTEXT_CHARS]}"
NIAH_CHARS="${3:-120000}"   # ~32K tokens of haystack text (~4 chars/token)

echo "=== [1/2] Long-Context Needle-in-a-Haystack (NIAH) Check (~${NIAH_CHARS} chars) ==="
python3 - "${BASE_URL}" "${MODEL_ID}" "${NIAH_CHARS}" << 'EOF'
import json, sys, urllib.request

base_url, model_id, target_chars = sys.argv[1], sys.argv[2], int(sys.argv[3])
needle_code = "ALPHA-7492-TRILLIUM"
filler = "The quick brown fox jumps over the lazy dog in a serene mountain valley. "
half = (target_chars // 2) // len(filler)
haystack = (filler * half) + f"\nIMPORTANT SECRET CODE: {needle_code}.\n" + (filler * half)
prompt = haystack + "\nQuestion: What is the IMPORTANT SECRET CODE mentioned above? Answer with the exact code only:\nAnswer:"

payload = json.dumps({
    "model": model_id,
    "prompt": prompt,
    "max_tokens": 256,
    "temperature": 0.0,
}).encode()

req = urllib.request.Request(
    f"{base_url}/v1/completions",
    data=payload,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=300) as resp:
    data = json.loads(resp.read().decode())

text = data["choices"][0]["text"].strip()
usage = data.get("usage", {})
print(f"Prompt tokens: {usage.get('prompt_tokens')}, Output: {text!r}")
if needle_code in text:
    print("NIAH CHECK: PASSED")
else:
    print(f"NIAH CHECK: FAILED (expected {needle_code!r})")
    sys.exit(1)
EOF

echo "=== [2/2] Optional lm-eval GSM8K Check ==="
if command -v lm_eval >/dev/null 2>&1; then
  lm_eval --model local-completions \
    --model_args "model=${MODEL_ID},base_url=${BASE_URL}/v1/completions,num_concurrent=8,tokenized_requests=False" \
    --tasks gsm8k \
    --limit "${LM_EVAL_LIMIT:-100}"
else
  echo "lm_eval not installed; install with 'pip install lm-eval' to run GSM8K / MMLU-Pro parity checks."
fi
