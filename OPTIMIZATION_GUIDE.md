# Cloud TPU v6e (`4×4`) `vLLM-TorchTPU` Optimization Guide

> **For Engineers & Coding Agents:** Read this file before modifying launch flags, sharding topologies, or benchmark harnesses in `ai-infra-tpu`. Every rule below is empirically verified on Cloud TPU v6e (Trillium, `ct6e-standard-4t`, `32 GiB` HBM/chip, `vllm 0.32.0`, `libtpu 0.0.50`).

---

## 1. Hard `v6e` Hardware & Sharding Rules (Do Not Violate)

1. **Valid Intra-Host `TP` Sizes on `ct6e-standard-4t` (4 chips/VM):**
   - **Valid:** `TP=1` and `TP=4`.
   - **INVALID:** `TP=2` raises `RuntimeError: No TPU topology found for count: 2` in `torch_tpu`.
2. **Keep `TP` Intra-Host Whenever Possible:**
   - Never stretch `TP=16` across all 4 hosts for models ≤35B. Keep `TP=1` or `TP=4` inside each 4-chip VM and scale horizontally across the 4 VMs with `--data-parallel-size`.
   - For **`Qwen3.5-397B-A17B-FP8`** (`378.26 GiB`, `23.64 GiB/chip` across 16 chips):
     - **High-concurrency throughput (`MODE=dp4-ep16`, default):** `TP=4, DP=4, EP=16` — keeps Attention `TP=4` strictly intra-host while sharding experts across all 16 chips.
     - **Long-context `128K–262K` low-`c` prefill (`MODE=pp4-tp4`):** `PP=4, TP=4` — avoids cross-host `TP=16` ICI saturation.
     - **Fallback (`MODE=tp16-ep16`):** `TP=16, EP=16` (`--nnodes=4`).
     - **Pre-validation tip (1/4-depth layer proxy):** When 4-host capacity is scarce, validate per-chip HBM fit and kernel speed on a single 4-chip host using a 1/4-depth layer slice of the checkpoint before the 4-host reservation starts.
3. **MoE Sharding Crossover (`Qwen3.5-35B-A3B-FP8` on `4× v6e`):**
   - **`c = 1..16` per VM (latency-sensitive or `32K–128K` long prompts):** Use **`MODE=tp4-ep4`** (`TP=4, EP=4` per VM → `531.18 out tok/s`, `4.34 s` TTFT at `32K c=16`; `2.4×–4.9×` faster TTFT than `DP=4`).
   - **`c ≥ 32–64+` per VM (`c ≥ 128–256` across `4×4`):** Use **`MODE=dp4-ep4`** (`TP=1, DP=4, EP=4` per VM → **`539.99 out tok/s`** at `32K c=32`, and lower `64K c=16` TPOT: `41.19` vs. `44.77 ms`).
4. **KV Cache Dtype Rule:**
   - **MoE models (`Qwen3.5-35B-A3B`, `Qwen3-Omni-30B-A3B`, `Qwen3.5-397B`) & `262K` context:** Always use `--kv-cache-dtype fp8 --block-size 256 --async-scheduling`.
   - **Dense Hybrid Gated-DeltaNet (`Qwen3.5/3.6/3.8-27B`) at `≤128K`:** Use `MODE=128k-throughput` (`--kv-cache-dtype auto --block-size 128 --max-num-batched-tokens 16384`) — empirically **`+6.3% to +7.8%` faster** than FP8 KV.
5. **8-Bit Weight Quantization on TPU `v6e` (INT8 vs. FP8 — Live-Validated `+40%–49%` Gain!):**
   - TPU `v6e` delivers **`918 TFLOPs` in BF16 and FP8**, and **`1,836 TOPs` (`2×`) in INT8**.
   - Enabling `ENABLE_QUANTIZED_MATMUL_KERNEL=1`, `REQUANTIZE_WEIGHT_DTYPE=int8`, `REQUANTIZE_BLOCK_SIZE=128` (`INT8_REQUANTIZE=1`, now default on `Qwen3.5-35B-A3B-FP8`) delivered **`+39.9%` to `+48.9%`** live speedup on `v6e` (`531.18 → 743.37 out tok/s` at `32K c=16`, `305.10 → 454.16 out tok/s` at `64K c=16`).
6. **Do NOT Enable Experimental `tpu7x` Fused MoE Flags on `v6e`:**
   - Default `USE_MOE_SPARSE_CORE=1` is **6%–21% faster** on `v6e` than `USE_MOE_FUSED_EP_KERNEL=1 + TPU_MOE_SKIP_PADDED_TOKENS=1 + TPU_MOE_FP8_ALL_GATHER=1`.
   - `MOE_FUSED_EP_KERNEL_IMPL=adaptive` requires TPU generation `>= 7`.

---

## 2. Caching, Warmup, & Zero-Recompilation Rules

1. **Use Tier-3 Compilation Cache (Not `VLLM_XLA_CACHE_PATH`):**
   - `vllm-torchtpu` reads `TORCH_TPU_TIER2_COMPILATION_CACHE=tpu_tier2_cache` and `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` (it does **not** read `VLLM_XLA_CACHE_PATH`).
2. **Sync Compilation Caches to GCS for Fast Restarts (`~15 min → ~15 s`):**
   ```bash
   export GCS_CACHE_BUCKET="gs://<your-regional-bucket>/v6e-compile-cache"
   ```
   `common/env-v6e.sh` automatically pulls cached graphs on startup and syncs newly compiled graphs back on exit via `gcloud storage rsync`.
3. **Warmup & Recompilation Guard:**
   - Always exclude the first 1–2 warmup requests from latency/throughput metrics.
   - During long soak tests, set `VLLM_XLA_CHECK_RECOMPILATION=1` after warmup to assert zero unexpected graph recompilations.
4. **Disk Hygiene:**
   - Never cache models on the `97 GiB` root disk. Use `/dev/shm` (`355 GiB` tmpfs) for models ≤35B, and mount a `>=600 GiB` Hyperdisk at `/data` (`CACHE_ROOT=/data`) for `Qwen3.5-397B-A17B-FP8`.

---

## 3. Closed-Loop XProf Profiling Workflow

Enable steady-state profiling on any recipe without changing serving flags:
```bash
export ENABLE_XPROF=1
export XPROF_DIR="/dev/shm/xprof_traces"
export XPROF_GCS_URI="gs://<your-bucket>/xprof/$(date +%Y%m%d-%H%M%S)"
```
Once the server is warmed up under steady-state load, trigger a short capture (5–10 seconds):
```bash
source common/env-v6e.sh
capture_xprof_trace "http://127.0.0.1:8000" 10
```
Inspect the trace in XProf / TensorBoard to verify whether step time is bound by **HBM bandwidth**, **MXU compute**, **SparseCore MoE**, or **ICI collectives** before sweeping compiler flags.

---

## 4. Mandatory Accuracy Gate Before Promoting Any Speedup

Never promote a throughput optimization without verifying output quality parity (`≤ 1.0%` degradation vs. BF16/H100 baseline):
```bash
./eval/accuracy_gate.sh "http://127.0.0.1:8000" "Qwen/Qwen3.5-35B-A3B-FP8"
```
Validates:
1. **Long-context Needle-in-a-Haystack (`NIAH`)** at `32K` / `64K` / `128K`.
2. **Reasoning & Knowledge (`gsm8k`, `mmlu_pro`)** via `lm-eval` (when installed).
3. **Tool-call JSON validity (`≥ 99%`)** for agentic deployments.
