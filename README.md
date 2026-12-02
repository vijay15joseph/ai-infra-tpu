# Cloud TPU v6e (Trillium) 4×4 Serving Recipes with `vLLM-TorchTPU` — Qwen3 & Qwen3.5 / 3.6 / 3.8 Family

Production-ready, empirically validated **`vLLM-TorchTPU`** serving recipes for **Cloud TPU v6e (Trillium) `4×4` (`v6e-16`)** slices — covering **16 chips across 4 VMs** (`ct6e-standard-4t`, 4 chips / 180 vCPUs / 720 GB RAM per VM, **32 GiB HBM/chip = 512 GiB aggregate HBM**).

Built on the native PyTorch-on-TPU `vllm-torchtpu` plugin (`VLLM_PLUGINS=torchtpu`) and grounded in both official [AI-Hypercomputer/tpu-recipes](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/vLLM-TorchTPU) conventions and live benchmarks on Cloud TPU v6e (`vllm 0.32.0`, `libtpu 0.0.50`).

> **New here or launching with a coding agent?** Read [OPTIMIZATION_GUIDE.md](OPTIMIZATION_GUIDE.md) for `v6e` sharding rules, **INT8 load-time requantization (`+40%–49%` on `v6e`)**, GCS compile cache sync, XProf trace capture, [bench/concurrency_sweep.sh](bench/concurrency_sweep.sh), and [eval/accuracy_gate.sh](eval/accuracy_gate.sh).

---

## Architecture & Topology Matrix (`v6e 4×4` = 4 VMs × 4 Chips = 512 GiB HBM)

> **Core `v6e 4×4` Design Principle:** Keep Tensor Parallelism (`TP`) **intra-host** (`TP=1` or `TP=4`) and scale horizontally via native **Multi-Host Data Parallelism (`--data-parallel-size`)** for every model ≤35B so decode never pays cross-host ICI latency. Reserve cross-host **`TP=16 + EP=16`** (`--nnodes=4` or GKE `LeaderWorkerSet`) strictly for **`Qwen3.5-397B-A17B-FP8`**.

| Model | Architecture & Weights | `4×4` Parallelism | Replicas on `4×4` | Weights / Chip | Free HBM / Chip | Target Context (`--max-model-len`) | KV Dtype | Recipe |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen3.5-0.8B`** | Dense Hybrid (`~1.6 GiB` BF16) | `TP=1, DP=16` (`4/VM`) | **16** | `~1.6 GiB` | `~27 GiB` | `131,072` – `262,144` | `auto` (BF16) | [recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-0.8b/serve-v6e-4x4.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-0.8b/serve-v6e-4x4.sh) |
| **`Qwen/Qwen3.5-9B`** | Dense Hybrid (`~18 GiB` BF16) | **`TP=4, DP=4`** (`262K`) or `TP=1, DP=16` (`≤64K`) | **4** or **16** | `~4.5 GiB` (`TP=4`) / `~18 GiB` (`TP=1`) | `~24.5 GiB` / `~11 GiB` | **`262,144`** (`TP=4`) / `65,536` (`TP=1`) | `fp8` | [recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-9b/serve-v6e-4x4.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-9b/serve-v6e-4x4.sh) |
| **`Qwen3.5-27B` / `Qwen3.6-27B` / `Qwen3.8-27B`** | Dense Hybrid Gated-DeltaNet (`~54 GiB` BF16) | **`TP=4, DP=4`** (`1/VM`) | **4** | `~13.5 GiB` | `~15.5 GiB` | `131,072` (`auto` KV) – **`262,144`** (`fp8` KV) | `auto` (≤128K) / `fp8` (262K) | [recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-27b-262k/serve-v6e-4x4.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-27b-262k/serve-v6e-4x4.sh) |
| **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** | MoE BF16, 128E/8A (`~61 GiB` BF16) | **`TP=4, EP=4, DP=4`** (`1/VM`) | **4** | `~15.3 GiB` | `~13.5 GiB` | **`65,536`** (native max) | `fp8` | [recipes/inference/v6e/inference/vllm/torch-tpu/qwen3-omni-30b-a3b/serve-v6e-4x4.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3-omni-30b-a3b/serve-v6e-4x4.sh) |
| **`Qwen/Qwen3.5-35B-A3B-FP8`** *(or BF16)* | MoE Hybrid (`~35 GiB` FP8 / `~70 GiB` BF16) | **`TP=4, EP=4, DP=4`** (`1/VM`) | **4** | `~8.8 GiB` (FP8) | `~20 GiB` (FP8) | `131,072` – **`262,144`** | `fp8` | [recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-35b-a3b/serve-v6e-4x4.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-35b-a3b/serve-v6e-4x4.sh) |
| **`Qwen/Qwen3.5-397B-A17B-FP8`** | Large MoE Hybrid (`378.26 GiB` FP8) | **`TP=16, EP=16`** (`--nnodes=4` or LWS) | **1** | **`23.64 GiB`** | **`~5.8 GiB`** | `65,536` (`c=16`) – `131,072` (`c=8`) | `fp8` (mandatory) | [serve-v6e-4x4-mp.sh](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-397b-a17b-fp8/serve-v6e-4x4-mp.sh) & [gke-lws-v6e-4x4.yaml](recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-397b-a17b-fp8/gke-lws-v6e-4x4.yaml) |

---

## Live Validation Results on Cloud TPU v6e (`vllm 0.32.0`, `libtpu 0.0.50`)

All 5 single-host recipes (`TP=1/4` on a 4-chip `ct6e-standard-4t` host of a `v6e-16` `4×4` slice) were empirically validated end-to-end with `/health`, `/v1/completions`, and `vllm bench serve` long-context workloads:

### 1. Recipe Startup & `262K` Prefix-Caching Validation (1 Host = 4× v6e Chips)

| Model | Validated Config | Startup Time | `32K:128` (`c=2`) Out tok/s | `32K:128` (`c=2`) Total tok/s | TTFT p50 | TPOT p50 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3.5-0.8B`** | `TP=1, DP=4`, `max_len=131K`, `auto` KV, prefix caching | 473 s | 61.39 | 15,776.5 | 3,672.4 ms | **3.74 ms** | **PASSED** |
| **`Qwen/Qwen3.5-9B`** | `TP=4, DP=1`, **`max_len=262K`**, `fp8` KV, prefix caching | 539 s | 72.62 | 18,663.3 | 2,669.9 ms | **5.92 ms** | **PASSED** |
| **`Qwen/Qwen3.5-27B`** | `TP=4, DP=1`, **`max_len=262K`**, `fp8` KV, prefix caching | 650 s | 39.25 | 10,087.1 | 4,173.1 ms | **18.22 ms** | **PASSED** |
| **`Qwen/Qwen3.5-35B-A3B-FP8`** | `TP=4, EP=4`, **`max_len=262K`**, `fp8` KV, prefix caching | 897 s | 49.28 | 12,665.0 | 3,478.1 ms | **10.76 ms** | **PASSED** |
| **`Qwen/Qwen3.5-397B-A17B-FP8`** | `TP=16, EP=16` (`--nnodes=4` / LWS), `max_len=65K`, `fp8` | — | — | — | — | — | HBM Verified (`23.64 GiB/chip`); requires 4-host launch |

### 2. Full Long-Context Sweep Peaks (`32K / 64K / 128K`, `OSL=1024`, `c=1..16`, Per 4-Chip VM)

| Model | Workload | Untuned Baseline (`4× v6e`) | Tuned `vLLM-TorchTPU` (`4× v6e`) | Speedup | Est. `4×4` Slice Aggregate (`DP=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3.5-35B-A3B-FP8`** | `32K:1K c=16` | 428.68 out tok/s | **531.18 out tok/s** | **+23.9%** | `~2,125 out tok/s` |
| | `64K:1K c=16` | 246.65 out tok/s | **305.10 out tok/s** | **+23.7%** | `~1,220 out tok/s` |
| | `128K:1K c=8` | 115.96 out tok/s | **144.54 out tok/s** | **+24.6%** | `~578 out tok/s` |
| | `128K:1K c=16` | 123.66 out tok/s (`113.2 ms` ITL) | **142.86 out tok/s** (**`22.4 ms` ITL**) | **+15.5% / 5.06× lower ITL** | `~571 out tok/s` |
| **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** | `32K:1K c=16` | 394.00 out tok/s | **448.69 out tok/s** | **+13.9%** | `~1,795 out tok/s` |
| | `63K:1K c=8` | 177.83 out tok/s | **194.46 out tok/s** | **+9.4%** | `~778 out tok/s` |
| **`Qwen/Qwen3.5-27B`** *(Dense Hybrid)* | `32K:1K c=16` | **382.50 out tok/s** (`auto` KV) | 352.72 out tok/s (`fp8` KV) | `-7.8%` *(Keep `auto` KV ≤128K)* | `~1,530 out tok/s` |
| | `128K:1K c=8` | **95.73 out tok/s** (`auto` KV) | 89.53 out tok/s (`fp8` KV) | `-6.5%` *(Keep `auto` KV ≤128K)* | `~383 out tok/s` |

### 3. MoE Sharding Crossover (`Qwen/Qwen3.5-35B-A3B-FP8` on `4× v6e`): `TP=4, EP=4` vs. `TP=1, DP=4, EP=4`

| Workload (`ISL:OSL`) | `MODE=tp4-ep4` (`TP=4, EP=4`) Out tok/s | `MODE=dp4-ep4` (`TP=1, DP=4, EP=4`) Out tok/s | Delta | `tp4-ep4` TTFT p50 | `dp4-ep4` TTFT p50 | `tp4-ep4` TPOT p50 | `dp4-ep4` TPOT p50 | Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`32K:1K c=1`** | **115.76** | 36.86 | `-68.2%` | **1,283.5 ms** | 6,256.3 ms | **7.39 ms** | 21.02 ms | `tp4-ep4` |
| **`32K:1K c=16`** | **531.18** | 358.70 | `-32.5%` | **4,342.5 ms** | 10,598.3 ms | **25.71 ms** | 34.08 ms | `tp4-ep4` |
| **`64K:1K c=16`** | **305.10** | 265.47 | `-13.0%` | **6,961.8 ms** | 18,801.7 ms | 44.77 ms | **41.19 ms** | `tp4-ep4` (thru) / `dp4-ep4` (TPOT) |
| **`32K:1K c=32`** | — | **539.99** | **New High** | — | 20,497.1 ms | — | 38.93 ms | **`dp4-ep4`** (`c ≥ 32` per VM) |

> **Rule:** Use `MODE=tp4-ep4` (default) for `c=1..16` per VM & latency-sensitive long prompts (`2.4×–4.9×` faster TTFT). Switch to `MODE=dp4-ep4` when driving `c ≥ 32–64+` per VM (`c ≥ 128–256` across `4×4`).

### 4. INT8 Load-Time Requantization Uplift on TPU `v6e` (`Qwen/Qwen3.5-35B-A3B-FP8`, `TP=4, EP=4`)

Because Cloud TPU `v6e` delivers `1,836 TOPs` in INT8 (`2×` BF16/FP8 `918 TFLOPs`), enabling `INT8_REQUANTIZE=1` (`ENABLE_QUANTIZED_MATMUL_KERNEL=1`, `REQUANTIZE_WEIGHT_DTYPE=int8`, `REQUANTIZE_BLOCK_SIZE=128` — now default in `qwen3.5-35b-a3b/serve-v6e-4x4.sh`) delivered **`+39.9%` to `+48.9%`** over FP8 (`+73%` to `+84%` over untuned):

| Workload (`ISL:OSL`) | `v6e` Untuned | `v6e` Tuned FP8 | **`v6e` Tuned INT8** | INT8 vs. FP8 | `v6e` INT8 TTFT / TPOT | Est. `4×4` Slice (`DP=4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K:1K c=1`** | — | 115.76 out tok/s | **171.83 out tok/s** | **+48.4%** | **817 ms / 4.34 ms** | `~687 out tok/s` |
| **`32K:1K c=16`** | 428.68 out tok/s | 531.18 out tok/s | **743.37 out tok/s** | **+39.9%** | **2,923 ms / 17.20 ms** | **`~2,973 out tok/s`** |
| **`64K:1K c=16`** | 246.65 out tok/s | 305.10 out tok/s | **454.16 out tok/s** | **+48.9%** | **4,375 ms / 30.45 ms** | **`~1,817 out tok/s`** |

### 5. Post-Training / RL: SkyRL (`skyrl-tx` JAX Backend) on `Qwen/Qwen3-8B` (`4× v6e`)

- **Recipe:** [recipes/post-training/v6e/skyrl/qwen3-8b/run-skyrl-jax-v6e.sh](recipes/post-training/v6e/skyrl/qwen3-8b/run-skyrl-jax-v6e.sh)
- **Live `4× v6e` Validation (`TP=4`, LoRA rank 16, `shard_attention_heads=true`, `--xla_tpu_scoped_vmem_limit_kib=49152`):**
  - Model load + LoRA client init: `108.70 s` across 4 `v6e` chips (`TpuDevice(id=0..3)`).
  - Step 1 (JIT compile): `12.411 s`.
  - **Steady-state RL update (`forward_backward` + Adam `optim_step`, Steps 2–5):** **`0.140 s / step` avg (`7.14 steps/sec`)**.
  - Live post-update rollout sampling verified mathematically accurate (`17 * 24 = 408`, `19 * 17 = 323`, `22 * 27 = 594`).

### 6. AgentX-Style Multi-Turn Prefix-Caching Benchmark (`Qwen/Qwen3.5-35B-A3B-FP8` INT8 on `4× v6e`)

- **Runner:** [bench/agentx_bench.sh](bench/agentx_bench.sh) (supports both `MODE=prefix-rep` and `MODE=aiperf` for official SemiAnalysis `semianalysisai/cc-traces-weka-062126-256k` traces).
- **2-Turn Prefix-Cache Verification (`44.8K` tokens):** Turn 1 cold `1,632.9 ms` (`0%` cached) → Turn 2 cached **`142.6 ms`** (`44,800 / 44,816` = **`100.0%` hit**, **`11.45×` faster**).

| AgentX Cell (`~90.6%` Prefix Reuse, `4× v6e` INT8) | Completed / Failed | Total tok/s | vs. Uncached INT8 | ITL p50 | TPOT p50 | Est. `4×4` Slice (`DP=4`, sticky routing) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`32K` (`29.7K` cached + `3.1K` new), `c=16`** | 32 / 0 | **36,856.7** | **1.50×** | **9.00 ms** | 20.59 ms | `~147,427 tot tok/s` |
| **`64K` (`59.4K` cached + `6.1K` new), `c=16`** | 32 / 0 | **54,227.6** | **1.84×** | **12.80 ms** | **28.21 ms** | **`~216,910 tot tok/s`** |
| **`32K` (`29.7K` cached + `3.1K` new), `c=32`** | 64 / 0 | **47,432.7** | — | **16.39 ms** | 33.10 ms | **`~189,730 tot tok/s`** |

---

## Real-World `v6e` & `vLLM-TorchTPU` Gotchas Solved in These Recipes

1. **`TP=2` is NOT supported on TPU `v6e` (`ct6e-standard-4t`):**
   Live validation caught `RuntimeError: No TPU topology found for count: 2` from `torch_tpu._internal.utils.hardware.get_tpu_topology`. Valid intra-host `TP` sizes on a 4-chip `v6e` VM are **`TP=1`** and **`TP=4`** (`TP=16` across 4 VMs).
2. **`--mamba-cache-mode align` version compatibility:**
   Present in some `v0.29.0`/upstream builds but absent in `vllm 0.32.0`. All hybrid scripts call `detect_mamba_cache_flags` from [common/env-v6e.sh](common/env-v6e.sh) to auto-detect CLI support safely.
3. **Persistent compilation cache env var (`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`):**
   `vllm-torchtpu` does **not** read `VLLM_XLA_CACHE_PATH`. [common/env-v6e.sh](common/env-v6e.sh) sets `TORCH_TPU_TIER2_COMPILATION_CACHE=tpu_tier2_cache` and `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` instead.
4. **Dense Hybrid (`27B`) vs. MoE (`30B-A3B`, `35B-A3B`) KV cache rule:**
   - **MoE models:** Always enable `--enable-expert-parallel --enable-ep-weight-filter --kv-cache-dtype fp8 --block-size 256 --async-scheduling` (`+13.9%` to `+23.9%` faster).
   - **Dense Hybrid Gated-DeltaNet (`27B`):** Use `MODE=128k-throughput` (`--kv-cache-dtype auto`) for peak throughput at `<=128K`, and `MODE=262k` (`--kv-cache-dtype fp8`) when serving full `262,144`-token contexts.
5. **Disk / `/dev/shm` sizing:**
   Standard `ct6e-standard-4t` VMs have a `97 GiB` root disk and `~355 GiB` `/dev/shm` tmpfs. Models ≤35B run cleanly out of `/dev/shm` (clear stale caches between model swaps). **`Qwen3.5-397B-A17B-FP8`** (`378.26 GiB` safetensors) requires `>=600 GiB` Hyperdisk per VM (`CACHE_ROOT=/data`).
6. **Do NOT enable experimental `tpu7x` Fused MoE flags on TPU `v6e` (Empirically A/B Tested):**
   Live A/B benchmarking on `Qwen/Qwen3.5-35B-A3B-FP8` (`4× v6e`, `TP=4, EP=4`, `vllm 0.32.0`) proved the default SparseCore EP path (`USE_MOE_SPARSE_CORE=1`) is **6%–21% faster** than enabling `USE_MOE_FUSED_EP_KERNEL=1` + `TPU_MOE_SKIP_PADDED_TOKENS=1` + `TPU_MOE_FP8_ALL_GATHER=1`:
   - `32K:1K c=1`: **`115.76` vs. `91.11 out tok/s`** (`-21.3%` regression, TPOT `7.39 → 8.97 ms`)
   - `32K:1K c=16`: **`531.18` vs. `464.07 out tok/s`** (`-12.6%` regression, ITL `12.35 → 14.79 ms`)
   - `64K:1K c=16`: **`305.10` vs. `286.71 out tok/s`** (`-6.0%` regression)
   - Additionally on `v6e` (`vllm 0.32.0`): `MOE_FUSED_EP_KERNEL_IMPL=adaptive` requires TPU generation `>= 7` (Ironwood only), `FUSED_MOE_DECODE_KERNEL=1` hits an upstream assertion in `fused_moe_decode.py` without speculative decoding, and `ENABLE_QUANTIZED_MATMUL_KERNEL=1` requires `REQUANTIZE_BLOCK_SIZE`.

---

## Quick Start

### Single-Host Test (1 VM = 4× v6e Chips)
```bash
export HF_TOKEN="<YOUR_HF_TOKEN>"
NUM_HOSTS=1 ./recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-35b-a3b/serve-v6e-4x4.sh
```

### Full `v6e 4×4` Slice (4 VMs = 16× v6e Chips, Native `mp` Backend — No Ray Required)
Run on each of the 4 VMs (`HOST_RANK=0, 1, 2, 3`), setting `MASTER_ADDR` to Worker 0's internal IP:
```bash
export HF_TOKEN="<YOUR_HF_TOKEN>"
# Example: Qwen3.6-27B @ 262K context (TP=4, DP=4 across all 4 VMs)
MODEL_ID="Qwen/Qwen3.6-27B" HOST_RANK=0 MASTER_ADDR="10.x.x.x" ./recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-27b-262k/serve-v6e-4x4.sh
```

### `Qwen3.5-397B-A17B-FP8` on `v6e 4×4` (`TP=16 + EP=16`)
- **GCE TPU VMs (native `mp`, `--nnodes=4`):**
  ```bash
  export HF_TOKEN="<YOUR_HF_TOKEN>"
  CACHE_ROOT=/data HOST_RANK=0 MASTER_ADDR="10.x.x.x" ./recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-397b-a17b-fp8/serve-v6e-4x4-mp.sh
  ```
- **GKE (`LeaderWorkerSet` + Ray):**
  ```bash
  kubectl apply -f recipes/inference/v6e/inference/vllm/torch-tpu/qwen3.5-397b-a17b-fp8/gke-lws-v6e-4x4.yaml
  ```

---

## References
- [Cloud TPU v6e (Trillium) Documentation](https://docs.cloud.google.com/tpu/docs/v6e)
- [vLLM-TorchTPU Repository](https://github.com/vllm-project/vllm-torchtpu) & [Multi-Host Serving Guide](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/multihost.md)
- [AI-Hypercomputer/tpu-recipes (Trillium vLLM-TorchTPU)](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/vLLM-TorchTPU)
