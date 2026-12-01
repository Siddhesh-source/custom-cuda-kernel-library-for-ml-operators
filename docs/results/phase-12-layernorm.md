# Phase 12: Layernorm at the DRAM ceiling, and fused residual + bias

**Date:** 2026-12-01 (final run)
**Outcome:** four layernorm algorithms (TWO_PASS, WELFORD, WARP_PER_ROW, VECTORIZED) and a fused residual + bias layernorm, in FP32, FP16 and BF16, with AUTO dispatch.
- The ladder reaches **16.2x over the two-pass baseline**. Large tensors run at **95–98% of the measured DRAM bandwidth**.
- **FP32 layernorm beats torch.compile (max-autotune) on 38 of 38 shapes**, and FP16 on 37 of 38.
- **Fused residual layernorm beats PyTorch eager on 113 of 114 shape × dtype pairs** (median 1.92x, up to 14.5x) and torch.compile on 106 of 114.
- All tests and all four compute-sanitizer tools are clean.

## Environment

- **Run:** Kaggle session `isiddhesh3011/ccml-layernorm-retry-dec01`, payload commit `d7ff0c592463`.
- **Hardware and software:** Tesla T4 (sm_75), driver 580.178.04, CUDA 13.0, torch 2.11.0+cu130.
- **Measured peaks this session** (`peaks_layernorm.json`): DRAM copy 227.3 GB/s (320.1 theoretical), FP32 7.88 TFLOPS.
- **Telemetry:** NVML, recorded per row. No other compute processes were on the GPU.
- **Data:** [`results/sm_75/layernorm_variants/`](../../results/sm_75/layernorm_variants/): `layernorm.csv`, `layernorm_residual.csv`, `torch_layernorm.csv`, `torch_layernorm_residual.csv`, `env_layernorm.txt`.
- **Regression for this payload:** [`results/sm_75/final_sanitize/`](../../results/sm_75/final_sanitize/).
- **Profiler counters** come from the local RTX 3050 A (sm_89) ([`profiles/sm_89/layernorm/`](../../profiles/sm_89/layernorm/)), because Kaggle blocks counter access.
- The earlier layernorm runs (`e0c9d85`, `29e38c6`, `830443a`) are filed in the [run ledger](kaggle-run-ledger.md). Every number here is from the final session.

## What was built

| Step | Variant | One change | Log entry |
|---|---|---|---|
| Baseline | `CCML_LAYERNORM_TWO_PASS` | block per row, FP64 accumulation | – |
| 1 | `CCML_LAYERNORM_WELFORD` | single-pass Welford in FP32 on pivot-shifted data; no FP64 | [9](../optimization-log.md#9-layernorm-single-pass-welford-in-fp32-on-pivot-shifted-data-ccml_layernorm_welford) |
| 2 | `CCML_LAYERNORM_WARP_PER_ROW` | one warp per row, row held in registers, shuffle reductions | [10](../optimization-log.md#10-layernorm-warp-per-row-row-resident-in-registers-ccml_layernorm_warp_per_row) |
| 3 | `CCML_LAYERNORM_VECTORIZED` | 128-bit loads and stores on warp-per-row | [11](../optimization-log.md#11-layernorm-128-bit-loads-and-stores-on-warp-per-row-ccml_layernorm_vectorized) |
| F2 | `ccml_layernorm_residual_<dtype>` | `y = LN(x + residual + bias)` in one pass, also writes the sum | [12](../optimization-log.md#12-layernorm-fused-residual--bias-enhancement-f2-ccml_layernorm_residual_dtype) |
| S4 | AUTO | WARP_PER_ROW ≤ 256 cols, VECTORIZED ≤ 1024, WELFORD above | `src/layernorm/layernorm.cu` |

## Verbatim results

- Final regression (`final_sanitize/ctest.txt`): `100% tests passed, 0 tests failed out of 11`.
- Binding tests: 82 passed.
- compute-sanitizer: memcheck, racecheck, initcheck and synccheck **clean on all suites**. The one exception is the deliberate out-of-memory test in `infrastructure`.
- `layernorm.csv`: **620 PASS**, 172 NOT_RUN (a variant's documented refusal, e.g. WARP_PER_ROW past its register limit).
- `layernorm_residual.csv`: **677 PASS**, 83 NOT_RUN.
- Every baseline row passed: 594 plain and 380 residual.
- A NOT_RUN row carries no timing.

## The ladder (512 × 768, FP16, warm)

| Rung | Median µs | Step | Cumulative | % of measured BW |
|---|---|---|---|---|
| two_pass | 102.66 | – | 1.0x | 6.8% |
| welford | 17.65 | **5.82x** | 5.8x | 39.3% |
| warp_per_row | 10.11 | 1.75x | 10.2x | 68.6% |
| vectorized | **6.32** | 1.60x | **16.2x** | **109.7%** |

Source: [`results/sm_75/report/ladders.csv`](../../results/sm_75/report/ladders.csv). The bandwidth exceeds 100% because a 512 × 768 tensor is L2-resident.

**Why it works (Nsight Compute, sm_89):**
- **TWO_PASS is FP64-bound**: the FP64 pipe is 87% busy while DRAM sits at 13%. WELFORD removes all FP64 work and reaches 77% DRAM throughput. This answers the roadmap's open question about the cost of FP64 accumulation: on GPUs with throttled FP64 it costs 4–11x, and the pivot shift keeps the same accuracy class in FP32.
- **Vectorization halves the instruction count**, from 1.95 M to 1.02 M.

## Best variant per hidden size: GB/s and % of DRAM peak (warm)

| Hidden | Best variant | FP32 at 8192 rows | FP16 at 8192 rows | BF16 at 8192 rows |
|---|---|---|---|---|
| 768 | vectorized | 221.8 GB/s (**97.6%**) | 216.2 GB/s (**95.1%**) | 215.6 GB/s (**94.8%**) |
| 1024 | vectorized | 222.7 GB/s (**98.0%**) | 220.1 GB/s (**96.8%**) | 218.9 GB/s (**96.3%**) |
| 2048 | welford | 230.8 GB/s (**101.5%**) | 151.1 GB/s (66.5%) | 145.2 GB/s (63.9%) |
| 4096 | welford | 182.6 GB/s (80.3%) | 136.0 GB/s (59.8%) | 125.3 GB/s (55.1%) |

Source: best passing `ccml` row per `(dtype, tag)` in `layernorm.csv`. This table matches the AUTO buckets that `830443a` chose: vectorized up to 1024 columns, Welford above.

## Head to head against PyTorch, torch.compile and Triton

Same session, same shapes, warm L2. A win needs non-overlapping 95% CIs. Source: [`results/sm_75/report/shapes.csv`](../../results/sm_75/report/shapes.csv).

| Kernel | Baseline | FP32 | FP16 | BF16 | Total wins | Median speedup | Best |
|---|---|---|---|---|---|---|---|
| layernorm | torch.compile | **38/38** (2.29x) | **37/38** (2.33x) | 20/38 (1.01x)\* | **95/114** | 1.92x | **7.13x** (FP32) |
| layernorm | PyTorch eager | **36/38** (2.02x) | 30/38 (1.82x) | 20/38 (1.01x) | 86/114 | 1.72x | **57.8x** |
| layernorm | Triton | 24/38 (1.28x) | 23/38 (1.34x) | 15/38 (0.91x) | 62/114 | 1.13x | 5.06x |
| residual layernorm | PyTorch eager | **38/38** (2.13x) | **38/38** (2.61x) | **37/38** (1.62x) | **113/114** | 1.92x | **14.5x** |
| residual layernorm | torch.compile | 34/38 (1.64x) | 35/38 (1.69x) | **37/38** (1.63x) | **106/114** | 1.65x | **6.32x** |
| residual layernorm | ccml separate | 19/38 (1.03x) | 32/38 (1.21x) | 32/38 (1.17x) | 83/114 | 1.16x | 1.86x |

\* On 14 of the 38 BF16 shapes the torch.compile time equals the eager time exactly, which suggests Inductor fell back to eager for BF16.

Representative rows (FP16):

| Shape | ccml | µs | Baseline | µs | Speedup |
|---|---|---|---|---|---|
| h1024 × 1 row | vectorized | 6.08 | PyTorch eager | 10.24 | **1.68x** |
| h1024 × 1 row, residual | fused_vectorized | 6.37 | PyTorch eager | 18.50 | **2.90x** |
| h1024 × 512 rows, residual | fused_vectorized | 9.41 | torch.compile | 59.44 | **6.32x** |
| 7 cols × 4096 rows, residual | fused_welford | 29.09 | PyTorch eager | 420.75 | **14.5x** |

## Fusion vs separate (reference.md §5)

Fusing the residual add and bias into the normalization saves a full write and re-read of the activation tensor.
- Median separate/fused latency: **1.21x for Welford** and **1.16x for vectorized**, on matched passing shapes.
- On sm_89 the counters show two kernels taking 34.9 µs + 36.6 µs collapsing into one 18.6 µs kernel.

![Layernorm fusion](../../results/sm_75/plots/layernorm_fusion.png)
![Layernorm bandwidth FP16](../../results/sm_75/plots/layernorm_f16.png)

## What this proves, and what it does not

**Proves:**
- On the T4, a hand-written layernorm reaches the DRAM ceiling for hidden sizes 768–1024 in all three dtypes.
- It beats torch.compile's generated kernel on nearly every FP32 and FP16 shape.
- The fused residual variant beats PyTorch everywhere but one shape.

**Does not prove:**
- **BF16 plain layernorm** is at parity with the baselines (median 1.01x), not ahead.
- **Triton** keeps 44 of 114 pairs, mostly large BF16 tensors.
- **Hidden 2048–4096 in 16-bit** reaches 55–66% of DRAM peak. These widths run the Welford kernel, which does not use 128-bit access.
- The fused residual kernel loses 7 of 114 pairs to torch.compile, including the odd 1-column shape.
- Timings are T4-only and counters sm_89-only. Clocks were recorded, not locked.

## Reproduce

```sh
python scripts/report_comparisons.py      # shapes.csv, counts.csv, ladders.csv
python scripts/plots.py                   # layernorm figures
python cloud/kaggle/kaggle_run.py --jobs layernorm --any-gpu   # fresh GPU session
```
