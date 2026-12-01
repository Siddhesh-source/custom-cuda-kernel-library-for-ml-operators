# Beating the Vendor Where Inference Lives: Shape-Specialized and Fused CUDA Kernels for Transformer Operators on a Power-Capped Turing GPU

**Research paper draft (IEEE conference format).** The LaTeX source for Overleaf is [`docs/paper/ccml_ieee.tex`](paper/ccml_ieee.tex). Every number below comes from a committed CSV or log in this repository (see §VII). Figures are the committed T4 plots in [`results/sm_75/plots/`](../results/sm_75/plots/).

*Siddhesh K. Chaudhari, Dept. of AI&DS, Vishwakarma Institute of Technology, Pune, India* (author list to be confirmed)

---

## Abstract

Vendor libraries such as cuBLAS and cuDNN are tuned for general shapes. Transformer inference instead spends much of its time on a narrow set of shapes: decode GEMMs with one to sixteen rows, and memory-bound row-wise operators that frameworks execute as several separate kernels. We ask on which shapes and data types hand-written kernels can beat vendor and compiler baselines, and which optimizations produce the gain.

We build **ccml**, a CUDA C++ library of **22 kernel algorithms** for matrix multiplication, layer normalization and softmax, each in FP32, FP16 and BF16, behind a C ABI and a `torch.utils.cpp_extension` binding. Every optimization is one isolated step with a hypothesis written before the code, Nsight Compute evidence, and a measured verdict.

On a 70 W NVIDIA Tesla T4, across **146 shapes** drawn from GPT-2, BERT and a Llama-style 1B model, we compare against cuBLAS, cuBLASLt, cuDNN, PyTorch eager, `torch.compile` (max-autotune) and Triton. We count only wins with non-overlapping bootstrap 95% confidence intervals, and only rows that pass a float64 correctness gate. Results:
- **ccml is faster in 1,572 of 2,521 decided comparisons (62.4%).**
- **FP16 Tensor Core GEMM with split-K beats cuBLAS on 21 of 23 decode shapes**, by up to **1.69×** after clock normalization.
- **A fused scale-mask-softmax beats PyTorch eager on 96 of 96 shapes** (median **3.18×**).
- **A fused residual layer norm beats eager on 113 of 114** (median **1.92×**), and **layer norm beats `torch.compile` on all 38 FP32 shapes**.
- Row-wise kernels reach **93–111% of measured DRAM bandwidth**.
- Dropped into GPT-2, the kernels change WikiText-2 perplexity by **−0.017%**. In eager mode they are **1.04–1.13× faster** than the stock model with the same attention structure.

We also report where the library loses, and why: large FP16 GEMMs reach 0.61× of cuBLAS.

**Index Terms:** CUDA, GPU kernels, matrix multiplication, Tensor Cores, split-K, layer normalization, softmax, kernel fusion, roofline, transformer inference, performance engineering.

---

## I. Introduction

Transformer inference is dominated by three operators: dense matrix multiplication (GEMM), layer normalization and softmax. Production stacks route them to vendor libraries (cuBLAS, cuDNN) or to compiler-generated kernels (Inductor, Triton). These are tuned to perform well on average over a very wide shape space.

A deployed model, by contrast, executes a small and fixed set of shapes:
- **Decode GEMMs.** During autoregressive decoding the activation matrix has as few as one row, so a 1×N×K GEMM exposes little parallelism over the output.
- **Memory-bound row-wise operators.** Normalization and softmax are memory-bound. They are usually surrounded by elementwise operations (residual adds, bias, scaling, masking), which a framework runs as separate kernels, each with its own DRAM round trip [10].

These shapes are where a specialized kernel can win. Writing one, however, is error-prone, and performance claims for GPU kernels are easily distorted. Unchecked numerical errors, uncontrolled clocks, mean-of-few timings and cherry-picked shapes all inflate results [16]. Speedup reports that omit percent of hardware peak hide how much headroom remains [17].

This paper answers two questions with a methodology designed to resist those pitfalls:

- **RQ1.** On which target shapes and data types can hand-written kernels beat cuBLAS, cuDNN, PyTorch and `torch.compile`?
- **RQ2.** Which individual optimizations produce the gain, and what hardware mechanism explains each one?

**Contributions.**
1. **ccml**, an open CUDA C++ library of 22 kernel algorithms (matmul 11, layer norm 5, softmax 6) in FP32, FP16 and BF16. It includes three fused operators (GEMM epilogue, residual + bias + layer norm, scale + mask + softmax), a stable C ABI and a PyTorch extension with `torch.compile`-traceable custom operators.
2. **Three complete optimization ladders**, each one isolated step at a time with a pre-registered hypothesis and Nsight Compute evidence. The ladders reach **11.0×** (FP32 GEMM), **48.8×** (FP32 naive to FP16 `mma.sync`), **16.2×** (layer norm) and **8.1×** (softmax).
3. **A statistically conservative evaluation** over 146 model-derived shapes and 2,676 shape × dtype × baseline pairs, built from 13,817 timed rows that passed the float64 correctness gate. A win requires non-overlapping bootstrap 95% CIs, and the headline wins are clock-normalized.
4. **Shape-level findings**: decode GEMMs, fused row-wise operators and odd shapes are where ccml beats the vendor and compiler baselines. Large GEMMs and very wide softmax rows are where it does not.
5. **End-to-end integration** into GPT-2 small, with preserved model quality, a like-for-like latency gain, and an attribution of the remaining overhead to per-call dispatch cost.

---

## II. Background and Related Work

**Dense GEMM on GPUs.** Volkov and Demmel [1] showed that register blocking, rather than maximum occupancy, is the key to near-peak GEMM. That idea underlies modern templates such as CUTLASS [2]. Tensor Cores, introduced with Volta and extended in Turing, add matrix-multiply-accumulate instructions exposed through WMMA and `mma.sync` [3], [4]. For small-M shapes, splitting the reduction dimension across thread blocks (split-K), or the more general Stream-K decomposition [5], restores parallelism that output tiling cannot provide.

**Normalization and softmax.** Layer normalization [6] needs a mean and variance per row. Welford's single-pass update [7] avoids the cancellation of the naïve one-pass formula without a second read. Softmax needs a row maximum for numerical stability. Milakov and Gimelshein's online normalizer [8] computes maximum and sum in a single pass, and the same recurrence underlies FlashAttention [9]. Ivanov et al. [10] showed that data movement, not arithmetic, dominates transformer training time, and that fusion of memory-bound operators recovers much of it.

**Compilers and generated kernels.** TVM [11] and Ansor [12] search schedules automatically. Triton [13] offers a tile-level language. PyTorch 2's `torch.compile` [14] lowers models through Inductor to Triton kernels with automatic fusion. cuDNN [15] provides vendor primitives, including softmax.

**Benchmarking practice.** Hoefler and Belli [16] list rules for interpretable performance results: report medians and confidence intervals, control the environment, and state the baseline precisely. The roofline model [17] bounds attainable throughput by arithmetic intensity and peak bandwidth.

**Gap.** Prior work either optimizes one operator in isolation or relies on a compiler search. We are not aware of a study that builds all three transformer operators through complete, individually justified optimization ladders in three data types. Nor one that evaluates them shape-by-shape against vendor, framework and compiler baselines under a correctness gate and a CI-based win criterion, and then carries the result into a real model.

---

## III. System Design

### A. Library architecture

Every operator has the signature `ccml_<op>_<f32|f16|bf16>(out, in..., dims..., params..., algo, stream)`.
- **Variant selection.** Each value of the `algo` enum selects one kernel variant. `AUTO` selects by shape and dtype from a table set from measurements.
- **Code layout.** Host code (`src/<op>/<op>.cu`) validates arguments and dispatches. Device code lives only in `<op>_kernels.cuh`.
- **Error checking.** Every launch passes through a single macro that validates the configuration and checks `cudaGetLastError`.
- **16-bit types.** They are stored as `__half` or `__nv_bfloat16`, widened on load, computed in FP32, and rounded once on store.

**Fig. 1. Development pipeline.** Each rung of each ladder is one isolated change. Its hypothesis is committed before the code, and it must pass the float64 gate and compute-sanitizer before it is timed.

```mermaid
flowchart LR
    A["Target shapes<br/>146 from GPT-2, BERT, Llama-1B"] --> B["float64 reference<br/>CPU + PyTorch"]
    B --> C["Naive kernel<br/>FP32 / FP16 / BF16"]
    C --> D["Hypothesis<br/>written first"]
    D --> E["One optimization<br/>new algo value"]
    E --> F{"Correct?<br/>+ compute-sanitizer"}
    F -- "fail: no timing" --> E
    F -- pass --> G["Nsight Compute<br/>counters (sm_89)"]
    G --> H["T4 timing vs<br/>6 baselines"]
    H --> I["Verdict logged<br/>kept / reverted"]
    I -- "next rung" --> D
    I --> J["AUTO table<br/>from measurements"]
    J --> K["C ABI<br/>libccml"]
    K --> L["cpp_extension<br/>custom ops"]
    L --> M["GPT-2 small<br/>patch_model()"]
```

### B. Matrix multiplication ladder

The ladder follows the canonical progression:
1. **Naive:** one thread per output.
2. **Shared-memory tiling.**
3. **Register blocking:** an 8×8 thread tile [1].
4. **128-bit vectorized access:** for global and shared memory, with a conflict-free shared layout.
5. **Double buffering with register prefetch.** This is the form available on Turing; `cp.async` needs sm_80.
6. **Tensor Cores:** first WMMA 16×16×16, then `mma.sync.m16n8k8` with `ldmatrix` on an XOR-swizzled shared layout.

Three **enhancements** follow:
- **Split-K** for decode shapes.
- **Threadblock swizzle** (group-M rasterization).
- **Fused epilogue:** bias / ReLU / GELU / residual applied to the accumulators.

**Algorithm 1: deterministic split-K for decode shapes.** It partitions K into S slices, so that ⌈M/B_M⌉·⌈N/B_N⌉·S thread blocks run instead of ⌈M/B_M⌉·⌈N/B_N⌉.

```
Require: A (M×K), B (K×N) in FP16; slices S
K_s ← ⌈K / S⌉
for all tiles (i, j) and slices s in parallel:
    P_s[i, j] ← Σ_{k = s·K_s}^{min((s+1)·K_s, K) − 1} A[i, k] · B[k, j]   # mma.sync, FP32 accumulate
for all outputs (i, j) in parallel:
    C[i, j] ← epilogue( Σ_{s=0}^{S−1} P_s[i, j] )                         # fixed order → bitwise reproducible
```

The atomic variant accumulates with `atomicAdd`. It is non-deterministic by construction: it differed bitwise in 19 of 19 repeated runs.

### C. Layer normalization

The ladder:
- **Baseline:** block per row, two passes, FP64 accumulation.
- **WELFORD:** one FP32 pass on pivot-shifted data x′ᵢ = xᵢ − x₀, merging per-lane states with warp shuffles:

$$\mu_n=\mu_{n-1}+\frac{x'_n-\mu_{n-1}}{n},\qquad M_n=M_{n-1}+(x'_n-\mu_{n-1})(x'_n-\mu_n)$$

- **WARP_PER_ROW:** holds the row in registers, so the input is read once.
- **VECTORIZED:** adds 128-bit access.
- **Fused operator:** computes s = x + r + b, writes s (needed by the next residual), and normalizes it in the same pass:

$$y=\gamma\odot\frac{s-\mu(s)}{\sqrt{\sigma^2(s)+\epsilon}}+\beta$$

### D. Softmax

The ladder:
- **Baseline:** three passes (max, sum, normalize).
- **ONLINE:** keeps a running pair (m, d) [8], which needs two reads instead of three:

$$m_j=\max(m_{j-1},x_j),\qquad d_j=d_{j-1}\,e^{m_{j-1}-m_j}+e^{x_j-m_j}$$

- **WARP_PER_ROW** (≤ 1,024 columns) and **BLOCK_RESIDENT** (≤ 8,192 FP32 or 16,384 16-bit columns): keep the row in registers, so each element is read and exponentiated once.
- **SPLIT_ROW:** spreads one vocabulary-width row (30,522–50,257 columns) across blocks and merges the (m, d) partials deterministically.
- **Fused operator:** computes softmax(αx + mask) with an additive or bottom-right causal mask applied during the load. Fully masked rows return zeros.

### E. PyTorch integration

- **Build and stream.** `ccml_ext` is built with `CUDAExtension` or JIT `load()`, and runs on PyTorch's current stream.
- **Input checks.** It rejects non-contiguous, CPU-resident or mixed-dtype tensors instead of copying them silently.
- **Compile support.** Each op is registered with `torch.library.custom_op` and a fake implementation, so `torch.compile(fullgraph=True)` traces through it.
- **Model patching.** `patch_model()` replaces 25 LayerNorms, 36 Linears, 12 fused Linear+GELU blocks and all 12 attention softmaxes of GPT-2 small; the causal mask is fused into the softmax.

---

## IV. Experimental Methodology

### A. Platform

All timings come from a Kaggle NVIDIA **Tesla T4**: Turing, sm_75, 40 SMs, 70 W power cap, driver 580.178.04, CUDA 13.0, PyTorch 2.11.0, Triton 3.6.0.
- **Peaks.** Measured peaks come from in-session microbenchmarks (Table I).
- **Clocks.** Clocks cannot be locked, so NVML records the SM and memory clock, temperature and throttle reason on every row.
- **Counters.** Hardware counters are unavailable on Kaggle. Nsight Compute evidence therefore comes from a local RTX 3050 A (sm_89) and is never mixed with T4 timings in a table.

**Table I. T4 peaks used for percent-of-peak and roofline ceilings** ([`peaks_matmul.json`](../results/sm_75/tensor_cores/peaks_matmul.json))

| Resource | Theoretical | Measured | Ratio |
|---|---|---|---|
| FP32 CUDA cores (TFLOPS) | 8.14 | 7.65 | 94% |
| FP16 Tensor Cores (TFLOPS) | 65.1 | 48.4 | 74% |
| DRAM bandwidth (GB/s) | 320.1 | 227.6 | 71% |
| BF16 Tensor Cores | none on sm_75 (BF16 runs on FP32 math) | | |

### B. Workloads

The 146 shapes in [`bench/shapes.json`](../bench/shapes.json) come from GPT-2 small and medium, BERT-base, and a Llama-style 1B model (hidden 2,048, FFN 8,192, vocabulary 32,000).
- **GEMM:** M ∈ {1, 8, 16, 64, 128, 512, 2048} crossed with the QKV, out-projection, FFN-up, FFN-down and LM-head (N, K) pairs.
- **Layer norm:** hidden 768–4,096 with 1–8,192 rows.
- **Softmax:** attention rows of 128–2,048 columns and vocabulary rows of 30,522–50,257.
- **Odd sizes:** 1, 7, 33, 1,023, 1,025, 4,097, and the primes 769 and 3,079.

### C. Correctness gate

Every timed row is first compared with a float64 reference computed from the same storage-rounded inputs.
- **Tolerances (atol/rtol):** FP32 1e-5/1e-5, FP16 1e-3/1e-2, BF16 1e-2/5e-2, each with a storage-rounding allowance. GEMM tolerances scale with √K.
- **A row that fails the gate carries no timing; the harness enforces this in code.**
- **Vendor failures.** The gate also rejected cuBLAS FP16 on 20 shapes. Those shapes are reported as vendor failures, not counted as wins.

### D. Timing and statistics

- **Protocol.** After 20 warmups, candidates are interleaved within a shape and timed with CUDA events for 100–200 iterations. We report the median, p10/p90, IQR, minimum and a bootstrap 95% CI [18].
- **Win criterion.** ccml wins against baseline b only if

$$\mathrm{CI}^{hi}_{ccml} < \mathrm{CI}^{lo}_{b}$$

  It loses under the mirror condition, and ties otherwise. For each baseline family the fastest passing variant is compared against the fastest passing ccml variant.
- **Clock normalization.** Headline GEMM wins must survive t′_b = t_b · f_b / f_ccml, where f is the SM clock recorded during each row.
- **Throughput.** Percent of peak uses 2MNK/t for GEMM and the minimum byte count for row-wise operators. These are plotted against the roofline P = min(π, β·I) [17].

### E. Baselines

- **Vendor:** cuBLAS (`cublasGemmEx` / SGEMM), the top-1 cuBLASLt heuristic, and cuDNN softmax.
- **Framework and compiler:** PyTorch eager, `torch.compile` max-autotune, and the Triton tutorial kernels. For masked softmax, two `torch.compile` variants are run: one with a materialized mask and one with the causal mask built in-graph.
- **Internal:** ccml's own naive kernels and unfused pipelines, as the reference for every fusion claim.

Each operator's comparison runs in one session on one physical GPU.

---

## V. Results

### A. Overview

Across all **2,521 decided comparisons ccml wins 1,572 (62.4%)**. Excluding Triton and ccml's own unfused pipelines, it wins 1,069 of 1,813 (59.0%). The fused row-wise operators are the strongest results: masked softmax is **undefeated** against PyTorch eager and against its own unfused version.

**Table II. Head-to-head on the T4** (wins / decided; median speedup over all decided pairs). Source: [`counts.csv`](../results/sm_75/report/counts.csv), [`shapes.csv`](../results/sm_75/report/shapes.csv).

| Operator | PyTorch eager | torch.compile | Triton | Vendor library | ccml unfused |
|---|---|---|---|---|---|
| Softmax, fused scale+mask | **96/96** (3.18×) | **92/96** (1.97×) | – | – | **96/96** (2.00×) |
| Layer norm, fused residual+bias | **113/114** (1.92×) | **106/114** (1.65×) | – | – | 83/114 (1.16×) |
| Layer norm | 86/114 (1.72×) | **95/114** (1.92×) | 62/114 (1.13×) | – | – |
| Softmax | 72/96 (1.11×) | **83/96** (1.94×) | 60/96 (1.13×) | cuDNN 33/64 (1.01×) | – |
| Matmul | 66/208 (0.84×) | 66/208 (0.83×) | **148/228** (1.33×) | cuBLAS 64/208 (0.81×) | – |
| Matmul + epilogue | – | – | – | cuBLAS + separate 20/41 (1.03×) | **54/60** (1.06×) |
| **All operators** | | | | | **1,572 wins / 884 losses / 65 ties** |

**Table III. Median speedup of the best ccml kernel, by data type**

| Operator | Baseline | FP32 | FP16 | BF16 |
|---|---|---|---|---|
| Layer norm | torch.compile | 2.29 | **2.33** | 1.01 |
| Layer norm | eager | 2.02 | 1.82 | 1.01 |
| Residual LN | eager | 2.13 | **2.61** | 1.62 |
| Residual LN | torch.compile | 1.64 | 1.69 | 1.63 |
| Softmax | torch.compile | 2.06 | **2.41** | 1.03 |
| Softmax | cuDNN | 0.96 | 1.29 | n/a |
| Masked softmax | eager | 3.07 | **3.47** | 3.05 |
| Masked softmax | torch.compile | 1.96 | 1.97 | 3.05 |
| Matmul | Triton | 0.98 | **4.78** | 1.25 |
| Matmul | cuBLASLt | 0.77 | 0.94 | 1.03 |

FP16 is ccml's strongest type for every row-wise operator. BF16 matmul edges out the vendor because sm_75 has no BF16 Tensor Cores and cuBLAS falls back to emulation.

### B. RQ1: beating cuBLAS on decode GEMMs

When M ≤ 16, cuBLAS launches too few blocks to occupy the T4's 40 SMs. **Split-K raises active warps from 8.3% to 17.4%** (Nsight Compute, sm_89).
- **Wins.** ccml wins **21 of 23 FP16 decode shapes**. Sixteen of those wins ran at the same SM clock as the vendor row. After normalizing the other five, **19 remain wins, up to 1.69×**.
- **Fused epilogue.** Fusing bias + GELU into split-K beats cuBLAS followed by a separate kernel by a median **1.23×** at decode sizes, and by up to **1.74×**.

**Table IV. Largest FP16 decode-GEMM wins over cuBLAS** (T4, warm L2)

| Layer (M×N×K) | Kernel | ccml µs | cuBLAS µs | Gain |
|---|---|---|---|---|
| Llama FFN-down 1×2048×8192 | split-K | 131.8 | 231.3 | **1.76×** |
| GPT-2 S QKV 1×2304×768 | split-K | 11.7 | 18.5 | 1.58× |
| Llama FFN-up 1×8192×2048 | mma 16×128 | 125.2 | 178.0 | 1.42× |
| GPT-2 M attn-out 1×1024×1024 | split-K | 9.9 | 13.9 | 1.40× |
| GPT-2 S FFN-up 1×3072×768 | mma 16×128 | 24.1 | 33.6 | 1.39× |
| GPT-2 M QKV 1×3072×1024 | mma 16×128 | 30.7 | 42.6 | 1.39× |
| Llama LM-head 1×32000×2048 | split-K atomic | 534.5 | 733.2 | 1.37× |
| GPT-2 M LM-head 1×50257×1024 | split-K atomic | 503.5 | 618.5 | 1.23× |
| **FP16 decode total** | | | | **21 wins / 2 losses; 19 clock-verified** |

![Fig. 2. FP16 GEMM roofline on the T4](../results/sm_75/plots/matmul_f16.png)

*Fig. 2. FP16 GEMM roofline (measured and theoretical ceilings). Decode shapes lie on the bandwidth slope, where exposing parallelism matters more than arithmetic efficiency. That is where split-K wins.*

### C. RQ1: fused row-wise operators at the memory roofline

- **Layer norm.** At 8,192 rows and hidden size 768 it runs at **221.8 / 216.2 / 215.6 GB/s** (FP32/FP16/BF16), **95–98%** of measured DRAM bandwidth. FP32 Welford reaches **101.5%** at hidden size 2,048.
- **Attention softmax** sustains **211–253 GB/s (93–111%)**.
- **Fusion removes whole passes** (Fig. 3):
  - Masked softmax is **2.00×** faster than ccml's own unfused scale → mask → softmax pipeline.
  - Residual layer norm is **1.21×** faster than separate add + Welford kernels.
  - On sm_89 the fused residual layer norm takes 18.6 µs, against 34.9 + 36.6 µs for the two kernels it replaces.

![Fig. 3a. Masked softmax fusion](../results/sm_75/plots/softmax_fusion.png)
![Fig. 3b. Residual layer norm fusion](../results/sm_75/plots/layernorm_fusion.png)

*Fig. 3. Fusion versus separate kernels on the T4: masked softmax (top), residual layer norm (bottom).*

**Table V. Largest measured speedups** (non-overlapping 95% CIs)

| Operator / shape | dtype | vs. | Gain |
|---|---|---|---|
| LN, 4096×7 (odd) | FP32 | eager | **57.8×** |
| Residual LN, 4096×7 (odd) | FP16 | eager | 14.5× |
| GEMM Llama FFN-down 128×2048×8192 | FP16 | Triton | 8.04× |
| LN, 512×768 | FP32 | torch.compile | 7.13× |
| Softmax GPT-2 attention, 256 cols | FP16 | torch.compile | 7.04× |
| Residual LN, 512×1024 | FP16 | torch.compile | 6.32× |
| Masked softmax, 128 cols, causal | FP16 | torch.compile | 5.99× |
| Softmax, vocabulary 50,257, 1 row | FP16 | **cuDNN** | 4.06× |
| GEMM Llama QKV 2048×6144×2048 | BF16 | **cuBLAS** | 2.07× |

![Fig. 4. Layer norm bandwidth, FP16](../results/sm_75/plots/layernorm_f16.png)
![Fig. 5. Softmax bandwidth, FP16](../results/sm_75/plots/softmax_f16.png)

*Figs. 4–5. Achieved bandwidth against the measured and theoretical DRAM ceilings (FP16).*

### D. RQ2: attribution along the ladders

**Table VI. Optimization ladders on representative shapes** (T4, warm; source [`ladders.csv`](../results/sm_75/report/ladders.csv))

| Rung | µs | Cumulative | % peak |
|---|---|---|---|
| ***GEMM, GPT-2 S FFN-up 512×3072×768*** | | | |
| Naive (FP32) | 6,722 | 1.0× | 4.6 |
| Shared-memory tiling | 4,541 | 1.5× | 6.8 |
| Register blocking 8×8 | 1,141 | 5.9× | 27.1 |
| 128-bit vectorized | 705 | 9.5× | 43.9 |
| Double buffering | 609 | **11.0×** | 50.8 |
| WMMA (FP16) | 249 | 27.0× | 20.0 † |
| `mma.sync` + `ldmatrix` (FP16) | 137.7 | **48.8×** | 36.2 † |
| ***Layer norm 512×768, FP16*** | | | |
| Two-pass, FP64 accumulation | 102.7 | 1.0× | 6.8 |
| Welford, FP32 | 17.6 | 5.8× | 39.3 |
| Warp per row | 10.1 | 10.2× | 68.6 |
| 128-bit vectorized | 6.32 | **16.2×** | 109.7 ‡ |
| ***Softmax, GPT-2 S attention, 512 cols, FP16*** | | | |
| Three-pass block per row | 463.0 | 1.0× | 12.0 |
| Online | 147.4 | 3.1× | 37.6 |
| Warp per row | 57.3 | **8.1×** | 96.5 |

† % of FP16 Tensor Core peak. ‡ The tensor is L2-resident.

**Medians across all 76 GEMM shapes:**
- Large shapes: **5.02×** (register blocking), **1.43×** (vectorization), **1.05×** (double buffering), **2.83×** (WMMA), **1.53×** (`mma.sync`).
- Decode shapes: split-K adds **1.18×**.
- On large FP32 shapes the double-buffered kernel **matches cuBLAS at 44.6% of peak**.

![Fig. 6. Per-step speedups](../results/sm_75/plots/ladder.png)

*Fig. 6. Per-step speedups along the three ladders (T4, median over matched shapes).*

**Table VII. Nsight Compute evidence per optimization** (sm_89; timings stay on the T4)

| Step | Counter | Before → after |
|---|---|---|
| Register blocking | registers / thread | 37 → 126 |
| Vectorized shared memory | bank conflicts | 3,355,432 → **0** |
| Double buffering | long-scoreboard stalls / issue | 1.456 → **0.022** |
| WMMA | tensor-pipe instructions | 0 → 589,824 |
| `mma.sync` | registers / thread | 128 → 114 |
| Split-K (decode) | warps active | 8.3% → 17.4% |
| Fused epilogue | kernel time | 190.3 → 173.8 µs |
| Welford layer norm | FP64 pipe busy | 87% → **0%** (DRAM 13% → 77%) |
| Vectorized layer norm | instructions | 1.95 M → 1.02 M |
| Fused residual layer norm | time, 2 kernels → 1 | 71.5 → 18.6 µs |
| Online softmax | instructions | 115.6 M → 182.5 M * |

\* More arithmetic but one fewer pass over memory: net 3.14× faster.

The Welford step quantifies a common hidden cost. On a GPU with throttled FP64, "obviously safe" FP64 accumulation costs **4–11×**, and the pivot shift keeps the same accuracy class in FP32.

### E. The seven required experiments

**Table VIII. Summary of the experiments** ([phase 15](results/phase-15-experiments.md))

| Experiment | Finding (T4) |
|---|---|
| Tile / block sweep | Tile choice alone is worth up to **3.96×** at the median shape. 32×64×16 wins 31/32 decode shapes and 128×128×8 wins 13/15 large ones. |
| Shape sweep | 146 shapes, including 1, 7, 33, 1,025, 4,097, 769 and 3,079. Every timed row passes the gate. |
| Dtype comparison | FP16 runs at a median **4.41×** FP32 speed; BF16 at 1.07×. |
| Occupancy vs registers | 28–155 registers/thread profiled. Register blocking trades occupancy for a 3.98× gain. |
| Vectorized vs scalar | GEMM 1.34× (1.43× on large shapes), layer norm 1.60×. Bank conflicts drop to 0. |
| Fusion vs separate | Masked softmax 2.00×, residual LN 1.21×, GEMM epilogue up to 1.32×. |
| End-to-end model | GPT-2 perplexity −0.017%; 1.04–1.13× faster than like-for-like eager. |

![Fig. 7. Tile sweep](../results/sm_75/plots/tile_sweep.png)
![Fig. 8. Dtype comparison](../results/sm_75/plots/dtype.png)
![Fig. 9. Occupancy vs registers](../results/sm_75/plots/occupancy.png)

*Figs. 7–9. Tile-configuration sweep (FP32), dtype comparison, and achieved occupancy against registers per thread.*

### F. Numerical accuracy

**Table IX. Worst-case error vs float64** (T4; identical digit for digit on sm_89)

| dtype | Operator | Max abs | Max rel |
|---|---|---|---|
| FP16 | matmul | 6.18e-2 | 3.96e-2 |
| FP16 | layer norm | 1.95e-3 | 3.49e-3 |
| FP16 | softmax | 2.40e-4 | subnormal * |
| BF16 | matmul | 4.90e-1 | 4.11e-3 |
| BF16 | layer norm | 1.56e-2 | 3.89e-3 |
| BF16 | softmax | 1.86e-3 | subnormal * |

\* Relative error 1.0 occurs only on outputs below the 16-bit subnormal range.

The kernels are deterministic across both architectures for a fixed variant. The deterministic split-K is bitwise reproducible over 20 runs.

### G. End-to-end: GPT-2 small

**Quality.** On 4,096 WikiText-2 [20] test tokens, GPT-2 [19] perplexity is **37.75889 (stock FP16)** and **37.75262 (ccml)**, a change of −0.017%. The FP32 reference is 37.74784, so ccml is **2.3× closer to FP32 than stock FP16**. All 48 latency rows pass the logits gate.

**Latency.** The like-for-like baseline is stock GPT-2 with the same unfused attention structure that ccml replaces.

**Table X. GPT-2 small forward latency, FP16** (T4, median µs; [`model_latency.csv`](../results/sm_75/pytorch_extension/model_latency.csv))

| Batch × seq | Stock (eager attention) | ccml eager | Gain |
|---|---|---|---|
| 1 × 128 | 10,496 | 9,774 | **1.07×** |
| 1 × 512 | 15,050 | 14,070 | **1.07×** |
| 8 × 128 | 26,068 | 24,956 * | **1.04×** |
| 8 × 512 | 128,983 | 114,237 * | **1.13×** |

\* Norms + attention patched; linears left to cuBLAS.

![Fig. 10. GPT-2 latency](../results/sm_75/plots/model_eager.png)

---

## VI. Discussion

**Where specialization wins.** Three regimes favour hand-written kernels:
1. **Low-parallelism shapes:** decode GEMMs, single vocabulary rows, and small or odd row-wise tensors. A general heuristic leaves SMs idle on these, or pays fixed framework overhead.
2. **Fusion of memory-bound chains:** residual + bias + norm, and scale + mask + softmax. Every eliminated pass saves a DRAM round trip that no single-operator kernel can recover.
3. **Dtypes the vendor does not accelerate:** BF16 on sm_75.

**Where it loses, and why.**
- **Large FP16 GEMMs (M ≥ 512)** reach a median 0.61× of cuBLAS. Both run at the 70 W cap, with SM clocks between 375 and 1,590 MHz and the power-limit reason on 73% of rows. The remaining gap cannot be partitioned with T4 counters.
- **Softmax at 128 columns** loses 4–29% to launch and tail latency. **Vocabulary-width softmax over 128 rows** loses 23–41% once rows exceed register residency.
- **End to end,** PyTorch's fused SDPA attention never materializes the score matrix, so ccml's GPT-2 is 1.14–1.43× slower than the stock SDPA path. The measured per-call dispatch cost of a Python custom op at decode sizes is **9.7–16.8 µs above ATen**. That overhead, not kernel speed, is what batch-1 inference pays.
- **Matmul `AUTO`** still resolves to the tiled kernel. The decode wins therefore require selecting split-K explicitly, as `patch_model` does through `ops.linear`.

**Threats to validity.**
- Clocks are recorded, not locked. Pooled win counts use CIs without clock normalization; only the headline GEMM wins are normalized.
- Hardware counters (sm_89) and timings (sm_75) come from different architectures.
- Shapes come from published architectures, not production traces.
- Each comparison uses a single GPU instance.
- Best-of-sweep selection is optimistic relative to a fixed dispatch rule.
- On 29 BF16 row-wise pairs the `torch.compile` time equals the eager time exactly, which suggests Inductor fell back to eager. BF16 "vs compile" results are effectively "vs eager".

---

## VII. Reproducibility

- **Tables and figures.** [`scripts/report_comparisons.py`](../scripts/report_comparisons.py) and [`scripts/plots.py`](../scripts/plots.py) rebuild every table and figure from the raw CSVs in [`results/sm_75/`](../results/sm_75/).
- **GPU runs.** `python cloud/kaggle/kaggle_run.py --any-gpu` re-runs the workloads on Kaggle. Every session is recorded in the [run ledger](results/kaggle-run-ledger.md).
- **Tests and sanitizer.** compute-sanitizer memcheck, racecheck, initcheck and synccheck are clean on all 11 test suites. 82 binding tests and 86 extension tests pass.
- **Demo.** The [demo notebook](../notebooks/demo.ipynb), executed on the T4, reproduces the correctness checks and the GPT-2 patch.
- **Full evidence.** [Technical report](report.md), [optimization log](optimization-log.md) (17 entries), [submission audit](results/submission-audit.md).

---

## VIII. Conclusion and Future Work

Hand-written CUDA kernels beat vendor libraries and compilers on a T4 precisely where transformer inference spends its time: decode GEMMs and fused memory-bound row-wise operators.
- **FP16 split-K beats cuBLAS on 21 of 23 decode shapes**, by up to 1.69× after clock normalization.
- **Fused masked softmax wins 96 of 96 shapes** against PyTorch.
- **Layer norm beats `torch.compile` on every FP32 shape.**
- **All three ladders reach an order of magnitude** over their baselines, and the row-wise kernels sit at the DRAM roofline.

Each gain is tied to a hardware mechanism, and each claim survives a float64 gate and a confidence-interval test.

**Future work:**
- a fused flash-style attention kernel, to remove the remaining end-to-end gap;
- a measured matmul `AUTO` table;
- C++-side dispatch, to remove the per-call overhead;
- `cp.async` multistage pipelines and BF16 Tensor Cores on sm_80+;
- Stream-K [5] for mid-size shapes.

---

## Acknowledgment

*(Edit to match your institution.)* The author thanks BRACT's Vishwakarma Institute of Technology, Pune, for its support, and Kaggle for the GPU sessions used for every timing in this work.

## References

[1] V. Volkov and J. W. Demmel, "Benchmarking GPUs to tune dense linear algebra," in *Proc. ACM/IEEE SC*, 2008, pp. 1–11.
[2] A. Kerr, D. Merrill, J. Demouth, and J. Tran, "CUTLASS: Fast linear algebra in CUDA C++," NVIDIA Developer Blog, 2017.
[3] S. Markidis, S. W. D. Chien, E. Laure, I. B. Peng, and J. S. Vetter, "NVIDIA Tensor Core programmability, performance & precision," in *Proc. IEEE IPDPS Workshops*, 2018, pp. 522–531.
[4] Z. Jia, M. Maggioni, J. Smith, and D. P. Scarpazza, "Dissecting the NVidia Turing T4 GPU via microbenchmarking," *arXiv:1903.07486*, 2019.
[5] M. Osama, D. Merrill, C. Cecka, M. Garland, and J. D. Owens, "Stream-K: Work-centric parallel decomposition for dense matrix-matrix multiplication on the GPU," in *Proc. ACM PPoPP*, 2023, pp. 429–431.
[6] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer normalization," *arXiv:1607.06450*, 2016.
[7] B. P. Welford, "Note on a method for calculating corrected sums of squares and products," *Technometrics*, vol. 4, no. 3, pp. 419–420, 1962.
[8] M. Milakov and N. Gimelshein, "Online normalizer calculation for softmax," *arXiv:1805.02867*, 2018.
[9] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, "FlashAttention: Fast and memory-efficient exact attention with IO-awareness," in *Proc. NeurIPS*, 2022.
[10] A. Ivanov, N. Dryden, T. Ben-Nun, S. Li, and T. Hoefler, "Data movement is all you need: A case study on optimizing transformers," in *Proc. MLSys*, 2021.
[11] T. Chen *et al.*, "TVM: An automated end-to-end optimizing compiler for deep learning," in *Proc. USENIX OSDI*, 2018, pp. 578–594.
[12] L. Zheng *et al.*, "Ansor: Generating high-performance tensor programs for deep learning," in *Proc. USENIX OSDI*, 2020, pp. 863–879.
[13] P. Tillet, H. T. Kung, and D. Cox, "Triton: An intermediate language and compiler for tiled neural network computations," in *Proc. ACM MAPL*, 2019, pp. 10–19.
[14] J. Ansel *et al.*, "PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation," in *Proc. ACM ASPLOS*, 2024.
[15] S. Chetlur *et al.*, "cuDNN: Efficient primitives for deep learning," *arXiv:1410.0759*, 2014.
[16] T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems: Twelve ways to tell the masses when reporting performance results," in *Proc. SC*, 2015.
[17] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, 2009.
[18] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall/CRC, 1994.
[19] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, "Language models are unsupervised multitask learners," OpenAI Tech. Rep., 2019.
[20] S. Merity, C. Xiong, J. Bradbury, and R. Socher, "Pointer sentinel mixture models," in *Proc. ICLR*, 2017.
