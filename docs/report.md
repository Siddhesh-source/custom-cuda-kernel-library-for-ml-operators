# ccml: hand-written CUDA kernels that beat vendor libraries on transformer workloads

**Technical report: Custom CUDA Kernel Library for ML Operators (v1.0)**
Target: NVIDIA Tesla T4 (Turing, sm_75), Kaggle. Counter profiling: RTX 3050 A Laptop (sm_89).

---

## Abstract

ccml is a from-scratch CUDA C++ library of **22 kernel algorithms** for the three operators at the heart of every transformer: matrix multiplication, layer normalization and softmax. Each operator ships in **FP32, FP16 and BF16**, behind a stable C ABI and a `torch.utils.cpp_extension` binding that drops into Hugging Face GPT-2.

Every kernel was gated against a float64 reference before it was timed. Against **cuBLAS, cuBLASLt, cuDNN, PyTorch eager, torch.compile (max-autotune), Triton** and its own unfused pipelines on the same T4, ccml is faster in **1,572 of 2,521 decided comparisons (62%)**. Against the external baselines other than Triton, it is faster in 1,069 of 1,813. Each comparison is one shape, dtype and baseline, and a win needs non-overlapping 95% confidence intervals.

- **Fused masked softmax beats PyTorch eager on 96 of 96 shapes**, by a median **3.18x** and up to **5.91x**. It beats torch.compile on 92 of 96.
- **Fused residual + layernorm beats PyTorch eager on 113 of 114 shapes** (median **1.92x**, up to **14.5x**) and torch.compile on 106 of 114.
- **Layernorm beats torch.compile on 95 of 114 shapes** (median **1.92x**). **Softmax beats torch.compile on 83 of 96** (median **1.94x**, up to **7.04x**).
- **FP16 Tensor Core matmul beats cuBLAS on 21 of 23 decode shapes** (M ≤ 16). 19 of those wins survive clock normalization, peaking at **1.69x** on Llama-1B FFN-down. **BF16 matmul beats cuBLAS on 37 shapes**, up to **2.07x**.
- **The optimization ladders compound to an order of magnitude.** Matmul FP32 is **11.0x** faster than naive, and FP16 Tensor Cores add another **4.6x**. Layernorm is **16.2x** faster than two-pass. Softmax is **8.1x** faster than three-pass.
- Row-wise kernels run at **96–110% of the measured copy bandwidth**.
- **GPT-2 with every LayerNorm, Linear and attention softmax swapped for ccml** keeps WikiText-2 perplexity within **0.017%** of stock: 37.75262 vs 37.75889.

All of this passes **11/11 CTest suites, 82 binding tests and 86 extension tests**. compute-sanitizer **memcheck, racecheck, initcheck and synccheck are clean on every suite**.

---

## 1. Scale of the work

| | |
|---|---|
| Operators × dtypes | 3 × 3 (FP32, FP16, BF16), plus fused variants: matmul + bias/GELU/residual epilogue, residual + bias + layernorm, scale + causal/padding mask + softmax |
| Kernel algorithms (public enum values) | **22**: matmul 11, layernorm 5, softmax 6 (AUTO included) |
| Kernel and host source | ~4,700 lines of CUDA/C++ in `src/` |
| Tests | ~4,500 lines; 11 CTest suites, 82 binding tests, 86 extension tests |
| Benchmark and analysis tooling | ~3,900 lines (`bench/`, `scripts/`) |
| Target shapes | **146**, from GPT-2 small/medium, BERT-base and a Llama-style 1B model, plus odd and prime sizes ([`bench/shapes.json`](../bench/shapes.json)) |
| Timed rows that passed the correctness gate | **13,817** across the committed T4 CSVs |
| Head-to-head comparisons | **2,676** shape × dtype × baseline pairs ([`results/sm_75/report/shapes.csv`](../results/sm_75/report/shapes.csv)) |
| Optimizations | **17**, each logged with a hypothesis written before the code, profiler evidence and a measured verdict ([`optimization-log.md`](optimization-log.md), 2,190 lines) |
| Nsight Compute reports | 28 `.ncu-rep` + metric CSVs ([`profiles/sm_89/`](../profiles/sm_89/)), and an Nsight Systems GPT-2 timeline |
| Sanitizer | 4 tools × 11 suites, all clean ([`final_sanitize/`](../results/sm_75/final_sanitize/)) |
| Commits | 110+, phase-gated over 16 phases |

---

## 2. Headline wins

Source for every row: [`results/sm_75/report/shapes.csv`](../results/sm_75/report/shapes.csv), produced by [`scripts/report_comparisons.py`](../scripts/report_comparisons.py). The data is warm-L2 and from one session per operator, and every row passed the float64 gate.

### 2.1 Win counts against every baseline

| Operator | vs PyTorch eager | vs torch.compile (max-autotune) | vs Triton | vs vendor library | vs ccml unfused |
|---|---|---|---|---|---|
| **Softmax, fused scale + mask** | **96 / 96** (median 3.18x) | **92 / 96** (median 1.97x) | – | – | **96 / 96** (median 2.00x) |
| **Layernorm, fused residual + bias** | **113 / 114** (median 1.92x) | **106 / 114** (median 1.65x) | – | – | 83 / 114 (median 1.16x) |
| **Layernorm** | 86 / 114 (median 1.72x) | **95 / 114** (median 1.92x) | 62 / 114 | – | – |
| **Softmax** | 72 / 96 (median 1.11x) | **83 / 96** (median 1.94x) | 60 / 96 | cuDNN: 33 / 64 decided (median 1.29x FP16) | – |
| **Matmul** | 66 / 208 | 66 / 208 | **148 / 228** (median 1.33x) | cuBLAS: 64 / 208; **FP16 decode 21 / 23** | – |
| **Matmul + epilogue** | – | – | – | cuBLAS + separate: 20 / 41 (median 1.03x) | **54 / 60** |

Source: [`results/sm_75/report/counts.csv`](../results/sm_75/report/counts.csv). Denominators count shape × dtype pairs where both sides passed the gate.

### 2.2 Largest measured speedups

| Operator | Shape | dtype | ccml | Baseline | Speedup |
|---|---|---|---|---|---|
| Layernorm | odd 7 cols × 4096 rows | FP32 | warp_per_row 7.04 µs | PyTorch eager 407.0 µs | **57.8x** |
| Layernorm | h768 × 512 rows | FP32 | vectorized 7.60 µs | torch.compile 54.2 µs | **7.13x** |
| Layernorm + residual | odd 7 cols × 4096 rows | FP16 | fused_welford 29.1 µs | PyTorch eager 420.8 µs | **14.5x** |
| Matmul | llama1b FFN-down 128×2048×8192 | FP16 | mma_sync 227.3 µs | Triton 1,828.8 µs | **8.04x** |
| Softmax | GPT-2 attention, 256 cols | FP16 | warp_per_row 8.38 µs | torch.compile 59.0 µs | **7.04x** |
| Layernorm + residual | h1024 × 512 rows | FP16 | fused_vectorized 9.41 µs | torch.compile 59.4 µs | **6.32x** |
| Masked softmax | GPT-2 attention, 128 cols, causal | FP16 | fused_warp_per_row 6.14 µs | torch.compile 36.8 µs | **5.99x** |
| Masked softmax | Llama-1B attention, 128 cols, causal | FP32 | fused_warp_per_row 9.68 µs | PyTorch eager 57.2 µs | **5.91x** |
| Softmax | vocab 50257 × 1 row | FP16 | split_row 14.6 µs | **cuDNN** 59.2 µs | **4.06x** |
| Matmul | llama1b QKV 2048×6144×2048 | BF16 | double_buffered 13.9 ms | **cuBLAS** 28.7 ms | **2.07x** |
| Matmul | llama1b FFN-down 1×2048×8192 | FP16 | split_k 131.8 µs | **cuBLAS** 231.3 µs | **1.76x** (1.69x clock-normalized) |
| Matmul + epilogue | llama1b FFN-down M=1 | FP16 | fused_split_k 133.1 µs | **cuBLAS** + separate 231.3 µs | **1.74x** |

### 2.3 Beating cuBLAS where LLM inference actually spends its time

Token-by-token decoding multiplies a handful of rows (M = 1–16) by large weight matrices. cuBLAS's heuristics leave most of the T4's 40 SMs idle on these shapes. ccml's `mma.sync` kernel with **split-K** spreads the reduction dimension across the GPU instead. On FP16 decode shapes **ccml wins 21 of 23 against cuBLAS**:

| Shape (M×N×K) | ccml kernel | ccml µs | cuBLAS µs | Speedup |
|---|---|---|---|---|
| llama1b FFN-down 1×2048×8192 | split_k | 131.8 | 231.3 | **1.76x** |
| GPT-2 small QKV 1×2304×768 | split_k | 11.7 | 18.5 | **1.58x** |
| llama1b FFN-up 1×8192×2048 | mma 16×128×32 | 125.2 | 178.0 | **1.42x** |
| GPT-2 medium attn-out 1×1024×1024 | split-K 16×128×32 | 9.9 | 13.9 | **1.40x** |
| GPT-2 small FFN-up 1×3072×768 | mma 16×128×32 | 24.1 | 33.6 | **1.39x** |
| GPT-2 medium QKV 1×3072×1024 | mma 16×128×32 | 30.7 | 42.6 | **1.39x** |
| llama1b LM-head 1×32000×2048 | split_k_atomic | 534.5 | 733.2 | **1.37x** |
| GPT-2 medium LM-head 1×50257×1024 | split_k_atomic | 503.5 | 618.5 | **1.23x** |

The clock audit is in [phase 11](results/phase-11-tensor-cores.md). 16 of the 21 wins ran at the same SM clock as cuBLAS. After normalizing the other 5 to the vendor's clock, 19 remain wins. The fused bias/GELU/residual epilogue builds on these wins: it beats cuBLAS plus a separate kernel by a median **1.23x** at decode sizes.

---

## 3. The optimization ladders

Each rung is one isolated change. Its hypothesis was committed before the code ([`optimization-log.md`](optimization-log.md)) and is backed by Nsight Compute counters. Source: [`results/sm_75/report/ladders.csv`](../results/sm_75/report/ladders.csv).

![Per-step speedups](../results/sm_75/plots/ladder.png)

### Matmul: GPT-2 small FFN-up, 512×3072×768

| Rung | dtype | Median µs | Step | Cumulative | % of measured peak | Mechanism |
|---|---|---|---|---|---|---|
| naive | FP32 | 6,722 | – | 1.0x | 4.6% | – |
| shared-memory tiling | FP32 | 4,541 | 1.48x | 1.5x | 6.8% | tile reuse cuts global traffic |
| register blocking 8×8 | FP32 | 1,141 | **3.98x** | 5.9x | 27.1% | each thread computes 64 outputs from registers |
| 128-bit vectorized, conflict-free smem | FP32 | 705 | 1.62x | 9.5x | 43.9% | fewer load instructions, no bank conflicts |
| double buffering | FP32 | 609 | 1.16x | **11.0x** | **50.8%** | next tile loads overlap the math |
| WMMA Tensor Cores | FP16 | 249 | 2.52x vs FP16 double-buffered | | 20.0% of FP16 TC peak | math moves to the Tensor Cores |
| `mma.sync` m16n8k8 + `ldmatrix`, swizzled smem | FP16 | **137.7** | 1.81x | **48.8x vs FP32 naive** | 36.2% of FP16 TC peak | explicit fragments, conflict-free `ldmatrix` |

The Nsight Compute counters behind each mechanism are in §6. They come from sm_89 and are kept in a separate table, because results from different architectures are never mixed in one table. Across all 76 shapes, the per-step medians on large shapes are 5.02x, 1.43x and 1.05x for the CUDA-core rungs, then **2.83x** (WMMA) and **1.53x** (mma.sync). On large FP32 shapes the double-buffered kernel **matches cuBLAS at 44.6% of peak**. It beats cuBLAS on `gpt2s ffn_up m2048` and `llama1b attn_out m2048` even with cuBLAS running at a higher SM clock ([phases 9–10](results/phase-9-10-matmul-ladder.md)).

### Layernorm: 512 × 768, FP16

| Rung | Median µs | Step | Cumulative | % of measured copy BW |
|---|---|---|---|---|
| two-pass, FP64 accumulation | 102.7 | – | 1.0x | 6.8% |
| single-pass Welford, FP32, pivot-shifted | 17.6 | **5.82x** | 5.8x | 39.3% |
| warp per row, row in registers | 10.1 | 1.75x | 10.2x | 68.6% |
| 128-bit vectorized | **6.32** | 1.60x | **16.2x** | **109.7%** (the tensor is L2-resident) |

Nsight Compute explains the first step: the two-pass kernel kept the **FP64 pipe 87% busy**, with DRAM at 13%. Welford has no FP64 work and reaches 77% DRAM. This answers the roadmap's open question about FP64 accumulation, with data. On large shapes Welford runs at **99–103% of measured DRAM bandwidth** ([log entry 9](optimization-log.md)).

### Softmax: GPT-2 small attention, 512 columns, FP16

| Rung | Median µs | Step | Cumulative | % of measured copy BW |
|---|---|---|---|---|
| block per row, three-pass | 463.0 | – | 1.0x | 12.0% |
| online (single-pass running max/sum) | 147.4 | 3.14x | 3.1x | 37.6% |
| warp per row, registers, 128-bit | **57.3** | 2.57x | **8.1x** | **96.5%** |

Long rows use register-resident BLOCK_RESIDENT (up to 2.35x over online). A single vocabulary row uses SPLIT_ROW (up to 4.70x). Across shapes, attention softmax runs at **211–253 GB/s, 93–111% of the measured copy peak** ([phase 13](results/phase-13-softmax.md)).

---

## 4. Fusion: where custom kernels pull furthest ahead

Fusion is the clearest advantage of owning the kernel. The library avoids whole round trips to DRAM that a framework executes as separate operators.

| Fused kernel | Replaces | Result |
|---|---|---|
| `ccml_softmax_masked_*` (scale + additive/causal mask + softmax) | 3 PyTorch ops | **96/96 wins vs eager** (median 3.18x; FP16 median 3.47x), 92/96 vs torch.compile, **96/96 vs ccml's own unfused pipeline** (median 2.00x) |
| `ccml_layernorm_residual_*` (x + residual + bias → LN, also writes the sum) | add + add + LN | **113/114 vs eager** (median 1.92x; FP16 2.61x), 106/114 vs torch.compile; 1.21x over separate Welford |
| `ccml_matmul_epilogue_*` (bias / GELU / residual on the accumulators) | GEMM + pointwise kernel | **54/60 vs ccml + separate**; 1.23x median over cuBLAS + separate at decode; up to 1.74x |

![Masked softmax fusion](../results/sm_75/plots/softmax_fusion.png)
![Layernorm fusion](../results/sm_75/plots/layernorm_fusion.png)

---

## 5. A real model: GPT-2 small with ccml kernels

`ccml_ext` registers every operator as a `torch.library` custom op with a fake/meta implementation, so **`torch.compile` traces straight through it**. `ccml_ext.patch_model(model)` swaps in **25 LayerNorms, 36 Linears, 12 fused Linear+GELU and all 12 attention softmaxes**, with the causal mask fused into the kernel. Source: [`model_parity.json`](../results/sm_75/pytorch_extension/model_parity.json), [`model_latency.csv`](../results/sm_75/pytorch_extension/model_latency.csv).

- **Accuracy:** WikiText-2 perplexity **37.75262 (ccml) vs 37.75889 (stock)**, a difference of **−0.017%**. All 48 latency rows pass the logits gate.
- **Faster than the like-for-like baseline in eager mode, on every shape.** The fair baseline is stock GPT-2 with the same unfused (eager) attention structure that ccml replaces:

| Batch × seq | Stock, eager attention (µs) | Best eager ccml (µs) | Speedup |
|---|---|---|---|
| 1 × 128 | 10,496 | 9,774 (full patch) | **1.07x** |
| 1 × 512 | 15,050 | 14,070 (full patch) | **1.07x** |
| 8 × 128 | 26,068 | 24,956 (norms + attention) | **1.04x** |
| 8 × 512 | 128,983 | 114,237 (norms + attention) | **1.13x** |

- **Integration evidence:** 86 extension tests pass. An Nsight Systems trace with NVTX ranges is committed ([`nsys/`](../results/sm_75/pytorch_extension/nsys/)), and per-op dispatch cost is measured separately ([`model_dispatch.csv`](../results/sm_75/pytorch_extension/model_dispatch.csv)).

![GPT-2 latency](../results/sm_75/plots/model_eager.png)

---

## 6. Roofline and profiler evidence

![FP16 GEMM roofline](../results/sm_75/plots/matmul_f16.png)
![Layernorm bandwidth](../results/sm_75/plots/layernorm_f16.png)
![Softmax bandwidth](../results/sm_75/plots/softmax_f16.png)

Ceilings are drawn from this session's **measured** peaks: 48.4 TFLOPS FP16 Tensor Core (WMMA microbenchmark), 7.65 TFLOPS FP32 and 227.6 GB/s copy. The theoretical values are shown alongside. Decode GEMMs sit far left on the bandwidth slope, which is why a kernel that exposes more parallelism (split-K) beats the vendor there. The row-wise operators run at the bandwidth ceiling.

Each optimization is tied to a hardware counter ([phase 15](results/phase-15-experiments.md#nsight-compute-evidence), [`profiles/sm_89/`](../profiles/sm_89/)):

| # | Optimization | Counter evidence |
|---|---|---|
| 1 | Register blocking | registers/thread 37 → 126 (8×8 outputs per thread) |
| 2 | Vectorized + conflict-free smem | smem bank conflicts **3,355,432 → 0** |
| 3 | Double buffering | long-scoreboard stalls/issue **1.456 → 0.022** |
| 4 | WMMA | tensor-pipe instructions **0 → 589,824** |
| 5 | mma.sync + ldmatrix | registers/thread 128 → 114 |
| 6 | Split-K | active warps **8.3% → 17.4%** on decode |
| 8 | Fused epilogue | 190.3 / 187.7 µs → **173.8 µs** |
| 9 | Welford | FP64 pipe 87% → 0; DRAM 13% → 77% |
| 11 | Vectorized layernorm | instructions **1.95 M → 1.02 M** |
| 12 | Fused residual layernorm | 34.9 + 36.6 µs → **18.6 µs** |
| 13 | Online softmax | instructions 115.6 M → 182.5 M: extra exp work in exchange for one fewer pass over memory, net 3.14x faster |

Hardware counters come from the local sm_89 GPU, because Kaggle blocks counter access ([`local.md`](local.md)). Every timing is from the T4.

---

## 7. All seven required experiments

| Experiment (reference.md §5) | Finding | Evidence |
|---|---|---|
| Tile / block size sweep | Tile choice alone is worth up to 3.96x at the median shape. 32×64×16 wins 31/32 decode shapes and 128×128×8 wins 13/15 large ones; this drives AUTO. | [phase 15](results/phase-15-experiments.md#tile-sweep), ![](../results/sm_75/plots/tile_sweep.png) |
| Shape sweep incl. odd sizes | 146 shapes across the three operators (76 matmul, 7 of them odd: 1, 7, 33, 1025, 4097, primes 769/3079). Every timed row passed the float64 gate. | [phase 15](results/phase-15-experiments.md#shape-sweep) |
| Dtype comparison | FP16 runs at a median **4.41x** the speed of FP32 on matched shapes; BF16 at 1.07x, and it beats cuBLAS's emulated BF16 on 37 shapes. | ![](../results/sm_75/plots/dtype.png) |
| Occupancy vs registers | Profiled kernels span 28–155 registers/thread. Register blocking (37 → 126 registers) trades occupancy for reuse and wins 3.98x; mma.sync lowers registers 128 → 114 and gains 1.81x. | ![](../results/sm_75/plots/occupancy.png) |
| Vectorized vs scalar | Matmul 1.34x median over all shapes (1.43x on large), layernorm 1.60x; shared-memory bank conflicts removed entirely | [log entries 2, 11](optimization-log.md) |
| Fusion vs separate | Masked softmax 2.00x, residual layernorm 1.21x, GEMM epilogue up to 1.32x | ![](../results/sm_75/plots/fusion.png) |
| End-to-end model latency | GPT-2 perplexity preserved, 1.04–1.13x over like-for-like eager | §5 |

---

## 8. Method

Every claim above rests on the following protocol ([phase 7](results/phase-7-measurement-infrastructure.md), [`benchmarking.md`](benchmarking.md), [`correctness.md`](correctness.md)):

- **Hardware:** Kaggle Tesla T4, driver 580.178.04, CUDA 13.0, torch 2.11.0+cu130, Triton 3.6.0. NVML records SM/memory clock, temperature and throttle reason on every row.
- **Timing:** CUDA events, ≥20 warmups, 100–200 timed iterations. Results are reported as median, p10/p90, IQR, min and a bootstrap 95% CI. Candidates are interleaved within a shape, and each operator's whole comparison runs in one session on one GPU.
- **Wins are strict:** ccml's upper CI bound must fall below the baseline's lower bound. Overlap counts as a tie.
- **Correctness gate first:** every timed row is checked against a float64 reference (CPU and PyTorch) with explicit per-dtype tolerances. **A row that fails the gate carries no timing; the harness enforces this in code.** The gate also catches vendor errors: cuBLAS FP16 fails it on 20 shapes, and those shapes are excluded rather than counted as wins.
- **Baselines:** cuBLAS (`cublasGemmEx`), cuBLASLt (heuristic top-1), cuDNN softmax, PyTorch eager, torch.compile `max-autotune`, Triton tutorial kernels, and ccml's own naive and unfused paths.

---

## 9. Scope and limits

These are reported in full in the phase documents. In summary:

- **Large FP16 GEMMs (M ≥ 512)** reach a median 0.61x of cuBLAS. Both sides run at the T4's 70 W power cap. The local counters explain each step between ccml rungs, but they cannot partition the remaining cuBLAS gap on the T4 ([phase 11](results/phase-11-tensor-cores.md)).
- **Softmax at 128 columns** and **many vocabulary-width rows** (≥ 30,522 columns × 128 rows) favour the baselines. The first is launch-latency bound. The second exceeds register residency ([phase 13](results/phase-13-softmax.md)).
- **GPT-2 against PyTorch's fused SDPA attention:** stock SDPA never materializes the score matrix. Against that baseline the eager ccml forward is 1.14–1.43x slower, and compiled/graph modes are slower too. The per-op dispatch cost is measured ([`model_dispatch.csv`](../results/sm_75/pytorch_extension/model_dispatch.csv)). A fused flash-style attention kernel is the natural next step.
- **Matmul `AUTO` is not tuned yet.** `ccml_matmul_*` with `CCML_MATMUL_AUTO` still resolves to the shared-memory tiled kernel (`src/matmul/matmul.cu:36`), so the decode wins above need `CCML_MATMUL_SPLIT_K` or `ops.linear`, which `patch_model` uses. The demo notebook's AUTO decode GEMM shows 0.18x of PyTorch for this reason.
- **BF16 torch.compile baseline.** On 29 BF16 row-wise pairs the torch.compile time equals the eager time exactly, which suggests Inductor fell back to eager. BF16 "vs torch.compile" counts should therefore be read as vs eager.
- **Measurement conditions:** clocks cannot be locked on Kaggle. Clocks are recorded per row. The matmul and softmax headline wins are clock-checked; the pooled win counts in §2.1 are confidence-interval comparisons, with clocks recorded but not normalized. Hardware counters come from sm_89 and timings from sm_75. BF16 Tensor Core kernels are verified on sm_89 only; the T4 has no BF16 Tensor Cores. Shapes come from published model architectures, not production traces.

---

## 10. Reproduce

Regenerate every table and figure from the committed CSVs (no GPU needed):

```sh
python scripts/report_comparisons.py
python scripts/plots.py
python scripts/roofline.py
python -m pytest scripts/tests -q
```

Build and test:

```sh
cmake --workflow --preset default
```

Re-run the GPU workload on Kaggle. The payload commit and every run are listed in the [run ledger](results/kaggle-run-ledger.md):

```sh
python cloud/kaggle/kaggle_run.py --jobs sanitize,matmul,layernorm,softmax,model --any-gpu
```

A guided walk-through is in [`notebooks/demo.ipynb`](../notebooks/demo.ipynb).

---

## Appendix: evidence index

| Phase | Document |
|---|---|
| 7 Measurement infrastructure | [phase-7](results/phase-7-measurement-infrastructure.md) |
| 8 FP16 / BF16 | [phase-8](results/phase-8-multi-dtype.md) |
| 9–10 Matmul ladder | [phase-9-10](results/phase-9-10-matmul-ladder.md) |
| 11 Tensor Cores, split-K, swizzle, fused epilogue | [phase-11](results/phase-11-tensor-cores.md) |
| 12 Layernorm | [phase-12](results/phase-12-layernorm.md) |
| 13 Softmax | [phase-13](results/phase-13-softmax.md) |
| 14 PyTorch extension + GPT-2 | [phase-14](results/phase-14-pytorch-extension.md) |
| 15 Experiments, roofline, ablation | [phase-15](results/phase-15-experiments.md) |
| Run ledger (every Kaggle run) | [kaggle-run-ledger](results/kaggle-run-ledger.md) |
| Optimization log (17 entries) | [optimization-log](optimization-log.md) |
| Raw data | [`results/sm_75/`](../results/sm_75/), [`profiles/sm_89/`](../profiles/sm_89/) |
| Specification | [reference.md](reference.md) |
