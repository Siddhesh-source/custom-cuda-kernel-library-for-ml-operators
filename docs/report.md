# When custom CUDA kernels pay off on a Tesla T4

## Abstract

We measured custom matrix multiplication, layer normalization and softmax kernels on transformer-shaped inputs.  
The timing device was a Tesla T4 (sm_75), with separate hardware-counter measurements on sm_89.  
On an FP16 GPT-2 small decode projection, split-K reached 1.58x the speed of the fastest passing cuBLAS-family baseline.  
Fusing a residual into Welford layer normalization gave a median 1.21× speedup over separate operations.  
Large FP16 GEMMs reached 0.61x cuBLAS performance, and eager GPT-2 with CCML took 1.14–1.43× stock latency.

Sources: [Tensor Core comparisons](results/phase-11-tensor-cores.md), [layernorm](results/phase-12-layernorm.md), [model latency](results/phase-14-pytorch-extension.md).

## Question and scope

When do shape and dtype justify replacing a general-purpose library kernel, and which optimization accounts for the gain? We compare dense matrix products (GEMMs), normalization across a hidden dimension, and numerically stable row-wise softmax. Decode shapes have few tokens and little independent work. Prefill processes many tokens together. The test set covers both, plus awkward dimensions that exercise boundary handling. The end-to-end check replaces operators in a GPT-2 forward pass. [Project specification](reference.md) · [shape manifest](../bench/shapes.json)

## Method

Kaggle supplied a Tesla T4 with a 70 W power cap. Clocks could not be locked. NVML sampled clocks, temperature and throttle state alongside timing. Each comparison uses one session, matching dtype, shape and cache condition. After 20 warmups, interleaved candidates were timed with CUDA events over 100–200 iterations. The harness reports the median, spread and bootstrap confidence interval. The tables below use warm L2. Cold-cache rows remain in the raw results. [Measurement protocol](results/phase-7-measurement-infrastructure.md) · [hardware](results/phase-11-tensor-cores.md)

Correctness precedes timing. The CPU and PyTorch float64 references check absolute and relative error. FP32 reduction tolerances depend on operation and reduction length. FP16 and BF16 add twice the storage unit roundoff to relative tolerance and a storage floor to absolute tolerance. Failed gates receive no time. Unsupported configurations remain unavailable. Final regression passed 11/11 CTest targets and 82 pytest tests. The expected deliberate out-of-memory diagnostic is identified in the sanitizer summary. [Tolerance formulas and exceptions](correctness.md) · [final regression](results/phase-12-layernorm.md)

Baselines comprise cuBLAS and cuBLASLt for GEMM, cuDNN for supported softmax cases, PyTorch eager, Inductor with max-autotune, and Triton where implemented. The naive CUDA kernel anchors the GEMM ladder. For each recorded baseline family we compare the fastest passing variant against the fastest passing CCML candidate on the same shape and dtype. A win requires CCML’s upper latency bound to fall below the baseline’s lower bound. The reverse gives a loss; overlapping intervals count as a tie. This describes the best measured variant. Deployment through AUTO can choose another. [Benchmarking details](benchmarking.md) · [comparison implementation](../scripts/report_comparisons.py)

## Library design

The public C ABI accepts device pointers, dimensions, algorithm enum and CUDA stream, and returns a status code. Host dispatch validates arguments and selects a dtype-specific launch. Explicit enums make neighboring implementations comparable. AUTO (S4) selects among eligible algorithms using shape and dtype. For layernorm it chooses warp-per-row for narrow rows, then vectorized loads, then Welford as width increases. Softmax also distinguishes width and dtype. The PyTorch cpp_extension binds these operators on the current stream; registered custom ops and fake implementations let torch.compile trace through the extension. The model patch swaps normalization, linear/epilogue and attention operations. [C headers](../include/ccml/) · [layernorm dispatch](../src/layernorm/layernorm.cu) · [softmax dispatch](../src/softmax/softmax.cu) · [extension](../python/ccml_ext/README.md)

## Operator results

### Kernel ladders

Each group follows one warm shape through successive kernels. Step speedup is the preceding median divided by the current median. Percent peak uses measured compute throughput for GEMM and measured copy bandwidth for row-wise operations. Effective warm-cache bandwidth can exceed the DRAM copy ceiling. The FP16 GEMM group starts a separate session and comparison. [Table values and raw source paths](../results/sm_75/report/ladders.csv)

| Operator / dtype | Shape | Kernel | Median µs | Step speedup | % measured peak |
| --- | --- | --- | --- | --- | --- |
| matmul f32 | gpt2s.ffn_up.m512 | naive | 6722.16 | — | 4.603 |
| matmul f32 | gpt2s.ffn_up.m512 | tiled | 4540.72 | 1.480 | 6.814 |
| matmul f32 | gpt2s.ffn_up.m512 | register_tiled | 1141.47 | 3.978 | 27.11 |
| matmul f32 | gpt2s.ffn_up.m512 | vectorized | 704.896 | 1.619 | 43.9 |
| matmul f32 | gpt2s.ffn_up.m512 | double_buffered | 609.28 | 1.157 | 50.78 |
| matmul f16 | gpt2s.ffn_up.m512 | double_buffered | 628.656 | — | 7.934 |
| matmul f16 | gpt2s.ffn_up.m512 | wmma | 249.216 | 2.523 | 20.01 |
| matmul f16 | gpt2s.ffn_up.m512 | mma_sync | 137.68 | 1.810 | 36.23 |
| layernorm f16 | h768.rows512 | two_pass | 102.656 | — | 6.753 |
| layernorm f16 | h768.rows512 | welford | 17.648 | 5.817 | 39.28 |
| layernorm f16 | h768.rows512 | warp_per_row | 10.112 | 1.745 | 68.55 |
| layernorm f16 | h768.rows512 | vectorized | 6.32 | 1.600 | 109.7 |
| softmax f16 | gpt2s.attn.s512 | block_per_row | 463.008 | — | 11.96 |
| softmax f16 | gpt2s.attn.s512 | online | 147.424 | 3.141 | 37.55 |
| softmax f16 | gpt2s.attn.s512 | warp_per_row | 57.344 | 2.571 | 96.53 |

Register blocking reuses data in registers; vectorized movement and conflict-free shared memory reduce load overhead. Double buffering overlaps loads with computation. WMMA and then explicit mma.sync use Tensor Cores. Split-K creates parallel work along the reduction dimension when the output grid is small. A block swizzle changes reuse across tiles; its gain depends on shape. The fused epilogue avoids a separate output pass. [Matmul ladder measurements](results/phase-9-10-matmul-ladder.md) · [Tensor Core step comparisons](results/phase-11-tensor-cores.md)

Welford combines mean and variance in a single reduction. A warp can hold a short row in registers and exchange values by shuffle. Vectorization changes memory instruction count. Fusing the residual saves an intermediate pass. In softmax the online reduction combines the running maximum and sum; warp-resident and block-resident forms retain intermediates, while split-row buys parallelism at the price of combining segments. Fused masking eliminates a separate scale/mask launch. [Layernorm and fusion](results/phase-12-layernorm.md) · [softmax and masking](results/phase-13-softmax.md)

### Shape-by-shape comparisons

Counts pool dtype–shape pairs within each operation. “Unavailable” means the comparison was attempted but lacked a passing pair. Baselines absent from an operator’s sweep were **not measured**. Separate denotes CCML followed by a separate pointwise operation. [Counts](../results/sm_75/report/counts.csv) · [every shape, both candidate names and latencies](../results/sm_75/report/shapes.csv)

| Operator | Baseline | Wins | Losses | Ties | Unavailable |
| --- | --- | --- | --- | --- | --- |
| layernorm | pytorch_eager | 86 | 22 | 6 | 0 |
| layernorm | torch_compile | 95 | 17 | 2 | 0 |
| layernorm | triton | 62 | 44 | 8 | 0 |
| layernorm_residual | ccml_separate | 83 | 30 | 1 | 0 |
| layernorm_residual | pytorch_eager | 113 | 1 | 0 | 0 |
| layernorm_residual | torch_compile | 106 | 7 | 1 | 0 |
| matmul | cublas | 64 | 141 | 3 | 20 |
| matmul | cublaslt | 65 | 140 | 3 | 20 |
| matmul | pytorch_eager | 66 | 139 | 3 | 20 |
| matmul | torch_compile | 66 | 139 | 3 | 20 |
| matmul | triton | 148 | 75 | 5 | 0 |
| matmul_epilogue | ccml_separate | 54 | 1 | 5 | 0 |
| matmul_epilogue | cublas | 20 | 19 | 2 | 19 |
| matmul_epilogue | cublaslt | 12 | 23 | 1 | 24 |
| softmax | cudnn | 33 | 26 | 5 | 32 |
| softmax | pytorch_eager | 72 | 15 | 9 | 0 |
| softmax | torch_compile | 83 | 12 | 1 | 0 |
| softmax | triton | 60 | 29 | 7 | 0 |
| softmax_masked | ccml_separate | 96 | 0 | 0 | 0 |
| softmax_masked | pytorch_eager | 96 | 0 | 0 | 0 |
| softmax_masked | torch_compile | 92 | 4 | 0 | 0 |

Representative warm FP16 comparisons, including wins and losses where present. [Source rows](../results/sm_75/report/shapes.csv)

| Operator | Shape | CCML | µs | Baseline | µs | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| layernorm | h1024.rows1 | vectorized | 6.08 | pytorch_eager | 10.24 | win |
| layernorm | h1024.rows2048 | vectorized | 40.48 | triton | 39.28 | loss |
| layernorm_residual | h1024.rows1 | fused_vectorized | 6.368 | pytorch_eager | 18.496 | win |
| layernorm_residual | odd.c1.rows4096 | fused_welford | 32.672 | torch_compile | 11.248 | loss |
| matmul | gpt2m.attn_out.m1 | splitk_16x128x32_w16x32 | 9.92 | cublas | 13.856 | win |
| matmul | gpt2m.attn_out.m1 | splitk_16x128x32_w16x32 | 9.92 | pytorch_eager | 8.96 | loss |
| matmul_epilogue | gpt2m.attn_out.m1 | fused_split_k | 10.912 | cublas | 16.24 | win |
| matmul_epilogue | gpt2m.attn_out.m2048 | fused_mma_sync | 270.56 | cublas | 233.472 | loss |
| softmax | gpt2m.attn.s1024 | warp_per_row | 290.544 | cudnn | 516.384 | win |
| softmax | gpt2m.attn.s1024 | warp_per_row | 290.544 | triton | 272.384 | loss |
| softmax_masked | gpt2m.attn.s1024.causal | fused_warp_per_row | 291.152 | pytorch_eager | 1009.66 | win |
| softmax_masked | gpt2m.attn.s2048.padding | fused_online | 2837.12 | torch_compile | 2759.42 | loss |

### Roofline and profiler evidence

The FP16 GEMM roofline plots work per byte against achieved throughput. The sloping ceiling is bandwidth times arithmetic intensity; the flat ceiling is compute throughput. Decode points can beat a vendor at a small fraction of peak because the output exposes little parallel work. For layernorm and softmax the CSVs record bytes but omit FLOPs. Their arithmetic intensity is **not measured**. The corresponding figures show effective bandwidth versus row width. [Plot method and session peaks](../scripts/roofline.py)

![FP16 GEMM roofline](../results/sm_75/plots/matmul_f16.png)
![Layernorm effective bandwidth](../results/sm_75/plots/layernorm_f16.png)
![Softmax effective bandwidth](../results/sm_75/plots/softmax_f16.png)

The optimization log connects each change to its hypothesis, measurement and remaining uncertainty. Nsight Compute hardware counters come from the local sm_89 GPU because Kaggle blocks counter access. Softmax counter evidence covers the online step; direct counters for the remaining softmax steps are **not measured**. [Launch-level evidence index](results/phase-15-experiments.md) · [counter access](local.md)

- [1. Matmul: register blocking](optimization-log.md#1-matmul-register-blocking-ccml_matmul_register_tiled) — `launch__registers_per_thread` in recorded launch order: 37, 126. [Counter CSV](../profiles/sm_89/matmul/tiled_vs_register_tiled_gpt2s.ffn_up.m512_metrics.csv)
- [2. Matmul: vectorized loads and conflict-free shared memory](optimization-log.md#2-matmul-vectorized-loads-and-conflict-free-shared-memory-ccml_matmul_vectorized) — `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` in recorded launch order: 3,35,54,432, 0. [Counter CSV](../profiles/sm_89/matmul/register_tiled_vs_vectorized_gpt2m.ffn_up.m2048_metrics.csv)
- [3. Matmul: double buffering](optimization-log.md#3-matmul-double-buffering-ccml_matmul_double_buffered) — `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` in recorded launch order: 1.455756, 0.021730. [Counter CSV](../profiles/sm_89/matmul/vectorized_vs_double_buffered_gpt2m.ffn_up.m2048_metrics.csv)
- [4. Matmul: Tensor Cores through WMMA](optimization-log.md#4-matmul-tensor-cores-through-wmma-ccml_matmul_wmma) — `sm__inst_executed_pipe_tensor.sum` in recorded launch order: 0.000000, 589824.000000. [Counter CSV](../profiles/sm_89/matmul/double_buffered_vs_wmma_gpt2s.ffn_up.m512_metrics.csv)
- [5. Matmul: `mma.sync` m16n8k8 + `ldmatrix` on a swizzled layout](optimization-log.md#5-matmul-mmasync-m16n8k8--ldmatrix-on-a-swizzled-layout-ccml_matmul_mma_sync) — `launch__registers_per_thread` in recorded launch order: 128, 114. [Counter CSV](../profiles/sm_89/matmul/wmma_vs_mma_sync_gpt2s.ffn_up.m512_metrics.csv)
- [6. Matmul: split-K for decode shapes](optimization-log.md#6-matmul-split-k-for-decode-shapes-enhancement-s2-ccml_matmul_split_k-ccml_matmul_split_k_atomic) — `sm__warps_active.avg.pct_of_peak_sustained_active` in recorded launch order: 8.326915, 17.412039, 17.324174. [Counter CSV](../profiles/sm_89/matmul/mma_sync_vs_split_k_gpt2s.ffn_down.m16_metrics.csv)
- [7. Matmul: threadblock swizzle](optimization-log.md#7-matmul-threadblock-swizzle-enhancement-s1-ccml_matmul_mma_sync_swizzled) — `dram__throughput.avg.pct_of_peak_sustained_elapsed` in recorded launch order: 15.605000, 15.766050, 15.965457, 16.956613. [Counter CSV](../profiles/sm_89/matmul/mma_sync_vs_swizzled_gpt2m.ffn_up.m2048_metrics.csv)
- [8. Matmul: fused bias / GELU / residual epilogue](optimization-log.md#8-matmul-fused-bias--gelu--residual-epilogue-enhancements-f1-b2-ccml_matmul_epilogue_dtype) — `gpu__time_duration.sum` in recorded launch order: 190.336000, 187.712000, 173.824000. [Counter CSV](../profiles/sm_89/matmul/fused_vs_unfused_gpt2s.attn_out.m2048_metrics.csv)
- [9. Layernorm: single-pass Welford in FP32 on pivot-shifted data](optimization-log.md#9-layernorm-single-pass-welford-in-fp32-on-pivot-shifted-data-ccml_layernorm_welford) — `smsp__inst_executed.sum` in recorded launch order: 109184.000000, 137632.000000. [Counter CSV](../profiles/sm_89/layernorm/two_pass_vs_welford_h4096.rows16_metrics.csv)
- [10. Layernorm: warp per row, row resident in registers](optimization-log.md#10-layernorm-warp-per-row-row-resident-in-registers-ccml_layernorm_warp_per_row) — `launch__registers_per_thread` in recorded launch order: 38, 80. [Counter CSV](../profiles/sm_89/layernorm/welford_vs_warp_per_row_h768.rows2048_metrics.csv)
- [11. Layernorm: 128-bit loads and stores on warp-per-row](optimization-log.md#11-layernorm-128-bit-loads-and-stores-on-warp-per-row-ccml_layernorm_vectorized) — `smsp__inst_executed.sum` in recorded launch order: 1949696.000000, 1019904.000000. [Counter CSV](../profiles/sm_89/layernorm/warp_per_row_vs_vectorized_h768.rows2048_metrics.csv)
- [12. Layernorm: fused residual + bias](optimization-log.md#12-layernorm-fused-residual--bias-enhancement-f2-ccml_layernorm_residual_dtype) — `gpu__time_duration.sum` in recorded launch order: 34.912000, 36.608000, 18.560000. [Counter CSV](../profiles/sm_89/layernorm/fused_vs_separate_h768.rows512_metrics.csv)
- [13. Softmax: online softmax in FP32, block per row](optimization-log.md#13-softmax-online-softmax-in-fp32-block-per-row-ccml_softmax_online) — `smsp__inst_executed.sum` in recorded launch order: 115605504.000000, 182451846.000000. [Counter CSV](../profiles/sm_89/softmax/block_per_row_vs_online_llama1b.attn.s1024_metrics.csv)
- [14. Softmax: warp per row, row resident in registers, 128-bit access](optimization-log.md#14-softmax-warp-per-row-row-resident-in-registers-128-bit-access-ccml_softmax_warp_per_row) — Direct hardware counters: not measured.
- [15. Softmax: a long row split across blocks](optimization-log.md#15-softmax-a-long-row-split-across-blocks-ccml_softmax_split_row) — Direct hardware counters: not measured.
- [16. Softmax: fused scale and mask](optimization-log.md#16-softmax-fused-scale-and-mask-enhancement-f3-ccml_softmax_masked_dtype) — Direct hardware counters: not measured.
- [17. Softmax: register-resident block per row for long rows](optimization-log.md#17-softmax-register-resident-block-per-row-for-long-rows-ccml_softmax_block_resident) — Direct hardware counters: not measured.

## End-to-end GPT-2

Stock FP16 perplexity was 37.75889; patched FP16 was 37.75262 on the recorded evaluation input. All 48 latency rows passed the logits gate. The extension suite reported 86 passed and 12 skipped; the skipped cases need BF16 Tensor Cores on newer hardware. Eager CCML took 1.14–1.43× the stock forward latency. Stock SDPA fuses attention, while the patched path incurs dispatch and launches that a single fast custom kernel cannot recover. In the decode-sized dispatch microbenchmark, 50 layernorm calls took a median 1414.45 µs through CCML and 572.688 µs through PyTorch eager. This includes wrapper and device work. [Dispatch CSV](../results/sm_75/pytorch_extension/model_dispatch.csv)

The eager-attention and no-linear controls, per-call dispatch CSV and captured NVTX ranges let a reader inspect these costs separately. [Model report](results/phase-14-pytorch-extension.md) · [latency, dispatch, parity and timeline](../results/sm_75/pytorch_extension/)

![GPT-2 latency by batch and sequence length](../results/sm_75/plots/model_eager.png)

## Where we lose and why

- **Large FP16 GEMM.** CCML reaches 0.61x the vendor on large shapes. Both encounter the power cap. Within the Tensor Core sweep SM clocks span 375–1590 MHz and the power-limit reason appears on 73% of rows. The local shared-memory, register and tensor-pipe counters explain changes between CCML rungs. They cannot partition the remaining cuBLAS gap on the T4. [Tensor Core measurements](results/phase-11-tensor-cores.md)
- **Vocabulary softmax.** Wide rows exceed the register-resident kernel’s capacity. Online and segmented variants reread input. Multiple long rows favor vendor or compiled kernels; a single decode row can favor split-row. [Softmax shape tables](results/phase-13-softmax.md)
- **Short attention rows.** At 128 columns, the measured loss is 4–29%. A small tensor leaves launch and tail latency exposed. Raw clocks alongside each representative row help distinguish this from sustained power throttling. [Softmax limitations](results/phase-13-softmax.md)
- **Full model.** Kernel-level gains cover only part of a forward pass. Eager dispatch, attention implementation and linear layers all change the comparison. The timeline covers eager execution on one shape; causal attribution across every shape and compiled mode is **not measured**. [Nsight trace and kernel summary](../results/sm_75/pytorch_extension/nsys/)

## Threats to validity

The T4 power cap changes clocks within a session. Interleaving reduces drift but does not impose equal frequencies. A local sm_89 counter trace and a T4 timing describe different architectures. Each comparison samples a single GPU instance, and synthetic tensors with model-derived dimensions do not reproduce production traffic, batching or cache history. Warm L2 favors repeated inputs; cold rows should be consulted for streaming workloads. Best-of-sweep selection also gives a more optimistic result than a fixed dispatch rule.

On 20 FP16 matmul shapes both vendor candidates failed the float64 gate. Those shapes support no latency claim against cuBLAS. BF16 Tensor Core execution on the T4 is **not measured**. [Gate failures and hardware limits](results/phase-11-tensor-cores.md) · [shape manifest](../bench/shapes.json)

## Reproduce

From the repository root with Python, pandas, NumPy and Matplotlib installed, rebuild the paired shape tables and figures from committed CSVs:

```sh
python scripts/report_comparisons.py
python scripts/plots.py
python -m pytest scripts/tests -q
```

To reproduce the GPU workload, use the recorded payload checkout and an authenticated Kaggle CLI. The runner builds for the assigned GPU. Compare timings only within the architecture and session that produced them. The command below launches new sessions when executed.

```sh
git switch --detach d7ff0c592463
python cloud/kaggle/kaggle_run.py --jobs sanitize,layernorm,model --any-gpu
```

[Payload and original run identifiers](results/kaggle-run-ledger.md) · [GPU runner](../cloud/kaggle/README.md)

## Appendix — source inventory

- [Phase 1 — Common CUDA infrastructure](results/phase-1-infrastructure.md)
- [Phase 2 — Layer normalization](results/phase-2-layernorm.md)
- [Phase 3 — Softmax](results/phase-3-softmax.md)
- [Phase 4 — Library consolidation](results/phase-4-library-refactor.md)
- [Phase 5 — PyTorch interface](results/phase-5-pytorch-interface.md)
- [Phase 6 — Matmul, and the first real-world case study](results/phase-6-case-study.md)
- [Phase 7: measurement infrastructure](results/phase-7-measurement-infrastructure.md)
- [Phase 8: FP16 and BF16 for every operator](results/phase-8-multi-dtype.md)
- [Phases 9-10: the matmul ladder (register blocking, vectorized loads, double buffering)](results/phase-9-10-matmul-ladder.md)
- [Phase 11: Tensor Cores vs cuBLAS (+ S1, S2, F1, B2)](results/phase-11-tensor-cores.md)
- [Phase 12 — final layernorm results](results/phase-12-layernorm.md)
- [Phase 13: Softmax, online and fused (+ S4, F3)](results/phase-13-softmax.md)
- [Phase 14 — GPT-2 extension and model results](results/phase-14-pytorch-extension.md)
- [Phase 15 experiments](results/phase-15-experiments.md)

[Run ledger](results/kaggle-run-ledger.md) · [all raw T4 results](../results/sm_75/) · [matmul ladder](../results/sm_75/matmul_ladder/) · [Tensor Core and epilogue CSVs](../results/sm_75/tensor_cores/) · [layernorm CSVs](../results/sm_75/layernorm_variants/) · [softmax CSVs](../results/sm_75/softmax_variants/) · [model CSVs](../results/sm_75/pytorch_extension/) · [local profiling artifacts](../profiles/sm_89/) · [specification](reference.md)
