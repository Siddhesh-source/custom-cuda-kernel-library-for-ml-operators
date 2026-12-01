# Phase 15 experiments

All T4 comparisons use passing, warm-cache rows. Speedups pair the same shape within a session before taking the median. Baseline includes eligible vendor and framework implementations. Rooflines use the ratio of throughput to effective bandwidth. Row-wise CSVs omit FLOP counts, so their plots show bandwidth against row width. Ceilings come from each session’s peak JSON. BF16 matmul uses the FP32 SIMT ceiling on T4.

## Tile sweep

How much does tile choice change latency?

Data: `results/sm_75/matmul_ladder/matmul.csv`

![Tile sweep](../../results/sm_75/plots/tile_sweep.png)

- The slowest tested tile costs 3.96× the fastest at the median shape.
- Cells compare configurations within a row.
- Blank cells lack a passing measurement.

Reproduce with `python scripts/plots.py`.

## Shape sweep

Does shape affect achieved matmul throughput?

Data: `results/sm_75/tensor_cores/matmul.csv`

![Shape sweep](../../results/sm_75/plots/matmul_f16.png)

- The sweep includes 76 passing shape tags, including 7 tagged odd.
- Each marker selects the lowest measured latency in its group.
- The ceilings describe this T4 session.

Reproduce with `python scripts/plots.py`.

## Dtype comparison

How does the fastest CCML implementation change with dtype?

Data: `results/sm_75/tensor_cores/matmul.csv`

![Dtype comparison](../../results/sm_75/plots/dtype.png)

- bf16: median 1.07× FP32 speed across matched shapes.
- f16: median 4.41× FP32 speed across matched shapes.
- f32: median 1.00× FP32 speed across matched shapes.

Reproduce with `python scripts/plots.py`.

## Occupancy versus registers

How much occupancy did the profiled kernels achieve?

Data: `profiles/sm_89/**/*metrics.csv`

![Occupancy versus registers](../../results/sm_75/plots/occupancy.png)

- Register counts span 28–155 per thread.
- Points represent individual profiled launches.
- Shared memory and block geometry also affect occupancy.

Reproduce with `python scripts/plots.py`.

## Vectorized versus scalar

What changes from register tiling to vectorized loads?

Data: `results/sm_75/matmul_ladder/matmul.csv`

![Vectorized versus scalar](../../results/sm_75/plots/ladder.png)

- Median paired speedup is 1.34×.
- The comparison uses default variants for both steps.
- The step also changes shared-memory layout.

Reproduce with `python scripts/plots.py`.

## Fusion versus separate

Does fusing the epilogue reduce latency?

Data: `results/sm_75/tensor_cores/matmul_epilogue.csv`

![Fusion versus separate](../../results/sm_75/plots/fusion.png)

- mma_sync: median separate/fused latency 1.02×.
- split_k: median separate/fused latency 1.07×.
- Residual layernorm: vectorized median 1.16× separate/fused.
- Residual layernorm: welford median 1.21× separate/fused.

Reproduce with `python scripts/plots.py`.

Masked softmax pairs from `results/sm_75/softmax_variants/softmax_masked.csv`: online 1.29×, warp_per_row 2.26×.

![Masked softmax fusion](../../results/sm_75/plots/softmax_fusion.png)

![Layernorm fusion](../../results/sm_75/plots/layernorm_fusion.png)

## End-to-end latency

Does swapping kernels speed up GPT-2?

Data: `results/sm_75/pytorch_extension/model_latency.csv`

![End-to-end latency](../../results/sm_75/plots/model_eager.png)

- Eager CCML / stock latency spans 1.14–1.43×.
- Each pair uses the same batch and sequence length.
- The CSV also records compiled and CUDA graph forwards.

Reproduce with `python scripts/plots.py`.

## Step-wise ablation

Removing each step means reverting to its predecessor in the optimization log. The cost is predecessor latency divided by successor latency on matched shapes. These comparisons cannot isolate interactions or predict leave-one-out effects on the final kernel.

| Optimization | Removed / predecessor | Median cost |
|---|---|---:|
| tiled | naive | 1.41× |
| register_tiled | tiled | 1.44× |
| vectorized | register_tiled | 1.34× |
| double_buffered | vectorized | 1.17× |

## Nsight Compute evidence

Kaggle blocks access to performance counters (local.md L3). These measurements come from the local sm_89 GPU. Values follow launch order in each CSV.

| Optimization comparison | Counter CSV | Registers/thread |
|---|---|---:|
| fused_vs_separate_h768.rows512 | [fused_vs_separate_h768.rows512_metrics.csv](../../profiles/sm_89/layernorm/fused_vs_separate_h768.rows512_metrics.csv) | 62, 40, 64 |
| fused_vs_separate_h768.rows8192 | [fused_vs_separate_h768.rows8192_metrics.csv](../../profiles/sm_89/layernorm/fused_vs_separate_h768.rows8192_metrics.csv) | 62, 40, 64 |
| two_pass_vs_welford_h4096.rows16 | [two_pass_vs_welford_h4096.rows16_metrics.csv](../../profiles/sm_89/layernorm/two_pass_vs_welford_h4096.rows16_metrics.csv) | 37, 38 |
| two_pass_vs_welford_h768.rows8192 | [two_pass_vs_welford_h768.rows8192_metrics.csv](../../profiles/sm_89/layernorm/two_pass_vs_welford_h768.rows8192_metrics.csv) | 37, 38 |
| warp_per_row_vs_vectorized_h768.rows2048 | [warp_per_row_vs_vectorized_h768.rows2048_metrics.csv](../../profiles/sm_89/layernorm/warp_per_row_vs_vectorized_h768.rows2048_metrics.csv) | 78, 55 |
| warp_per_row_vs_vectorized_h768.rows8192 | [warp_per_row_vs_vectorized_h768.rows8192_metrics.csv](../../profiles/sm_89/layernorm/warp_per_row_vs_vectorized_h768.rows8192_metrics.csv) | 78, 55 |
| welford_vs_warp_per_row_h768.rows2048 | [welford_vs_warp_per_row_h768.rows2048_metrics.csv](../../profiles/sm_89/layernorm/welford_vs_warp_per_row_h768.rows2048_metrics.csv) | 38, 80 |
| welford_vs_warp_per_row_h768.rows8192 | [welford_vs_warp_per_row_h768.rows8192_metrics.csv](../../profiles/sm_89/layernorm/welford_vs_warp_per_row_h768.rows8192_metrics.csv) | 38, 80 |
| double_buffered_vs_wmma_gpt2s.ffn_up.m512 | [double_buffered_vs_wmma_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/double_buffered_vs_wmma_gpt2s.ffn_up.m512_metrics.csv) | 124, 123 |
| double_buffered_vs_wmma_gpt2s.qkv.m16 | [double_buffered_vs_wmma_gpt2s.qkv.m16_metrics.csv](../../profiles/sm_89/matmul/double_buffered_vs_wmma_gpt2s.qkv.m16_metrics.csv) | 124, 123 |
| fused_vs_unfused_gpt2s.attn_out.m2048 | [fused_vs_unfused_gpt2s.attn_out.m2048_metrics.csv](../../profiles/sm_89/matmul/fused_vs_unfused_gpt2s.attn_out.m2048_metrics.csv) | 114, 114, 114 |
| fused_vs_unfused_gpt2s.ffn_up.m2048 | [fused_vs_unfused_gpt2s.ffn_up.m2048_metrics.csv](../../profiles/sm_89/matmul/fused_vs_unfused_gpt2s.ffn_up.m2048_metrics.csv) | 114, 114, 114 |
| mma_sync_vs_split_k_gpt2s.ffn_down.m16 | [mma_sync_vs_split_k_gpt2s.ffn_down.m16_metrics.csv](../../profiles/sm_89/matmul/mma_sync_vs_split_k_gpt2s.ffn_down.m16_metrics.csv) | 114, 94, 94 |
| mma_sync_vs_split_k_llama1b.attn_out.m16 | [mma_sync_vs_split_k_llama1b.attn_out.m16_metrics.csv](../../profiles/sm_89/matmul/mma_sync_vs_split_k_llama1b.attn_out.m16_metrics.csv) | 114, 94, 94 |
| mma_sync_vs_swizzled_gpt2m.ffn_up.m2048 | [mma_sync_vs_swizzled_gpt2m.ffn_up.m2048_metrics.csv](../../profiles/sm_89/matmul/mma_sync_vs_swizzled_gpt2m.ffn_up.m2048_metrics.csv) | 114, 114, 114, 114 |
| mma_sync_vs_swizzled_llama1b.ffn_up.m2048 | [mma_sync_vs_swizzled_llama1b.ffn_up.m2048_metrics.csv](../../profiles/sm_89/matmul/mma_sync_vs_swizzled_llama1b.ffn_up.m2048_metrics.csv) | 114, 114, 114, 114 |
| register_tiled_vs_vectorized_gpt2m.ffn_up.m2048 | [register_tiled_vs_vectorized_gpt2m.ffn_up.m2048_metrics.csv](../../profiles/sm_89/matmul/register_tiled_vs_vectorized_gpt2m.ffn_up.m2048_metrics.csv) | 126, 155 |
| register_tiled_vs_vectorized_gpt2s.ffn_up.m512 | [register_tiled_vs_vectorized_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/register_tiled_vs_vectorized_gpt2s.ffn_up.m512_metrics.csv) | 126, 155 |
| tiled_vs_register_tiled_gpt2s.ffn_up.m512 | [tiled_vs_register_tiled_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/tiled_vs_register_tiled_gpt2s.ffn_up.m512_metrics.csv) | 37, 126 |
| tiled_vs_register_tiled_gpt2s.qkv.m16 | [tiled_vs_register_tiled_gpt2s.qkv.m16_metrics.csv](../../profiles/sm_89/matmul/tiled_vs_register_tiled_gpt2s.qkv.m16_metrics.csv) | 37, 126 |
| vectorized_vs_double_buffered_gpt2m.ffn_up.m2048 | [vectorized_vs_double_buffered_gpt2m.ffn_up.m2048_metrics.csv](../../profiles/sm_89/matmul/vectorized_vs_double_buffered_gpt2m.ffn_up.m2048_metrics.csv) | 128, 127 |
| vectorized_vs_double_buffered_gpt2s.ffn_up.m512 | [vectorized_vs_double_buffered_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/vectorized_vs_double_buffered_gpt2s.ffn_up.m512_metrics.csv) | 128, 127 |
| wmma_vs_mma_sync_gpt2s.ffn_up.m512 | [wmma_vs_mma_sync_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/wmma_vs_mma_sync_gpt2s.ffn_up.m512_metrics.csv) | 128, 114 |
| wmma_vs_mma_sync_gpt2s.qkv.m16 | [wmma_vs_mma_sync_gpt2s.qkv.m16_metrics.csv](../../profiles/sm_89/matmul/wmma_vs_mma_sync_gpt2s.qkv.m16_metrics.csv) | 128, 114 |
| wmma_vs_mma_sync_spilling_gpt2s.ffn_up.m512 | [wmma_vs_mma_sync_spilling_gpt2s.ffn_up.m512_metrics.csv](../../profiles/sm_89/matmul/wmma_vs_mma_sync_spilling_gpt2s.ffn_up.m512_metrics.csv) | 128, 128 |
| wmma_vs_mma_sync_spilling_gpt2s.qkv.m16 | [wmma_vs_mma_sync_spilling_gpt2s.qkv.m16_metrics.csv](../../profiles/sm_89/matmul/wmma_vs_mma_sync_spilling_gpt2s.qkv.m16_metrics.csv) | 128, 128 |
| block_per_row_vs_online_llama1b.attn.s1024 | [block_per_row_vs_online_llama1b.attn.s1024_metrics.csv](../../profiles/sm_89/softmax/block_per_row_vs_online_llama1b.attn.s1024_metrics.csv) | 33, 28 |
| block_per_row_vs_online_vocab32000.rows16 | [block_per_row_vs_online_vocab32000.rows16_metrics.csv](../../profiles/sm_89/softmax/block_per_row_vs_online_vocab32000.rows16_metrics.csv) | 33, 28 |
