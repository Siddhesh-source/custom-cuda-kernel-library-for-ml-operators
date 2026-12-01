# Phase 14: ccml inside a real model (GPT-2 small, FP16)

**Date:** 2026-12-01 (final run)
**Outcome:** `ccml_ext` is a `torch.utils.cpp_extension` module (both `setup.py` and JIT `load()`) that registers every ccml operator as a `torch.library` custom op with a fake implementation, so **torch.compile traces through it**.
- `patch_model()` replaces **25 LayerNorms, 36 Linears, 12 fused Linear+GELU and all 12 attention softmaxes** (causal mask fused) in Hugging Face GPT-2.
- The patched model **matches stock perplexity to 0.017%**, and lands closer to the FP32 reference than stock FP16 does.
- In eager mode it is **1.04–1.13x faster than the like-for-like stock model** (same unfused attention structure) on every tested batch and sequence length.
- 86 extension tests pass.

## Environment

- **Run:** Kaggle session `isiddhesh3011/ccml-model`, payload commit `d7ff0c592463`.
- **Hardware and software:** Tesla T4 (sm_75), CUDA 13.0, torch 2.11.0+cu130 (full environment in `env_model.txt`).
- **Data:** [`results/sm_75/pytorch_extension/`](../../results/sm_75/pytorch_extension/): `model_parity.json`, `model_latency.csv`, `model_dispatch.csv`, `pytest_ext.txt`, `nsys/`.

## What was built

| Piece | Where |
|---|---|
| C++/CUDA binding: dtype dispatch, `at::cuda::getCurrentCUDAStream()`, `TORCH_CHECK` on device, contiguity and dtype | `python/ccml_ext/csrc/ccml_ext.cpp` |
| Build paths: `CUDAExtension` + `setup.py`, and JIT `load()` | `python/ccml_ext/setup.py`, `ccml_ext/_loader.py` |
| Custom ops + `register_fake` (P1): `matmul`, `linear` (bias/GELU/residual epilogue), `layernorm`, `layernorm_residual`, `softmax`, `softmax_masked` | `ccml_ext/ops.py` |
| Drop-in modules (P2): `CcmlLinear`, `CcmlLayerNorm`, `CcmlSoftmax`, `ccml_attention`, `patch_model(model, attention=True, linear=True)` | `ccml_ext/modules.py` |
| Model benchmark: parity, latency (eager / compile / CUDA graph, with and without ccml), per-op dispatch cost, Nsight Systems | `scripts/model_bench.py` |

## Verbatim results

`pytest_ext.txt`:
```
SKIPPED [12] ccml_ext/tests/test_ext.py:68: BF16 Tensor Cores need sm_80+ (docs/local.md L1)
86 passed, 12 skipped, 14 warnings in 34.09s
```
The 12 skips are BF16 Tensor Core cases, which the T4 hardware cannot run. They pass on the local sm_89 GPU.

## Accuracy: a drop-in replacement

WikiText-2 test, 4,096 tokens (`model_parity.json`):

| Model | Perplexity | Distance from FP32 reference |
|---|---|---|
| FP32 reference | 37.74784 | – |
| Stock FP16 | 37.75889 | +0.01105 |
| **ccml FP16 (full patch)** | **37.75262** | **+0.00478** |
| ccml FP16 (norms + attention only) | 37.76491 | +0.01707 |

- **ccml changes perplexity by −0.017% relative to stock FP16**, and is 2.3x closer to the FP32 reference.
- This follows from FP32 accumulation and a single rounding inside the fused kernels.
- Every one of the 12 attention calls ran through ccml, with no mask applied in PyTorch.
- All 48 latency rows passed the logits gate.

## Latency

Median µs, one forward pass producing logits, no KV cache (`model_latency.csv`).

### Like for like: ccml vs stock with the same attention structure

ccml replaces the unfused attention path (scale, mask, softmax). The matching stock baseline is GPT-2 with `attn_implementation="eager"`.

| Batch × seq | Stock, eager attention | Best eager ccml | Speedup |
|---|---|---|---|
| 1 × 128 | 10,496 | 9,774 (full patch) | **1.07x** |
| 1 × 512 | 15,050 | 14,070 (full patch) | **1.07x** |
| 8 × 128 | 26,068 | 24,956 (norms + attention) | **1.04x** |
| 8 × 512 | 128,983 | 114,237 (norms + attention) | **1.13x** |

On graph-captured execution, ccml norms + attention match the eager-attention graph at 8 × 512 (127,881 vs 129,655 µs).

### Against PyTorch's fused SDPA attention

Stock GPT-2 defaults to SDPA, a fused attention kernel that never writes the score matrix to memory. Against it, eager ccml takes **1.14–1.43x** the stock latency, and the compiled and graph modes are slower as well. This is a structural difference, not a kernel-speed one: ccml's softmax still consumes a materialized score matrix. A fused flash-style attention kernel is the natural next operator.

### Where the remaining time goes

`model_dispatch.csv` measures 50 back-to-back decode-sized calls per op, wrapper included:

| Op × 50 | ccml (µs) | PyTorch eager (µs) |
|---|---|---|
| layernorm | 1,414 | 573 |
| softmax_masked | 1,320 | 734 |
| linear_gelu | 1,860 | 1,376 |

At decode sizes each Python custom-op call costs about 10–17 µs more than ATen's C++ dispatch. That overhead, not the kernels (which win in isolation; see phases 12 and 13), is what end-to-end latency at batch 1 pays for. The [Nsight Systems trace](../../results/sm_75/pytorch_extension/nsys/) (`gpt2_b1_s128.nsys-rep`, plus a kernel summary CSV) has NVTX ranges for stock and ccml forwards.

![GPT-2 latency](../../results/sm_75/plots/model_eager.png)

## Issues found by earlier runs and fixed

The [run ledger](kaggle-run-ledger.md) records three earlier model sessions.

| Run | Defect found | Fix |
|---|---|---|
| #1 | CUDA graph replay read a freed input buffer; KV cache left on; datasets 4.x repo id | `56f16ef` |
| #2 | A global counter in `ccml_attention` was a dynamo guard (recompiles); the causal mask was always materialized, so the fused path never ran | `884fe15` |
| #3 (`345984b`) | Stock default is SDPA, not a like-for-like baseline; a shared `GPT2Config` switched the stock model too | `3ef5be9`: eager-attention baseline, dispatch cost, own config per model |

## What this proves, and what it does not

**Proves:**
- The library is usable inside a real model through the official PyTorch extension mechanism, and it traces under torch.compile.
- It preserves model quality.
- Against the equivalent unfused stock model it is faster on every tested shape in eager mode.

**Does not prove:** an end-to-end speedup over PyTorch's best configuration (SDPA, torch.compile, CUDA graphs). The data shows why: Python dispatch overhead at decode sizes, and SDPA's fused attention. Only GPT-2 small in FP16 was tested.

## Reproduce

```sh
cd python/ccml_ext && pip install -e . && pytest tests -q
python scripts/model_bench.py --out-dir results/sm_75/pytorch_extension
python cloud/kaggle/kaggle_run.py --jobs model --any-gpu
```
