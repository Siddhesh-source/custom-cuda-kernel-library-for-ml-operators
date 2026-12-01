# ccml: Custom CUDA Kernel Library for ML Operators

Hand-written CUDA C++ kernels for the three operators at the core of every transformer (**matrix multiplication, layer normalization and softmax**) in **FP32, FP16 and BF16**.
- **22 kernel algorithms**, from naive loops to Tensor Core `mma.sync` with split-K, plus fused epilogues.
- A stable C ABI.
- A `torch.utils.cpp_extension` binding that drops into Hugging Face GPT-2.
- Every number below was measured on a **Tesla T4** against **cuBLAS, cuBLASLt, cuDNN, PyTorch eager, torch.compile (max-autotune) and Triton**. Every timed row first passed a float64 correctness gate.

**[Read the technical report →](docs/report.md)**

## Headline results (Tesla T4, sm_75)

| | Result |
|---|---|
| **Overall** | ccml is faster in **1,572 of 2,521** decided shape × dtype × baseline comparisons (non-overlapping 95% CIs) |
| **Fused masked softmax** | beats PyTorch eager on **96/96** shapes (median **3.18x**, up to **5.91x**), torch.compile on **92/96** |
| **Fused residual layernorm** | beats PyTorch eager on **113/114** (median **1.92x**, up to **14.5x**), torch.compile on **106/114** |
| **Layernorm** | beats torch.compile on **95/114** (FP32 **38/38**), at **95–98%** of DRAM bandwidth |
| **Softmax** | beats torch.compile on **83/96** (median **1.94x**, up to **7.04x**); **4.06x over cuDNN** on a vocabulary row; 93–111% of DRAM bandwidth |
| **Matmul vs cuBLAS** | FP16 Tensor Cores + split-K win **21 of 23 decode shapes** (up to **1.76x**); BF16 wins 37 shapes (up to **2.07x**); beats Triton on **148/228** |
| **Optimization ladders** | matmul **11.0x** (FP32) and **48.8x** (FP32 naive → FP16 `mma.sync`); layernorm **16.2x**; softmax **8.1x** |
| **GPT-2 small** | perplexity within **0.017%** of stock (closer to FP32 than stock FP16); **1.04–1.13x faster** than the like-for-like eager model |
| **Quality** | 11/11 CTest suites, 82 + 86 Python tests; compute-sanitizer memcheck, racecheck, initcheck and synccheck clean |

![Per-step speedups](results/sm_75/plots/ladder.png)

Losses are documented too. Large FP16 GEMMs run at 0.61x of cuBLAS. GPT-2 is slower than PyTorch's fused SDPA attention path. See the [report §9](docs/report.md#9-scope-and-limits).

## Quick start

```python
import torch, ccml_ext
from transformers import GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained("gpt2").half().cuda()
ccml_ext.patch_model(model)          # LayerNorm, Linear(+GELU), attention softmax -> ccml

scores = torch.randn(8, 12, 128, 128, device="cuda", dtype=torch.half)
p = ccml_ext.ops.softmax_masked(scores, scale=0.125, causal_q=128)  # fused scale + causal mask + softmax
x = torch.randn(512, 768, device="cuda", dtype=torch.half)
y = ccml_ext.ops.layernorm(x)                                       # also torch.ops.ccml.layernorm
```

A guided tour (build, correctness, model swap, plots) is in [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Dependencies

The CUDA runtime. That is the entire list.

The optional Python binding adds numpy and pytest. Its `custom_*` functions
operate on CUDA tensors and so need a CUDA-enabled PyTorch; the numpy entry
points and the C++ test suite work with a CPU-only build.

## Build and test

One command builds everything:

    cmake --workflow --preset build

One command builds everything and runs every correctness test:

    cmake --workflow --preset default

Or the steps separately:

    cmake --preset default          # configure
    cmake --build --preset default  # build
    ctest --preset default          # test

Each suite runs independently:

    ctest --preset default -R softmax
    build/default/bin/ccml_test_softmax large_positive

The default preset targets `sm_75`, the Kaggle Tesla T4 that is this project's
GPU target. For another GPU:

    cmake -B build/mygpu -G Ninja -DCCML_CUDA_ARCHITECTURES=89
    cmake --build build/mygpu

**All GPU work runs on Kaggle:**

    python cloud/kaggle/kaggle_run.py

See [`cloud/`](cloud/README.md). The few components that need a local GPU are
listed in [docs/local.md](docs/local.md).

## Usage

All tensors are **device** pointers, row-major and contiguous. Every entry point
returns a `ccml_status`; nothing throws, nothing aborts, nothing prints.

```c
#include <ccml/ccml.h>

float *x, *y;            /* device pointers, [rows, cols] */
float *gamma, *beta;     /* device pointers, [cols], or NULL */

ccml_status status = ccml_softmax_f32(y, x, rows, cols,
                                      CCML_SOFTMAX_AUTO, stream);
if (status != CCML_SUCCESS) {
    fprintf(stderr, "%s: %s\n",
            ccml_status_string(status),   /* what went wrong */
            ccml_last_error_string());    /* the detail, including CUDA's own */
}

status = ccml_layernorm_f32(y, x, gamma, beta, rows, cols, 1e-5f,
                            CCML_LAYERNORM_AUTO, stream);

/* Operators are asynchronous. Reading y before synchronising is a race. */
ccml_stream_synchronize(stream);
```

`examples/usage.cpp` is this code, compiled and runnable:

    build/default/bin/ccml_usage

From PyTorch, operating directly on CUDA tensors with no copy, on PyTorch's
current stream:

```python
import torch, ccml

y = ccml.custom_softmax(torch.randn(64, 1024, device="cuda"))
z = ccml.custom_layernorm(torch.randn(4, 16, 768, device="cuda"))
```

A tensor on the CPU, of the wrong dtype, or non-contiguous is **rejected with an
explanation, never converted silently** — each of those is a cost the caller
should choose. See [python/README.md](python/README.md).

### API conventions

Every operator follows the same shape, so learning one teaches the rest:

    ccml_<operator>_<f32|f16|bf16>(output, inputs..., dimensions..., parameters...,
                                   algo, stream)

- **Storage type in the name.** `float*`, `ccml_f16*` or `ccml_bf16*` (16-bit
  structs laid out exactly like CUDA's `__half` / `__nv_bfloat16`). Math is
  float32 or wider for every type.
- **Output first**, then inputs, then shape, then operator parameters.
- **Row-major, contiguous.** No strides, no transpose flags, no broadcasting.
- **Device pointers**, never owned by the library.
- **Last dimension is the reduced one** for row-wise operators. Collapse leading
  dimensions into `rows`: a `[batch, seq, hidden]` tensor normalized over hidden
  is `rows = batch*seq, cols = hidden`.
- **`algo`** selects a kernel variant; `..._AUTO` picks the current default. An
  unbuilt variant returns `CCML_ERROR_NOT_IMPLEMENTED` rather than silently
  falling back to a different one.
- **`stream`** may be `NULL` for the default stream. The library never creates
  or owns streams.

Symbols are prefixed `ccml_` rather than `custom_` because a C library has no
namespaces and must not collide with anything else a caller links. The full set
of rules is in [`include/ccml/types.h`](include/ccml/types.h).

## Layout

| Path | Contents |
|---|---|
| `include/ccml/` | Public C ABI. The entire consumer surface |
| `src/<op>/<op>.cu` | Host wrapper: validation, launch config, dispatch |
| `src/<op>/<op>_kernels.cuh` | Device code only. The optimization surface |
| `src/common/` | Error handling, launch validation, block reduction, device query |
| `support/` | Device buffers, RNG, RAII streams and events — shared by tests and benchmarks |
| `tests/` | Correctness, one executable per suite. No timing |
| `bench/` | Timing. No assertions, not registered with CTest |
| `python/` | PyTorch extension `ccml_ext` (`torch.utils.cpp_extension`, custom ops, GPT-2 patch); ctypes binding for C-ABI tests |
| `examples/` | Public-API-only consumers |
| `cloud/` | Kaggle runner: all GPU builds, tests, benchmarks and profiling |
| `profiles/` | Small Nsight Compute / Nsight Systems reports |
| `scripts/` | Setup, sanitizer, sweeps, roofline, remote runs |
| `docs/` | Technical report, design rationale, correctness evidence, per-phase results |
| `notebooks/` | Demo notebook |
| `results/sm_75/` | Raw T4 CSVs, sanitizer logs, plots |

Rules the layout enforces: the library depends on nothing but the CUDA runtime;
device code lives only in `*_kernels.cuh`; operators never include each other;
and shared device utilities live in `src/common/`, not copied between operators.

## Documentation

**Start with:** [Technical report](docs/report.md) · [Phase results](docs/results/README.md) · [Optimization log](docs/optimization-log.md) · [Kaggle run ledger](docs/results/kaggle-run-ledger.md)

**Specification and plan:**

- [Reference](docs/reference.md): the binding project specification
- [Project overview](docs/PROJECT_OVERVIEW.md) · [Roadmap](docs/ROADMAP.md) ·
  [Enhancements](docs/enhancements.md)

**Start here if you are new to CUDA:**

- [Foundations](docs/foundations.md) — every concept this project uses, built up
  from nothing, with small examples. Written for someone who knows C++ but has
  never written a GPU kernel. Each idea is tied to a file or a measurement from
  this repository.
- [Concepts, part 2](docs/concepts2.md) — what we learned measuring, verifying
  and optimizing: honest timing, percent of peak, tolerances, FP16/BF16,
  register blocking, reading a profiler, and the practical lessons.

**Reference:**

- [Design](docs/design.md) — algorithm choices and the reasoning behind them
- [Correctness](docs/correctness.md) — method, tolerance policy, measured errors
- [Benchmarking](docs/benchmarking.md) — measurement method, baselines, CSV schema
- [Build](docs/build.md) — requirements, options, troubleshooting
- [Local GPU components](docs/local.md) — the only items that cannot run on Kaggle
- [Phase results](docs/results/README.md) — measured output from each phase

Every phase ends with tests under `tests/` and a results document under
`docs/results/`, recording what was observed on real hardware rather than what
was intended.

## License

MIT. See [LICENSE](LICENSE).
