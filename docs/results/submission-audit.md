# Submission audit (v1.0)

**Date:** 2026-12-01. **Commit audited:** `main` after `7b67aa8`.
The repository was audited clause by clause against [`reference.md`](../reference.md), then checked mechanically for provenance, architecture separation, gating and links.

## Specification clauses

| Clause | Requirement | Status | Evidence |
|---|---|---|---|
| Setup | `nvidia-smi`, `nvcc`, `ncu`, `nsys` verified; Python env with CUDA torch, triton, numpy, pandas, matplotlib, pytest; `src bench tests results docs scripts` | ✅ | [`scripts/setup_env.sh`](../../scripts/setup_env.sh); versions in `results/sm_75/*/env_*.txt`. Kaggle cannot bootstrap a venv, so the image interpreter is used and recorded |
| Method | Correctness tests before speed; compute-sanitizer memcheck + racecheck | ✅ | 11/11 CTest suites; memcheck, racecheck, initcheck and synccheck clean on every suite ([`final_sanitize/`](../../results/sm_75/final_sanitize/)) |
| Method | Warmup, CUDA events, median and spread of 100+ iterations | ✅ | Warmup 20 (`bench/support/timer.h`, `scripts/benchlib.py`); minimum iterations ≥ 100 in every committed T4 CSV; median, p10/p90, IQR, bootstrap CI columns |
| Method | Same GPU, clocks, dtype, shapes; watch throttling and other processes | ✅ | One session per operator. NVML SM/memory clock, temperature, throttle reason and other-process count on every row. Clocks cannot be locked on Kaggle; they are recorded instead, and the headline matmul and softmax wins are clock-checked |
| Method | Vendor baselines and % of hardware peak | ✅ | cuBLAS, cuBLASLt, cuDNN; `pct_peak_theory` and `pct_peak_measured` on every row |
| Method | Nsight Systems timelines, Nsight Compute metrics; small reports in repo | ✅ | 28 `.ncu-rep` + metric CSVs ([`profiles/sm_89/`](../../profiles/sm_89/)); GPT-2 `.nsys-rep` ([`pytorch_extension/nsys/`](../../results/sm_75/pytorch_extension/nsys/)) |
| Method | `CUDA_CHECK` on every call, `cudaGetLastError` on every launch | ✅ | All kernels launch through one macro (`src/common/launch.h:201`) that validates the config and calls `cudaGetLastError`; no unwrapped `cuda*` call in `src/` |
| §3 | Shape list from real models | ✅ | [`bench/shapes.json`](../../bench/shapes.json): 146 shapes from GPT-2 s/m, BERT-base, Llama-style 1B, plus odd sizes. No production shapes were supplied; this assumption is recorded in ROADMAP §4 |
| §3 | Matmul ladder naive → smem → register → float4 → double buffering → Tensor Cores, speedup per step | ✅ | [phases 9–10](phase-9-10-matmul-ladder.md), [phase 11](phase-11-tensor-cores.md), [report §3](../report.md#3-the-optimization-ladders) |
| §3 | Layernorm: block/warp per row, Welford/two-pass, shuffle, vectorized, residual/bias fusion | ✅ | [phase 12](phase-12-layernorm.md) |
| §3 | Softmax: stable, online, warp/block per row, fused scale/mask | ✅ | [phase 13](phase-13-softmax.md) |
| §3 | Correctness vs PyTorch float64, per-dtype tolerances FP32/FP16/BF16 | ✅ | [phase 8](phase-8-multi-dtype.md), [`correctness.md`](../correctness.md) |
| §3 | Harness: warmup, events, median, TFLOPS, GB/s, CSV | ✅ | [`benchmarking.md`](../benchmarking.md) |
| §3 | PyTorch extension via `torch.utils.cpp_extension`, droppable into a model | ✅ | [phase 14](phase-14-pytorch-extension.md) |
| §4 | Naive, eager, cuBLAS/cuDNN, torch.compile, best kernel per shape | ✅ | [`results/sm_75/report/shapes.csv`](../../results/sm_75/report/shapes.csv) (+ Triton) |
| §5 | Seven experiments | ✅ | [phase 15](phase-15-experiments.md), [report §7](../report.md#7-all-seven-required-experiments) |
| §6 | Latency, TFLOPS/%peak, GB/s/%peak, speedup, abs/rel error, occupancy, memory throughput, stall reasons | ✅ | CSV schema; NCU metric CSVs contain `sm__warps_active`, `dram__throughput`, `smsp__average_warps_issue_stalled_*` |
| §7 | Repository structure | ✅ | `src/{matmul,layernorm,softmax}`, `python/`, `bench/`, `tests/`, `profiles/`, `docs/`, `scripts/`, `CMakeLists.txt` |
| §9 | All kernels pass for each dtype | ✅ | BF16 Tensor Core variants SKIP on the T4 (no BF16 Tensor Cores) and pass on sm_89 |
| §9 | Shape-by-shape table vs cuBLAS / PyTorch | ✅ | `shapes.csv`, phase 11–13 tables |
| §9 | ≥1 operator beats the vendor on a target shape | ✅ | FP16 matmul vs cuBLAS, 21/23 decode shapes (19 clock-verified); softmax vs cuDNN, 33 shapes |
| §9 | Nsight Compute evidence for each major optimization | 🟡 | 13 of 17 optimizations. Softmax entries 14–17 have T4 timings and a mechanism analysis, but no counter report (elevated local prompt unavailable) |
| §9 | Python bindings usable in a model | ✅ | GPT-2 small, perplexity within 0.017% |
| §10 | Library + build system; harness + raw CSVs; profiling reports + rooflines; report + demo | ✅ | CMake presets; `results/sm_75/`; `profiles/`, `results/sm_75/plots/`; [report](../report.md), [demo](../../notebooks/demo.ipynb) |
| §11 | Never report speed for a failing kernel | ✅ | 0 timed non-PASS rows across all 21 committed T4 CSVs; the comparison script filters `gate == PASS` |
| §11 | Report honestly where we lose | ✅ | [report §9](../report.md#9-scope-and-limits); losses in every phase doc |
| §11 | Same GPU, dtype, clocks | ✅ | See Method row above |
| §11 | % of peak, not only speedup | ✅ | Every ladder and bandwidth table |

## Mechanical checks

| Check | Result |
|---|---|
| Every number in `report.md`, `README.md`, phase 12 and phase 14 appears in a committed CSV, log or results doc, or recomputes from one | ✅ 394 numbers scanned. The ones not found verbatim are roundings (37.75262 of 37.752617, 102.66 of 102.656) or ratios recomputed from CSV values (11.03x, 48.8x, 16.24x, 8.07x, 1.07/1.07/1.045/1.129x, 2.31x, 4.06x, 1.74x, 2.07x, 1.76x) |
| No table mixes architectures | ✅ Every T4 CSV header reads `Tesla T4 (cc 7.5)`. The report's matmul ladder table no longer carries sm_89 counter values; the counters live in their own table (report §6) |
| No speed for a failing row | ✅ 0 timed non-PASS rows |
| Markdown links resolve | ✅ every relative link in `README.md` and `docs/**` |
| No attribution or AI lines in commits or docs | ✅ all 114 commits authored by the repository owner; no `Co-Authored-By` or "Generated with" lines |

## Known gaps (documented, not hidden)

- Nsight Compute counters for softmax entries 14–17 (see above).
- `notebooks/demo.ipynb` is committed with outputs cleared. Its numbers come from the committed CSVs; it was not executed in a GPU session for v1.0.
- Clocks cannot be locked on Kaggle. They are recorded per row; pooled win counts are CI comparisons without clock normalization.
