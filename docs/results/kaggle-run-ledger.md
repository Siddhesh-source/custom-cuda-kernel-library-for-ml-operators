# Kaggle run ledger

Inventory snapshot: 2026-12-01. The current-kernel timestamps below are copied
from `python -m kaggle kernels list --mine --page-size 100`; Kaggle's displayed
timezone is left unconverted. Historical dates and outcomes come from the
results documents and commit messages in Git. `not recorded` means the
preserved source did not contain that value.

`kaggle kernels output` returned the latest session output for a kernel. In the
installed Kaggle CLI 2.2.4, adding `/1` to the kernel reference returned the
same output (SHA-256 identical), so older output versions could not be selected
through this CLI. The latest `ccml-layernorm`, `ccml-layernorm-ln`,
`ccml-sanitize-ln`, and `ccml-model` outputs were downloaded into the
commit-scoped archive paths below. The older layernorm and model run outputs
listed as overwritten were not available from the current output endpoint.

All current kernel statuses were `COMPLETE`. All four recovered build logs
reported Tesla T4, compute capability 7.5, and contained no `CCML_RUN_FAILED`
marker. The two layernorm benchmark logs had no test/pytest totals. The latest
model log recorded 86 passed and 12 skipped. The latest sanitize log recorded
CTest 10/10, pytest binding 68 passed, and pytest benchlib 14 passed. The
sanitize build log did not embed a commit hash; its run time matches the
`c3c6510` layernorm run, so that archive path is correlated by run time and
should not be read as an embedded-hash claim.

| Date / last run time | Job / Kaggle slug | Commit | GPU | Outcome | Results location | Superseded by |
|---|---|---|---|---|---|---|
| 2026-09-23 | Phase 1 infrastructure, `ccml-build` v5 | not recorded | Tesla T4, sm_75 | 35/35 tests passed; the result document records that the raw first-run log was not retrievable | `docs/results/phase-1-infrastructure.md` | `ccml-build` v7 |
| 2026-09-23 | Phase 2 layernorm, `ccml-build` v7 | not recorded | Tesla T4, sm_75 | 14/14 C++ tests passed; 4 PyTorch comparisons | `docs/results/phase-2-layernorm.md` | `ccml-build` v8 |
| 2026-09-24 | Phase 3 softmax, `ccml-build` v8 | not recorded | Tesla T4, sm_75 | 13/13 C++ tests passed; 5 PyTorch comparisons | `docs/results/phase-3-softmax.md` | `ccml-build` v13 |
| 2026-09-24 | Phase 4 failed compile attempt, `ccml-build` (version not recorded) | not recorded | Kaggle GPU; architecture not recorded | Build failed; Kaggle returned no output | Lost: output discarded; failure summary in `docs/results/phase-4-library-refactor.md` | Phase 4 successful v13 |
| 2026-09-24 | Phase 4 library refactor, `ccml-build` v13 | not recorded | Tesla T4, sm_75 | 64/64 tests passed; 11 PyTorch comparisons; 12 matmul skips | `docs/results/phase-4-library-refactor.md` | `ccml-build` v15 |
| 2026-09-24 | Phase 5 PyTorch interface, `ccml-build` v15 | not recorded | Tesla T4, sm_75 | 31 passed, 4 skipped; 0 failed | `docs/results/phase-5-pytorch-interface.md` | Phase 6 |
| 2026-09-24 | Phase 6 first case-study attempt, `ccml-build` (version not recorded) | not recorded | Tesla T4, sm_75 | Two matmul tests failed against the initial tolerance; diagnosis is in the result document | `docs/results/phase-6-case-study.md` (failure summary; raw run output not retained) | Phase 6 corrected run |
| 2026-09-24 | Phase 6 corrected case-study run, `ccml-build` (version not recorded) | not recorded | Tesla T4, sm_75 | All three operators correct; results document reports custom kernels slower on measured shapes | `results/sm_75/case_study_results.csv`, `results/sm_75/case_study_summary.md`, `docs/results/phase-6-case-study.md` | Phase 7 baseline |
| 2026-11-17 (run date not recorded) | Phase 7 first measurement run (`sanitize`, `matmul`, `layernorm`, `softmax`) | `d8c676b` | Tesla T4, sm_75 | Run exposed measurement defects; corrected afterward | `results/sm_75/superseded_run1/`, `docs/results/phase-7-measurement-infrastructure.md` | Phase 7 rerun at `835f070` |
| 2026-11-16 19:40:00.573 / 19:45:35.287 | `ccml-layernorm` / `ccml-softmax` latest listed runs; both `COMPLETE` | `835f0700f997` (CSV headers) | Tesla T4, sm_75 | Phase 7 benchmark rerun; baseline gates pass. Layernorm output includes PyTorch baseline CSV | `results/sm_75/layernorm.csv`, `results/sm_75/softmax.csv`; recovered bundle `results/sm_75/kaggle_archive/ccml-layernorm_835f0700f997/` | Later layernorm run at `c3c6510`; later softmax variants at `a56eb2b` |
| 2026-11-17 05:36:58.823 | `ccml-sanitize` latest listed run, `COMPLETE` | `24e7360` | Tesla T4, sm_75 | Phase 8: CTest 7/7, pytest 68/68, sanitizer 24/24 | `results/sm_75/dtypes/`, `docs/results/phase-8-multi-dtype.md` | Later sanitizer sessions |
| 2026-11-17 05:37:00.823 | `ccml-matmul` latest listed run, `COMPLETE` | `12cb762` | Tesla T4, sm_75 | Phase 9–10 matmul ladder measured | `results/sm_75/matmul_ladder/`, `docs/results/phase-9-10-matmul-ladder.md` | Tensor Core run at `5edb43d` |
| 2026-11-17 07:04:26.400 / 07:07:16.017 | `ccml-matmul-tc` / `ccml-sanitize-tc`, both `COMPLETE` | `5edb43d` | Tesla T4, sm_75 | Phase 11 matmul/epilogue and sanitizer sessions | `results/sm_75/tensor_cores/`, `docs/results/phase-11-tensor-cores.md` | Phase 13 and later kernel runs |
| 2026-11-17 (run time not recorded) | Phase 12 sanitizer session | `aab20ff` | Tesla T4, sm_75 | CTest 10/10; sanitizer clean | `results/sm_75/layernorm_variants/` and commit `6a4c7d6` | Later sanitizer run at `c3c6510` |
| 2026-11-17 (run time not recorded) | Layernorm / PyTorch benchmark | `e0c9d85` | Tesla T4, sm_75 | T4 compile-reference gate rejected 60 rows, as recorded in `ae0136c` | Lost: output overwritten by later `ccml-layernorm-ln` run | `29e38c6` |
| 2026-11-17 (run time not recorded) | Layernorm / PyTorch benchmark | `29e38c6` | Tesla T4, sm_75 | T4 compile-reference gate rejected 60 rows under the next reference contract, as recorded in `ae0136c` | Lost: output overwritten by later `ccml-layernorm-ln` run | `830443a` |
| 2026-11-18 (run time not recorded) | Layernorm benchmark and AUTO bucket selection | `830443a` | Tesla T4, sm_75 | AUTO thresholds were committed; no matching CSV is present in Git or recovered outputs | Lost: output overwritten by `c3c6510`; no `830443a` CSV recovered | `c3c6510` |
| 2026-11-17 (run time not recorded) | Phase 13 initial softmax/masked-softmax and sanitizer run | `01c3555` | Tesla T4, sm_75 | Earlier full run; summarized in historical `56f5f1c` | Git history: `56f5f1c` result document; latest kernel output now reflects the rerun | `a56eb2b` |
| 2026-11-17 18:35:06.947 / 2026-11-18 05:30:49.647 | `ccml-softmax-sm` / `ccml-sanitize-sm`, both `COMPLETE` | `a56eb2b` (Phase 13 result docs) | Tesla T4, sm_75 | Phase 13 rerun; final results document records clean tests and selected softmax results | `results/sm_75/softmax_variants/`, `docs/results/phase-13-softmax.md` | — |
| 2026-11-17 (run time not recorded) | GPT-2 model run #1 | `79c72be` (run code); summarized in `56f16ef` | Tesla T4 | Parity run; commit history reports +0.003% perplexity vs stock FP16 and a CUDA graph read from a freed input buffer | Lost: output overwritten by later `ccml-model` runs | Model run #2 at `56f16ef` |
| 2026-11-17 (run time not recorded) | GPT-2 model run #2 | `56f16ef` (run code); summarized in `884fe15` | Tesla T4 | Dynamo recompiled and the fused mask path did not run, per `884fe15` | Lost: output overwritten by later `ccml-model` runs | Model run #3 at `345984b` |
| 2026-11-18 (run time not recorded) | GPT-2 model run #3 | `345984b` | Tesla T4 | Every CCML variant was slower end to end, per `3ef5be9` | Lost: output overwritten by latest `ccml-model` run | Latest recovered run at `12a51fab` |
| 2026-11-18 06:03:35.613 | `ccml-layernorm-ln` latest listed run, `COMPLETE` | `c3c65100c479` (CSV headers) | Tesla T4, sm_75 | Layernorm and residual benchmarks plus PyTorch baselines; no test totals in this benchmark log | `results/sm_75/kaggle_archive/ccml-layernorm-ln_c3c65100c479/` | — |
| 2026-11-18 06:03:41.177 | `ccml-sanitize-ln` latest listed run, `COMPLETE` | `c3c6510` correlated by run time; not embedded in build log | Tesla T4, sm_75 | CTest 10/10; pytest binding 68 passed; pytest benchlib 14 passed; no `CCML_RUN_FAILED` marker | `results/sm_75/kaggle_archive/ccml-sanitize-ln_c3c65100c479/` | — |
| 2026-11-18 07:09:12.353 | `ccml-model` latest listed run, `COMPLETE` | `12a51fabffe8` (build log and CSVs) | Tesla T4, sm_75 | 86 passed, 12 skipped; recovered output includes eager-attention and per-op dispatch results added at `3ef5be9` | `results/sm_75/kaggle_archive/ccml-model_12a51fabffe8/` | — |
| 2026-12-01 | `isiddhesh3011/ccml-sanitize` | `d7ff0c592463` | Tesla T4, sm_75 | 11/11 CTest, 82 pytest passes, 40 successful sanitizer invocations | `results/sm_75/final_sanitize/` | — |
| 2026-12-01 | `isiddhesh3011/ccml-layernorm` | `d7ff0c592463` | Unassigned | Deleted while queued | No output | ccml-layernorm-retry-dec01 |
| 2026-12-01 | `isiddhesh3011/ccml-layernorm-retry-dec01` | `d7ff0c592463` | Tesla T4, sm_75 | Benchmark and baseline CSVs fetched | `results/sm_75/layernorm_variants/` | — |
| 2026-12-01 | `isiddhesh3011/ccml-model` | `d7ff0c592463` | Tesla T4, sm_75 | 48 latency gates passed, Nsight trace captured | `results/sm_75/pytorch_extension/` | — |

## AUTO threshold check

Not verifiable from recovered data. The recovered layernorm CSVs identify
commits `835f0700f997` and `c3c65100c479`; neither is `830443a`, and no
`830443a` layernorm CSV exists in the current tree or recovered outputs.
Therefore `scripts/rowwise_summary.py` was not used to claim agreement or
disagreement with the `WARP_PER_ROW <= 256`, `VECTORIZED <= 1024`, and
`WELFORD`-above thresholds.

## Runs with lost raw output

- Phase 4 failed compile attempt: Kaggle discarded the output; the failure is
  summarized in the Phase 4 result document.
- Phase 6 first attempt: the two failed matmul tests are described in the
  Phase 6 result document; that attempt's raw kernel output is not retained.
- Layernorm benchmark runs at `e0c9d85`, `29e38c6`, and `830443a`: current
  `ccml-layernorm-ln` output is `c3c6510`; the old run outputs are overwritten.
- GPT-2 model runs #1 (`79c72be`), #2 (`56f16ef`), and #3 (`345984b`): current
  `ccml-model` output is `12a51fab`; the earlier outputs are overwritten.
- Phase 13 run at `01c3555`: the summary remains in Git history at `56f5f1c`,
  but its old kernel output is no longer the output returned by the current
  Kaggle endpoint.
