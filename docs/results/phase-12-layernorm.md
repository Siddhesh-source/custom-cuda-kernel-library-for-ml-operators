# Phase 12 — final layernorm results

The Tesla T4 (sm_75) ran payload `d7ff0c592463` on December 1 in `isiddhesh3011/ccml-layernorm-retry-dec01`. The four [benchmark CSVs and environment](../../results/sm_75/layernorm_variants/) cover plain and residual layernorm with warm and cold cache. The older sanitizer files in that directory belong to the earlier run. The [final regression logs](../../results/sm_75/final_sanitize/) correspond to this payload.

Plain CCML layernorm recorded 620 PASS and 172 NOT_RUN rows. Residual CCML layernorm recorded 677 PASS and 83 NOT_RUN rows. All 594 plain and 380 residual framework baseline rows passed. Skipped configurations contribute no timing.

On matched passing warm-cache shapes and dtypes, the median separate/fused latency ratio was 1.16× for vectorized layernorm and 1.21× for Welford. Reproduce the comparison with `python scripts/plots.py`. The [experiment report](phase-15-experiments.md) links the plots.

The final regression run recorded 11/11 CTest targets passing and 82 pytest passes. All 40 sanitizer invocations exited successfully, including the expected deliberate OOM memcheck diagnostic.
