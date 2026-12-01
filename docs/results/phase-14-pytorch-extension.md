# Phase 14 — GPT-2 extension and model results

The Tesla T4 (sm_75) ran payload `d7ff0c592463` on December 1 in `isiddhesh3011/ccml-model`. The [session directory](../../results/sm_75/pytorch_extension/) contains the environment, extension test output, model parity, dispatch timings, per-shape latency, build log and Nsight Systems trace.

The extension suite reported 86 passed and 12 skipped. The skipped tests require BF16 Tensor Cores on sm_80 or newer. All 48 measured latency rows passed the logits gate. The stock FP16 perplexity was 37.75889 and patched FP16 perplexity was 37.75262, a relative change of −0.01662% on the recorded evaluation input.

Eager CCML took 1.14–1.43× the stock eager forward latency across the tested batch and sequence lengths. Reproduce those matched-shape ratios with `python scripts/plots.py` and inspect [the latency plot](../../results/sm_75/plots/model_eager.png).

The [Nsight Systems files](../../results/sm_75/pytorch_extension/nsys/) cover stock eager and eager+CCML at batch 1, sequence length 128. The kernel summary aggregates both ranges. The timeline preserves the NVTX labels for separate inspection.
