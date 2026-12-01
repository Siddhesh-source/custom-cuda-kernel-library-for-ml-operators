#!/usr/bin/env bash
# The work one Kaggle GPU session performs, after cloud/kaggle/kernel_template.py
# has unpacked and built the repository.
#
#   bash scripts/kaggle_job.sh SOURCE_DIR BUILD_DIR OUT_DIR JOB [IMPLS]
#
# JOB is one of:
#   sanitize                    ctest, Python helper tests, compute-sanitizer
#   matmul | layernorm | softmax  every implementation of ONE operator, C++ and
#                               Python, in this one session
#   model                       PyTorch extension (build, pytest) and GPT-2
#                               parity + latency (internet)
#   demo                        executes notebooks/demo.ipynb (internet)
#   all                         everything, sequentially (one session)
#
# Splitting by operator, never by implementation, keeps every comparison in a
# results table on one physical GPU in one session (reference.md §11: "always
# compare on the same GPU, same dtype and same clocks"). Sessions run in
# parallel; each records its own measured peaks.
#
# IMPLS limits what is re-measured in later phases (default: all), e.g.
# "ccml" re-times only our kernels against the committed baselines.
#
# Everything under OUT_DIR/results/<arch>/ is copied back into the repository by
# `python cloud/kaggle/kaggle_run.py --fetch`.
set -u
SRC="${1:?source dir}"
BUILD="${2:?build dir}"
OUT="${3:?output dir}"
JOB="${4:-all}"
IMPLS="${5:-all}"
BIN="$BUILD/bin"
export PATH="/usr/local/cuda/bin:$PATH"

cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
ARCH="sm_${cc:-unknown}"
RES="$OUT/results/$ARCH"
mkdir -p "$RES" "$OUT/logs"
step() { printf '\n######## [%s] %s  (%s)\n' "$JOB" "$1" "$(date -u +%H:%M:%S)"; }
has_impl() { [ "$IMPLS" = "all" ] || [[ ",$IMPLS," == *",$1,"* ]]; }

step "environment"
VENV=/tmp/ccml-venv   # outside /kaggle/working: a venv is not a result
bash "$SRC/scripts/setup_env.sh" "$VENV" > "$RES/env_$JOB.txt" 2>&1
echo "setup_env exit $?"; cat "$RES/env_$JOB.txt"
# Use the venv only if torch imports from it; otherwise the image interpreter.
PY="$VENV/bin/python"
"$PY" -c "import torch" 2>/dev/null || PY="${CCML_PYTHON:-python3}"
echo "python for this job: $PY"
echo "payload commit: ${CCML_COMMIT:-unknown}"

run_sanitize() {
  step "correctness tests (ctest)"
  ctest --test-dir "$BUILD" --output-on-failure 2>&1 | tee "$RES/ctest.txt"
  step "python measurement-helper tests"
  "$PY" -m pytest "$SRC/scripts/tests" -q 2>&1 | tail -3 | tee "$RES/pytest_benchlib.txt"
  step "ctypes binding tests (interim binding, until the cpp_extension replaces it)"
  CCML_LIBRARY_PATH="$BUILD/lib/libccml.so" "$PY" -m pytest "$SRC/python/tests" -q 2>&1 \
    | tail -3 | tee "$RES/pytest_binding.txt"
  step "compute-sanitizer"
  bash "$SRC/scripts/sanitize.sh" "$BIN" "$RES/sanitizer"
  echo "sanitize exit $?"
}

run_op() {
  local op="$1" peaks="$RES/peaks_$1.json"
  step "device peaks (this session's GPU)"
  "$BIN/ccml_bench_peaks" --out "$peaks"

  if has_impl ccml || has_impl ccml_tiles || has_impl cublas || has_impl cublaslt || has_impl cudnn; then
    step "C++ bench: $op"
    local extra=()
    # The naive matmul is ~20x slower than cuBLAS; above 5 GFLOP per call it
    # adds tens of minutes and no information (rows say NOT_RUN).
    # Matmul also times every tile configuration of the tiled family
    # (reference.md section 5: tile and block size sweep) and every storage
    # type (section 5: dtype comparison); CCML_MATMUL_DTYPES narrows the list.
    # The CUDA-core sweep was measured in Phases 9-10; CCML_MATMUL_SWEEP=both
    # repeats it.
    [ "$op" = "matmul" ] && extra=(--naive-max-gflop 5 --tile-sweep
                                   --sweep "${CCML_MATMUL_SWEEP:-tc}"
                                   --dtype "${CCML_MATMUL_DTYPES:-f32,f16,bf16}")
    [ "$op" = "layernorm" ] && extra=(--dtype "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}")
    [ "$op" = "softmax" ] && extra=(--dtype "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}")
    [ "$IMPLS" != "all" ] && extra+=(--impls "$IMPLS")
    "$BIN/ccml_bench_$op" --peaks "$peaks" --out "$RES/$op.csv" "${extra[@]}" \
      2> "$OUT/logs/bench_$op.log"
    echo "exit $?"; tail -3 "$OUT/logs/bench_$op.log"
    if [ "$op" = "softmax" ] && [ -x "$BIN/ccml_bench_softmax_masked" ]; then
      step "C++ bench: fused scale + mask softmax (F3 / F4)"
      local mimpls=()
      [ "$IMPLS" != "all" ] && mimpls=(--impls "$IMPLS")
      "$BIN/ccml_bench_softmax_masked" --peaks "$peaks" --out "$RES/softmax_masked.csv" \
        --dtype "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}" "${mimpls[@]}" \
        2> "$OUT/logs/bench_softmax_masked.log"
      echo "exit $?"; tail -3 "$OUT/logs/bench_softmax_masked.log"
    fi
    if [ "$op" = "layernorm" ] && [ -x "$BIN/ccml_bench_layernorm_residual" ]; then
      step "C++ bench: fused residual + layer norm (F2 / F4)"
      local rimpls=()
      [ "$IMPLS" != "all" ] && rimpls=(--impls "$IMPLS")
      "$BIN/ccml_bench_layernorm_residual" --peaks "$peaks" --out "$RES/layernorm_residual.csv" \
        --dtype "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}" "${rimpls[@]}" \
        2> "$OUT/logs/bench_layernorm_residual.log"
      echo "exit $?"; tail -3 "$OUT/logs/bench_layernorm_residual.log"
    fi
    if [ "$op" = "matmul" ] && [ -x "$BIN/ccml_bench_matmul_epilogue" ]; then
      step "C++ bench: fused matmul epilogue (F1 / B2)"
      local eimpls=()
      [ "$IMPLS" != "all" ] && eimpls=(--impls "$IMPLS")
      "$BIN/ccml_bench_matmul_epilogue" --peaks "$peaks" --out "$RES/matmul_epilogue.csv"         --dtype f16 "${eimpls[@]}" 2> "$OUT/logs/bench_matmul_epilogue.log"
      echo "exit $?"; tail -3 "$OUT/logs/bench_matmul_epilogue.log"
    fi
  fi

  local py_impls=()
  has_impl eager && py_impls+=(eager)
  has_impl compile && py_impls+=(compile)
  has_impl triton && py_impls+=(triton)
  if [ ${#py_impls[@]} -gt 0 ]; then
    # Matmul under max-autotune spends ~1 min per shape autotuning Triton
    # templates; Inductor's default mode lowers mm to cuBLAS. Row-wise ops keep
    # max-autotune, where generated kernels are the point of the baseline.
    local mode=max-autotune
    [ "$op" = "matmul" ] && mode=default
    step "Python baselines: $op (${py_impls[*]}, compile mode $mode)"
    local ops="$op"
    [ "$op" = "layernorm" ] && ops="layernorm,layernorm_residual"
    [ "$op" = "softmax" ] && ops="softmax,softmax_masked"
    "$PY" "$SRC/scripts/bench_torch.py" --out-dir "$RES" --peaks "$peaks" --ops "$ops" \
      --impls "$(IFS=,; echo "${py_impls[*]}")" --compile-mode "$mode" \
      --matmul-dtypes "${CCML_MATMUL_DTYPES:-f32,f16,bf16}" \
      --layernorm-dtypes "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}" \
      --softmax-dtypes "${CCML_ROWWISE_DTYPES:-f32,f16,bf16}" \
      2> "$OUT/logs/bench_torch_$op.log"
    echo "exit $?"; tail -5 "$OUT/logs/bench_torch_$op.log"
  fi
}

profile_model() (
  local profile_dir="$RES/nsys" scratch report
  scratch=$(mktemp -d) || return 1
  trap 'rm -f -- "$scratch"/gpt2_b1_s128.*; rmdir -- "$scratch"' EXIT
  report="$scratch/gpt2_b1_s128.nsys-rep"
  CCML_BUILD_DIR="$BUILD" nsys profile -t cuda,nvtx --sample=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$scratch/gpt2_b1_s128" "$PY" "$SRC/scripts/model_bench.py" \
    --profile-eager --batches 1 --seqs 128 || return 1
  mkdir -p "$profile_dir" || return 1
  if [[ $(wc -c < "$report") -lt 5000000 ]]; then
    cp "$report" "$profile_dir/" || return 1
  else
    echo "nsys report excluded: exceeds the 5 MB limit"
  fi
  nsys stats --report cuda_gpu_kern_sum --format csv --output - "$report" \
    > "$scratch/gpt2_b1_s128.csv" || return 1
  cp "$scratch/gpt2_b1_s128.csv" "$profile_dir/gpt2_b1_s128_cuda_gpu_kern_sum.csv"
)

run_model() {
  step "PyTorch extension: build (torch.utils.cpp_extension, CUDAExtension)"
  CCML_BUILD_DIR="$BUILD" "$PY" -m pip install --no-build-isolation --no-deps \
    "$SRC/python/ccml_ext" > "$OUT/logs/ext_build.log" 2>&1
  echo "pip install exit $?"; tail -5 "$OUT/logs/ext_build.log"
  step "PyTorch extension: pytest"
  CCML_BUILD_DIR="$BUILD" "$PY" -m pytest "$SRC/python/ccml_ext/tests" -q -rs 2>&1 \
    | tee "$RES/pytest_ext.txt" | tail -25
  step "model dependencies"
  "$PY" -c "import transformers, datasets" 2>/dev/null \
    || "$PY" -m pip install -q transformers datasets > "$OUT/logs/model_deps.log" 2>&1
  "$PY" -c "import transformers, datasets; print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
  step "GPT-2 small: parity and end-to-end latency"
  CCML_BUILD_DIR="$BUILD" "$PY" "$SRC/scripts/model_bench.py" --out-dir "$RES" \
    2> "$OUT/logs/model_bench.log"
  echo "exit $?"; tail -40 "$OUT/logs/model_bench.log"
  step "GPT-2 small: optional Nsight Systems profile"
  profile_model > "$OUT/logs/model_nsys.log" 2>&1 || echo "nsys failed"
}

run_demo() {
  step "PyTorch extension: build"
  CCML_BUILD_DIR="$BUILD" "$PY" -m pip install --no-build-isolation --no-deps \
    "$SRC/python/ccml_ext" > "$OUT/logs/ext_build.log" 2>&1
  echo "pip install exit $?"; tail -3 "$OUT/logs/ext_build.log"
  "$PY" -c "import transformers" 2>/dev/null \
    || "$PY" -m pip install -q transformers > "$OUT/logs/demo_deps.log" 2>&1
  step "execute notebooks/demo.ipynb"
  mkdir -p "$RES/demo"
  CCML_BUILD_DIR="$BUILD" "$PY" -m jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=1800 --allow-errors \
    --output-dir "$RES/demo" --output demo.ipynb "$SRC/notebooks/demo.ipynb" 2>&1 | tail -5
  echo "nbconvert exit ${PIPESTATUS[0]}"
  "$PY" - "$RES/demo/demo.ipynb" <<'PYEOF'
import json, sys
nb = json.load(open(sys.argv[1]))
errs = [o for c in nb["cells"] for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("notebook cells with errors:", len(errs))
for o in errs: print("  ", o.get("ename"), o.get("evalue", "")[:200])
PYEOF
}

case "$JOB" in
  sanitize) run_sanitize ;;
  matmul|layernorm|softmax) run_op "$JOB" ;;
  model) run_model ;;
  demo) run_demo ;;
  all) run_sanitize; for op in matmul layernorm softmax; do run_op "$op"; done ;;
  *) echo "unknown job: $JOB"; exit 2 ;;
esac

step "done"
ls -la "$RES"
