#!/usr/bin/env bash
# Per-op TrackB benchmark + correctness check.
#
# Each model contains exactly one op, so tiling/config is identical between
# the TrackB and default builds; only the TrackB pass differs. Both runs use
# the same deterministic nonzero inputs, capture outputs, and compare:
#   - cycles.kernel (MPACT stats JSON)
#   - output maxdiff / allclose (TrackB vs default)
set -euo pipefail

ROOT="${ROOT:-/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler}"
BUILD="${BUILD:-/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler-build}"
CC="$BUILD/third_party/iree/tools/iree-compile"
RUN="$BUILD/third_party/iree/tools/iree-run-module"
LIBDIR="$ROOT/sw/trackb_mock"
BENCHDIR="$ROOT/examples/trackb_bench"
OUT="${OUT:-/tmp/trackb_bench}"
STACK="${STACK:-16}"
mkdir -p "$OUT/in"

models=(matmul_f32 relu6 bias_add add avgpool_div avgpool_sum residual_scale_bias relu6_scale_bias)

input_type_for() {
  case "$1" in
    matmul_f32) echo "stablehlo" ;;   # linalg matmul hits the workgroup_local bug
    *)          echo "none" ;;
  esac
}

inputs_for() {
  local m="$1"
  case "$m" in
    matmul_f32)  echo "--input=@$OUT/in/matmul_f32_0.npy --input=@$OUT/in/matmul_f32_1.npy" ;;
    relu6)       echo "--input=@$OUT/in/relu6_0.npy" ;;
    bias_add)    echo "--input=@$OUT/in/bias_add_0.npy --input=@$OUT/in/bias_add_1.npy" ;;
    add)         echo "--input=@$OUT/in/add_0.npy" ;;
    avgpool_div) echo "--input=@$OUT/in/avgpool_div_0.npy" ;;
    avgpool_sum) echo "--input=@$OUT/in/avgpool_sum_0.npy --input=@$OUT/in/avgpool_sum_1.npy" ;;
    residual_scale_bias) echo "--input=@$OUT/in/residual_scale_bias_0.npy --input=@$OUT/in/residual_scale_bias_1.npy --input=@$OUT/in/residual_scale_bias_2.npy" ;;
    relu6_scale_bias) echo "--input=@$OUT/in/relu6_scale_bias_0.npy --input=@$OUT/in/relu6_scale_bias_1.npy" ;;
  esac
}

python3 - "$OUT" <<'PY'
import numpy as np, os, sys
out = sys.argv[1]
shapes = {
    'matmul_f32': [(12544, 16), (16, 32)],
    'relu6': [(12544, 96)],
    'bias_add': [(12544, 96), (96,)],
    'add': [(12544, 96)],
    'avgpool_div': [(1280,)],
    'avgpool_sum': [(49, 1280), (1280,)],
    'residual_scale_bias': [(12544, 96), (12544, 96), (96,)],
    'relu6_scale_bias': [(12544, 96), (96,)],
}
rng = np.random.default_rng(0)
for m, ss in shapes.items():
    for i, s in enumerate(ss):
        a = rng.uniform(-1.0, 1.0, size=s).astype(np.float32)
        np.save(os.path.join(out, 'in', f'{m}_{i}.npy'), a)
PY

: > "$OUT/kernels.txt"
for m in "${models[@]}"; do
  for mode in tb def; do
    extra=(); dump=()
    [ "$mode" = def ] && extra+=(--coralnpu-enable-trackb=false)
    [ "$mode" = tb ] && dump+=(--iree-hal-dump-executable-intermediates-to="$OUT/$m.$mode.ir")
    "$CC" --iree-input-type="$(input_type_for "$m")" \
      --iree-hal-target-device=local \
      --iree-hal-local-target-device-backends=llvm-cpu \
      --iree-llvmcpu-target-cpu=host \
      --iree-hal-target-device=coralnpu \
      --coralnpu-stack-size-kb="$STACK" \
      --iree-hal-executable-object-search-path="$LIBDIR" \
      "${dump[@]}" "${extra[@]}" \
      "$BENCHDIR/$m.mlir" -o "$OUT/$m.$mode.vmfb" \
      > "$OUT/$m.$mode.compile.log" 2>&1
  done

  k=$(grep -rho 'coral_trackb_[a-z0-9_]*' "$OUT/$m.tb.ir"/*.codegen.ll 2>/dev/null \
      | sort -u | tr '\n' ',' | sed 's/,$//')
  [ -z "$k" ] && k="(none)"
  printf '%s\t%s\n' "$m" "$k" >> "$OUT/kernels.txt"

  for mode in tb def; do
    rm -f "$OUT/$m.$mode.out.npy"
    "$RUN" --device=local-sync --device=coralnpu \
      --coralnpu_stats_format=json --coralnpu_stats_file=- \
      --module="$OUT/$m.$mode.vmfb" --function=main \
      $(inputs_for "$m") --output=@"$OUT/$m.$mode.out.npy" \
      > "$OUT/$m.$mode.jsonl" 2>&1
  done
done

python3 - "$OUT" <<'PY'
import json, sys, os
import numpy as np
out = sys.argv[1]

def total(p):
    s = 0
    for line in open(p):
        line = line.strip()
        if not line.startswith('{'):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        c = o.get('cycles', {}).get('kernel')
        if c is not None:
            s += c
    return s

rows = []
for line in open(os.path.join(out, 'kernels.txt')):
    m, k = line.rstrip('\n').split('\t')
    tb = total(os.path.join(out, f'{m}.tb.jsonl'))
    df = total(os.path.join(out, f'{m}.def.jsonl'))
    ratio = (tb / df) if df else 0.0
    tb_out = os.path.join(out, f'{m}.tb.out.npy')
    df_out = os.path.join(out, f'{m}.def.out.npy')
    if os.path.exists(tb_out) and os.path.exists(df_out):
        a = np.load(tb_out).astype(np.float64)
        b = np.load(df_out).astype(np.float64)
        maxdiff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float('inf')
        ok = a.shape == b.shape and np.allclose(a, b, rtol=1e-3, atol=1e-3)
    else:
        maxdiff = float('nan')
        ok = False
    rows.append((m, k, tb, df, ratio, ok, maxdiff))

w = max(len(r[0]) for r in rows)
kw = max(len(r[1]) for r in rows)
print(f"{'op':<{w}}  {'kernel':<{kw}}  {'TrackB':>11}  {'default':>11}  {'ratio':>7}  {'ok':>4}  {'maxdiff':>10}")
for m, k, tb, df, ra, ok, md in rows:
    print(f"{m:<{w}}  {k:<{kw}}  {tb:>11}  {df:>11}  {ra:>6.2f}x  {'PASS' if ok else 'FAIL':>4}  {md:>10.4g}")
PY
