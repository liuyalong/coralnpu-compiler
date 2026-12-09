#!/usr/bin/env bash
# One-click MobileNet end-to-end TrackB vs default comparison.
#
#   default       : pure default codegen          (stack 8,  the only stack
#                   that links for the all-default build)
#   tb_matmul_on  : TrackB, fp32 matmul also on   (stack 18)
#   tb_matmul_off : TrackB, fp32 matmul on default(stack 18)
#
# Prints kernel cycles, ratio vs default, and output maxdiff vs default.
set -euo pipefail

ROOT="${ROOT:-/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler}"
BUILD="${BUILD:-/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler-build}"
CC="$BUILD/third_party/iree/tools/iree-compile"
RUN="$BUILD/third_party/iree/tools/iree-run-module"
LIBDIR="$ROOT/sw/trackb_mock"
MODEL="$ROOT/examples/mobilenetv2-jax-aot/mobilenet_v2.mlir"
OUT="${OUT:-/tmp/trackb_end2end}"
TB_STACK="${TB_STACK:-18}"
DEF_STACK="${DEF_STACK:-8}"
mkdir -p "$OUT"

if [ ! -f "$OUT/input.npy" ]; then
  python3 - "$OUT/input.npy" <<'PY'
import numpy as np, sys
np.save(sys.argv[1], np.random.default_rng(1).uniform(-1,1,(1,224,224,3)).astype(np.float32))
PY
fi

compile() {
  local name="$1"; shift
  "$CC" --iree-hal-target-device=local \
    --iree-hal-local-target-device-backends=llvm-cpu \
    --iree-llvmcpu-target-cpu=host \
    --iree-hal-target-device=coralnpu \
    --iree-hal-executable-object-search-path="$LIBDIR" \
    "$@" "$MODEL" -o "$OUT/$name.vmfb" > "$OUT/$name.compile.log" 2>&1
}

run() {
  local name="$1"
  "$RUN" --device=local-sync --device=coralnpu \
    --coralnpu_stats_format=json --coralnpu_stats_file=- \
    --module="$OUT/$name.vmfb" --function=main \
    --input=@"$OUT/input.npy" --output=@"$OUT/$name.out.npy" \
    > "$OUT/$name.jsonl" 2>&1
}

compile default        --coralnpu-enable-trackb=false --coralnpu-stack-size-kb="$DEF_STACK"
compile tb_matmul_on   --coralnpu-stack-size-kb="$TB_STACK"
compile tb_matmul_off  --coralnpu-enable-trackb-matmul=false --coralnpu-stack-size-kb="$TB_STACK"

for n in default tb_matmul_on tb_matmul_off; do run "$n"; done

python3 - "$OUT" "$DEF_STACK" "$TB_STACK" <<'PY'
import json, sys, os
import numpy as np
out, def_stack, tb_stack = sys.argv[1], sys.argv[2], sys.argv[3]

def stats(p):
    s=0; n=0; bad=[]
    for line in open(p):
        line=line.strip()
        if not line.startswith('{'): continue
        try: o=json.loads(line)
        except Exception: continue
        c=o.get('cycles',{}).get('kernel')
        if c is not None: s+=c; n+=1
        code=o.get('status',{}).get('code')
        if code and code!='OK': bad.append(code)
    return s,n,bad

ref=stats(os.path.join(out,'default.jsonl'))[0]
ref_out=os.path.join(out,'default.out.npy')
rows=[]
for name,stack in [('default',def_stack),('tb_matmul_on',tb_stack),('tb_matmul_off',tb_stack)]:
    c,n,bad=stats(os.path.join(out,f'{name}.jsonl'))
    f=os.path.join(out,f'{name}.out.npy')
    if os.path.exists(f) and os.path.exists(ref_out):
        a=np.load(f).astype('f8'); b=np.load(ref_out).astype('f8')
        md=float(np.max(np.abs(a-b))) if a.shape==b.shape else float('inf')
    else:
        md=float('nan')
    ratio=(c/ref) if ref else 0.0
    rows.append((name,stack,c,n,ratio,md,bad))

w=max(len(r[0]) for r in rows)
print(f"{'variant':<{w}}  {'stack':>5}  {'cycles':>12}  {'ratio':>7}  {'maxdiff':>10}  status")
for name,stack,c,n,ra,md,bad in rows:
    st='OK' if not bad else ','.join(sorted(set(bad)))
    print(f"{name:<{w}}  {stack:>5}  {c:>12}  {ra:>6.2f}x  {md:>10.4g}  {st}")
PY
