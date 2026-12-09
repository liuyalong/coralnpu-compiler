# TrackB 性能与正确性 Benchmark

本目录用于对比 **CoralNPU TrackB 手写 kernel** 与 **default codegen** 的
性能和数值正确性，包含两类测试：

1. **单算子 benchmark**：每个 `.mlir` 只含一个算子，保证两种构建使用相同
   tiling/config，只切换 TrackB，从而得到干净的单 kernel 对比。
2. **端到端 benchmark**：在 MobileNet v2 上对比 default codegen 与 TrackB，
   包含数值一致性检查。

所有测试都在 MPACT 模拟器上运行，性能指标来自
`--coralnpu_stats_format=json` 的 `cycles.kernel`。

---

## 目录内容

| 文件 | 说明 |
|---|---|
| `matmul_f32.mlir` | `linalg.matmul`（stablehlo 输入） |
| `relu6.mlir` | 纯 `relu6`（1 输入） |
| `bias_add.mlir` | `x*scale + bias`（2 输入） |
| `add.mlir` | `x + scalar` |
| `avgpool_div.mlir` | `x / divisor` |
| `avgpool_sum.mlir` | `sum clamp(x*scale + bias, 0, 6)` |
| `residual_scale_bias.mlir` | `residual + x*scale + bias` |
| `relu6_scale_bias.mlir` | `clamp(x*scale + bias, 0, 6)` |
| `bench.sh` | 单算子 benchmark（8 个 op） |
| `end2end.sh` | MobileNet 端到端对比 |

---

## 前置条件

### 1. 编译编译器

```bash
cd /mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler-build
ninja iree-compile
```

### 2. 编译 TrackB kernel 库

`sw/trackb_mock/trackb_api.cc` 是真实实现（VME matmul + RVV elementwise）。
**不要**把 `trackb_mock.c` 编进这个 VME 版本——它是 no-VME 目标下的 mock，
会把 `AccumulateFp32RankOne` stub 掉，使 matmul 输出全 0。

```bash
cd /mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler/sw/trackb_mock
export PATH=/mnt/Disk_3/riscv_cpu_npu/rv32_toolchain/bin:$PATH

riscv32-unknown-elf-g++ -march=rv32imf_zve32f -mabi=ilp32 \
  -nostdlib -ffreestanding -O2 -ffunction-sections -fdata-sections \
  -c trackb_api.cc -o trackb_api.o

rm -f libtrackb_mock.a
riscv32-unknown-elf-ar rcs libtrackb_mock.a trackb_api.o
```

> `vme_kernel_common.h` / `vme_ops.h` 已在 `sw/trackb_mock` 下，无需额外 `-I`。

### 3. 路径

脚本默认使用：

```
ROOT=/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler
BUILD=/mnt/Disk_3/riscv_cpu_npu/coralnpu-compiler-build
LIBDIR=$ROOT/sw/trackb_mock
MODEL=$ROOT/examples/mobilenetv2-jax-aot/mobilenet_v2.mlir
```

可通过同名环境变量覆盖。

---

## 单算子 benchmark

```bash
cd examples/trackb_bench
./bench.sh
```

脚本对每个 op：

- 用同一份 `.mlir`、同一 stack（默认 `STACK=16`）编译两次：
  TrackB 与 `--coralnpu-enable-trackb=false`；
- 用**确定性非零输入**各跑一次，比较输出；
- 汇总 `cycles.kernel` 与 `maxdiff`。

### 实测结果（MPACT）

| op | TrackB cycles | default cycles | ratio | 正确性 | maxdiff |
|---|---:|---:|---:|---|---:|
| matmul_f32 | 15,097,906 | 202,103 | 74.70× | PASS | 0 |
| relu6 | 423,387 | 448,083 | 0.94× | PASS | 0 |
| bias_add | 594,299 | 349,691 | 1.70× | PASS | 4.996e-4 |
| add | 385,755 | 261,099 | 1.48× | PASS | 0 |
| avgpool_div | 429 | 534 | 0.80× | PASS | 0 |
| avgpool_sum | 18,477 | 26,275 | 0.70× | PASS | 0 |
| residual_scale_bias | 796,571 | 889,083 | 0.90× | PASS | 2.384e-7 |
| relu6_scale_bias | 724,443 | 577,051 | 1.26× | PASS | 1.192e-7 |

> ratio = TrackB / default，>1 表示 TrackB 更慢。

**结论**

- `matmul_f32` 正确但慢约 **75×**：fp32 VME 路径 `KMAX=1`，逐 k 做 rank-1
  更新并反复 staging，是慢路径。
- `relu6` 基本持平；`avgpool_div/sum` 更快；`bias_add/add` 更慢。
- `residual_scale_bias` 略快；`relu6_scale_bias` 略慢。
- `bias_add` kernel 是 `in + bias`（不含 scale），本次 PASS 是因为
  scale≈0.9995 在容差内；scale 偏离 1 时需要扩展 ABI 传 scale。

---

## 端到端 benchmark（MobileNet v2）

```bash
cd examples/trackb_bench
./end2end.sh
```

脚本编译并运行三版：

- `default`：`--coralnpu-enable-trackb=false`，stack **8**
- `tb_matmul_on`：TrackB，fp32 matmul 开，stack **18**
- `tb_matmul_off`：TrackB + `--coralnpu-enable-trackb-matmul=false`，stack **18**

### 实测结果

| variant | stack | kernel_cycles | ratio vs default | maxdiff | status |
|---|---:|---:|---:|---:|---|
| default | 8 | 17,053,440 | 1.00× | 0 | OK |
| tb_matmul_on | 18 | 90,958,358 | 5.33× | 0 | OK |
| tb_matmul_off | 18 | 39,145,616 | 2.30× | 0 | OK |

**结论**

- 两版 TrackB 的输出与 default **完全一致（maxdiff = 0）**。
- `tb_matmul_off` 为 **2.30×**；打开 fp32 matmul 后为 **5.33×**，
  增量约 51.8M cycles，来自 4 个使用 VME f32 matmul 的 dispatch。
- 当前环境里 **default 只有 stack 8 能链接**（12/16/18 会 ITCM 溢出），
  **TrackB 需要 stack 18**；因此该对比不是同 tiling，表中已标注 stack。

---

## 相关编译器开关

| 开关 | 作用 |
|---|---|
| `--coralnpu-enable-trackb`（默认 true） | 关闭则得到纯 default baseline |
| `--coralnpu-enable-trackb-matmul`（默认 true） | 控制 fp32 matmul 是否走 TrackB；运行时权威开关，无需改 map |
| `--coralnpu-stack-size-kb` | TrackB 需要 18；default 目前只在 8 能链接 |

---

## 注意事项

1. **ITCM 8 KB** 是硬约束。TrackB 需要更高的 stack（DTCM tile 预算变化），
   default 需要更低的 stack。
2. **matmul 连续性保护**：`coral_trackb_matmul_f32` 不带 strides，只假设
   tile 连续 `[M][K]/[K][N]/[M][N]`；compiler 会在 N/K 被切时跳过该 matmul
   （保留 default），避免错误结果。
3. **matmul 单算子** 使用 stablehlo 输入：linalg 形式的 `linalg.matmul`
   会触发 `workgroup_local reinterpret_cast` 的编译器限制。
4. **`avgpool_sum`** 的 ABI 已扩展为
   `(spatial, ch, in_stride, scale, clamp_min, clamp_max)`；`in_stride` 是
   输入完整行跨度，因为 channel 维会被 tiling 切开。
5. **`trackb_mock.c` 是 no-VME mock**，不要与 `trackb_api.cc` 一起编进
   这个 VME 版 `.a`。

---

## 附：f32 matmul 为什么慢（量化）

固定 `M=12544, N=32`，改变 `K`（同一 tiling/config，仅 TrackB on）：

| K | TrackB cycles | default cycles | ratio | 16×16 更新数 | TrackB cycles/更新 | TrackB MAC/cycle | default MAC/cycle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 15,097,906 | 202,103 | 74.70× | 25,088 | 601.8 | 0.425 | 31.78 |
| 32 | 25,735,022 | 264,431 | 97.32× | 50,176 | 512.9 | 0.499 | 48.58 |
| 64 | 47,009,842 | 393,399 | 119.50× | 100,352 | 468.4 | 0.546 | 65.30 |

把总时间按 **每个 16×16 tile-block** 归一化，三者几乎完美落在一条直线上：

```
cycles / tile-block = 2845 + 424 * K
```

- **每次 rank-1 更新约 424 cycles**（16×16 = 256 MAC → ~0.60 MAC/cycle）。
- **每个 16×16 tile-block 还有约 2845 cycles 的固定开销**（配置、清零、回读、
  staging 循环）。K=16 时固定开销占 ~30%，K=64 时仍占 ~10%。
- default codegen 用向量 FMA，达到 **32–65 MAC/cycle**，所以 f32 VME 慢
  75–120×。

一句话总结：**SEW32 下 VME 的 KMAX=1，每个 k 只能做一次 16×16 rank-1
更新，且每次都要重新 staging A/B；实测 ~424 cycles/更新 + ~2845
cycles/tile 固定开销，而 default 的向量 FMA 有 32–65 MAC/cycle。**

### 可量化的优化方向

1. **去掉标量 staging**：用 RVV strided load（A 列 stride=K，B 行连续）直接
   装入 `v8/v16`，省掉 32 次标量 load/store。若 staging 约占 424 cycles 的
   1/3，预计可省 10–25%。
2. **A 复用 + 多 tile 累加**：对固定的 `(m0, k)` 只 stage 一次 A，然后对多个
   `n0` tile 分别 stage B 并累加；A staging 次数从 `N/16` 降为 1。
3. **2×2 VME tile**：硬件支持把 4 个 16×16 tile 组成 2×2（32×32）。若一次
   配置/回读覆盖 4 个 tile，固定开销从 4×2845 降为 ~1×2850，理论上固定部分
   可省 ~75%，对 K=16 的整体收益约 20–25%。
4. **bf16 / int8**：bf16 `KMAX=2`、int8 `KMAX=4`，每个 k 的更新数减半/减 4，
   若精度允许，吞吐可提升 2–4×。
5. **只在大 K 用 VME**：固定开销随 K 摊薄，K 越大相对越好；K=16 时固定开销
   占 30%，K=64 时降到 10%。

按当前模型，若要追平 default（K=64 时 65 MAC/cycle），需要把每更新成本从
~424 cycles 降到个位数 cycles——这取决于 VME 指令本身的延迟。建议先做
“去标量 staging + A 复用”并用同一 K-sweep 复测，确认每更新成本能降到多少。

---

## 实现流程（代码原理）

### 简化流程（PPT 用）

```
┌────────────────┐
│   模型 .mlir    │
└───────┬────────┘
        ▼
┌──────────────────────────────┐
│ IREE 前端：linalg → dispatch  │
└───────┬──────────────────────┘
        ▼
┌──────────────────────────────────────────────┐
│ CoralNPU Codegen                              │
│  ① cache tiling                               │
│  ② TrackB Pass：选中 op → ukernel 调用         │
│       不满足条件 → 保持 default codegen         │
└───────┬──────────────────────────────────────┘
        ▼
┌──────────────────────────────────────────────┐
│ bufferize → LLVM → 链接 libtrackb_mock.a      │
└───────┬──────────────────────────────────────┘
        ▼
┌──────────────────────────────────────────────┐
│ MPACT 运行 → cycles / 数值对比                 │
└──────────────────────────────────────────────┘
```

选中条件（一句话）：

```
linalg op → classify → beatsDefault(map + 开关) → ABI/连续性检查
             ├─ 不通过 ──► default codegen
             └─ 通过   ──► ukernel.generic → func.call @coral_trackb_*
```

### 端到端流程

```
模型 (.mlir: StableHLO / Torch)
        │  stablehlo → linalg on tensors
        ▼
[Flow / HAL] 切 dispatch region → hal.executable.variant(target=coralnpu)
        │
        ▼
┌───────────────── 每个 executable（translation pipeline） ─────────────────┐
│ 1) TileAndDistributeToWorkgroups        （workgroup 分发）                 │
│ 2) cache tiling（DTCM 层）                                               │
│ 3) afterCacheTilingHook                                                  │
│      · CoralNPUPromoteOperands（按需把 tile 拷到 DTCM）                   │
│      · ★ CoralNPULowerTrackB                                            │
│          遍历函数内每个 op：                                             │
│            classify(op) ───kNone────────────────► 保持 default           │
│            beatsDefault(op) ──false──────────────► 保持 default           │
│            ABI/operand-count 不匹配 ─────────────► 整函数回退 default     │
│            matmul 不连续 ────────────────────────► 只跳过该 matmul        │
│            其余：linalg op → iree_codegen.ukernel.generic                │
│              · 每个 operand: (base_ptr, element_offset)                  │
│              · 标量: M,N,K / rows,cols / scale,clamp,in_stride ...       │
│              · fn_def_attrs {hal.import.static}                          │
│ 4) 剩余 vector tiling（ukernel 无 lowering_config → 不再 tile 它）        │
│ 5) bufferization（UKernelBufferizationInterface 计算 offset）            │
│ 6) LowerUKernelOpsToCalls → func.call @coral_trackb_*（bareptr）        │
│ 7) LLVM lowering → .o                                                    │
│      hal.import.static ⇒ ConvertToLLVM 不包成 import，保留直接 call      │
└──────────────────────────────────────────────────────────────────────────┘
        │
        ▼
[serializeExecutable]
   attachTrackBObjectIfNeeded：发现 coral_trackb_* call → 挂 libtrackb_mock.a
   link(.o + libtrackb_mock.a + CRT) → embedded ELF
        │
        ▼
MPACT：加载 firmware → 调 coral_trackb_* → coralnpu.stats JSON
```

### 决策分支（`beatsDefault` / 保护）

```
op
 │ classify
 ▼
kNone ─────────────────────────────► default codegen
 │ family
 ▼
beatsDefault?
 = map[family,dtype,work].useTrackB
   && --coralnpu-enable-trackb
   && (matmul ? --coralnpu-enable-trackb-matmul : true)
   && size <= cap
 │
 ├─ false ────────────────────────► default codegen
 └─ true
      │ ABI: shaped operand 数匹配?
      ├─ 否 ───────────────────────► 整个函数 default（避免错误调用/ITCM）
      │ 是
      ▼
   matmul? ──是──► tile 连续([M][K]/[K][N]/[M][N])?
      │                ├─ 否 ──► 只跳过该 matmul，其余 op 仍替换
      │                └─ 是
      ▼
   iree_codegen.ukernel.generic → func.call @coral_trackb_*
```

### Kernel 库与 ABI

```
libtrackb_mock.a  (sw/trackb_mock/trackb_api.cc)
  void coral_trackb_matmul_f32(base,off, base,off, out,off, M,N,K)
        → MatmulTiles：VME 16×16，每个 k 一次 rank-1 更新
  void coral_trackb_relu6 / bias_add / add / avgpool_div(...)
        → RVV 向量实现
  void coral_trackb_avgpool_sum(..., spatial,ch,in_stride,scale,min,max)
        → RVV 融合 reduction
  void coral_trackb_residual_scale_bias / relu6_scale_bias(...)
        → RVV 融合 elementwise

ABI：void f(base_ptr, int32 element_offset, ...), 之后是标量；
     offset 单位是元素，kernel 里 ptr + off (float*) 自动 ×4。
```

### 关键文件

| 文件 | 作用 |
|---|---|
| `compiler/Transforms/CoralNPULowerTrackB.cpp` | 主 pass：决策、ABI/连续性保护、生成 ukernel |
| `compiler/Transforms/CoralNPUTrackBCommon.h` | family 分类、callee 名、签名表 |
| `compiler/Transforms/CoralNPUTrackBMap.h` | benefit map（可换成实测数据） |
| `compiler/Target/CoralNPUTargetBackend.{h,cpp}` | hook 位置、挂 `.a`、A/B 开关 |
| `sw/trackb_mock/trackb_api.cc/.h` | TrackB kernel 实现与 void 原型 |
| `examples/trackb_bench/` | 单算子 + 端到端 benchmark |
