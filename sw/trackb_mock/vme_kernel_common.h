// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Shared VME (Zvt) matrix-engine primitives for the VME kernels.
//
// The tile state is 16 x 16 int32 (TE=16 at VLEN=128). One matrix instruction
// performs
//
//   T[m][n] += sum_k A[k][m] * B[k][n]        (k = 0..tk-1, tk <= 4 for SEW8)
//
// i.e. A is consumed transposed, B row-major. A/B are staged into vector
// registers by ordinary RVV loads; the tile itself is only ever touched
// register-to-register (vtmv.t.v / vtmv.v.t), which is what the hardware
// supports today (there is no vtle/vtse tile load/store).
//
// The toolchain's assembler does not know the Zvt encodings, so every
// instruction is emitted as a literal word / `.insn r`, following
// tests/cocotb/vme_test/vme_test_utils.h.

#ifndef TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_KERNEL_COMMON_H_
#define TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_KERNEL_COMMON_H_

#include <cstdint>

namespace vme {

// ---------------------------------------------------------------------------
// Where kTile and kMaxK come from
//
// kTile is the hardware tile edge TE, and TE is fixed by VLEN:
//
//   hdl/verilog/rvv/inc/rvv_backend_define.svh:208
//     `define TE  (`VLEN/8)
//
// Every CoralNPU RTL/sim build compiles with -DVLEN_128
// (tests/cocotb/build_defs.bzl:38), so VLEN=128 and TE = 128/8 = 16. The
// frontend independently clamps tm to the same value via
// TILE_EDGE_DIM = 16 (hdl/verilog/rvv/design/RvvFrontEnd.sv:156), so the tile
// register file and the configuration logic agree on 16.
//
// kMaxK is KMAX, and KMAX is selected by SEW through mtwiden:
//
//   hdl/verilog/rvv/design/RvvFrontEnd.sv:359-384
//     SEW8  -> LMUL1, tk = min(tk, 4)
//     SEW16 -> LMUL2, tk = min(tk, 2)
//     SEW32 -> LMUL4, tk = min(tk, 1)
//
// The int8 path uses SEW8, hence KMAX = 4; the fp32 path uses SEW32, hence
// KMAX = 1 (see kFp32MaxK). Both follow from the rule the spec states as
// LMUL = min(8/KMAX, 8/TWIDEN, ceil(ETE/EVE)): one matrix instruction consumes
// at most one vector register group per operand, so a wider element leaves room
// for fewer K rows.
//
// The two constants are related but independent:
//   - kTile (TE) depends only on VLEN.
//   - kMaxK depends on SEW (i.e. on mtwiden), not on kTile.
// Changing VLEN moves kTile; changing the operand element type moves kMaxK. The
// static_asserts below make a stale assumption fail at compile time rather than
// silently compute wrong results.
// ---------------------------------------------------------------------------

// Tile edge (TE). VLEN=128 -> TE=16.
constexpr int kTile = 16;

// KMAX for SEW8 / mtwiden=3 (the int8 path).
constexpr int kMaxK = 4;

// KMAX for SEW32 / mtwiden=1 (the fp32 attention path).
constexpr int kFp32MaxK = 1;

// The encodings below hard-code SEW8/LMUL1 and SEW32/LMUL4 lane counts, and the
// staging loops hard-code kTile. Pin the arithmetic that ties them together.
static_assert(kTile == 128 / 8, "kTile must equal TE = VLEN/8 for VLEN=128");
static_assert(kMaxK == 4, "SEW8 must allow KMAX=4 (RvvFrontEnd.sv SEW8 case)");
static_assert(kFp32MaxK == 1, "SEW32 must allow KMAX=1 (RvvFrontEnd.sv SEW32 case)");
static_assert(kMaxK * kTile == 64, "int8 staging buffer is KMAX rows of TE bytes");

// vtype values: vma[7] | vta[6] | vsew[5:3] | vlmul[2:0].
constexpr uint32_t kVtypeSew8Lmul1  = 0xC0;  // ta/ma, SEW8,  LMUL1 -> 16 lanes
constexpr uint32_t kVtypeSew32Lmul4 = 0xD2;  // ta/ma, SEW32, LMUL4 -> 16 lanes

// opcode fields.
constexpr uint32_t kOpcodeOpV  = 0x57u;  // OP-V  : config, tile moves, vtzero
constexpr uint32_t kOpcodeOpVe = 0x77u;  // OP-VE : matrix arithmetic

// mtype = tm[23:10] | tk[7:5] | mtwiden[1:0].
constexpr uint32_t MtypeValue(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return ((tm & 0x3FFFu) << 10) | ((tk & 0x7u) << 5) | (mtwiden & 0x3u);
}

// TSS (tile subset specifier): tile[30:27] | pattern[26:24] | index[23:0].
constexpr uint32_t Tss(uint32_t tile, uint32_t row) { return (tile << 27) | row; }

// Generic 32-bit vector instruction word:
// [31:26 funct6][25 vm=1][24:20 vs2][19:15 vs1/rs1][14:12 funct3][11:7 rd][6:0 opcode].
constexpr uint32_t ZvtWord(uint32_t funct6, uint32_t vs2, uint32_t rs1, uint32_t funct3,
                           uint32_t rd, uint32_t opcode) {
  return (funct6 << 26) | (1u << 25) | (vs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) |
         (opcode & 0x7Fu);
}

// vtmmu (unsigned A) / vtmms (signed A) on int8 operands, accumulate into tile.
// vs2 = v8 (A), vs1 = v16 (B); rd = (tile << 1) | signed_a.
constexpr uint32_t MatmulInt8Word(uint32_t tile, bool signed_a) {
  return ZvtWord(0x3C, 8, 16, /*funct3=*/0, (tile << 1) | (signed_a ? 1u : 0u), kOpcodeOpVe);
}

// vtfmm (fp32) accumulate into fp32 tile. funct3=1 (OPFVV), rd = (tile << 1).
constexpr uint32_t MatmulFp32Word(uint32_t tile) {
  return ZvtWord(0x3C, 8, 16, /*funct3=*/1, tile << 1, kOpcodeOpVe);
}

// vtzero: zero the whole accumulator tile.
constexpr uint32_t VtzeroWord(uint32_t tile) {
  return ZvtWord(0x10, 30, 0, /*funct3=*/6, tile << 1, kOpcodeOpV);
}

// vtmv.t.v : copy v4..v7 into tile row tss.   vtmv.v.t : copy tile row tss into v4..v7.
constexpr uint32_t kVtmvTvWord = ZvtWord(0x17, 4, 10, /*funct3=*/6, 0, kOpcodeOpV);
constexpr uint32_t kVtmvVtWord = ZvtWord(0x10, 31, 10, /*funct3=*/6, 4, kOpcodeOpV);

// ---------------------------------------------------------------------------
// Configuration helpers
// ---------------------------------------------------------------------------

// msetmtype rs1, rs2 : mtype <- rs1, vtype <- rs2 (vsetvl semantics), vl <- 0.
inline __attribute__((always_inline)) void Msetmtype(uint32_t mtype, uint32_t vtype) {
  register uint32_t a0_arg asm("a0") = mtype;
  register uint32_t a1_arg asm("a1") = vtype;
  asm volatile(".insn r 0b1010111, 0b111, 0b1000010, x0, a0, a1"
               :
               : "r"(a0_arg), "r"(a1_arg)
               : "memory");
}

// msettn rd, rs1 : vl <- min(rs1, LMUL*EVE, ETE).
inline __attribute__((always_inline)) uint32_t Msettn(uint32_t avl) {
  register uint32_t a0_arg asm("a0") = avl;
  register uint32_t t0_out asm("t0");
  asm volatile(".insn r 0b1010111, 0b111, 0b1000100, t0, a0, x0"
               : "=r"(t0_out)
               : "r"(a0_arg)
               : "memory");
  return t0_out;
}

// msettm rd, rs1 : mtype.tm <- min(rs1, LMUL*EVE, ETE).
inline __attribute__((always_inline)) uint32_t Msettm(uint32_t tm) {
  register uint32_t a0_arg asm("a0") = tm;
  register uint32_t t0_out asm("t0");
  asm volatile(".insn r 0b1010111, 0b111, 0b1000100, t0, a0, x1"
               : "=r"(t0_out)
               : "r"(a0_arg)
               : "memory");
  return t0_out;
}

// Configure the tile-move shape (SEW32/LMUL4, full tile) needed by vtmv/vtzero.
inline __attribute__((always_inline)) void ConfigureTileMoves() {
  Msetmtype(MtypeValue(kTile, 1, /*mtwiden=*/1), kVtypeSew32Lmul4);
  (void)Msettn(kTile);
}

inline __attribute__((always_inline)) void Vtzero(uint32_t tile) {
  asm volatile(".word %0" : : "i"(VtzeroWord(tile)) : "memory");
}

inline __attribute__((always_inline)) void VtmvTv(uint32_t tss) {
  register uint32_t a0_arg asm("a0") = tss;
  asm volatile(".word %0" : : "i"(kVtmvTvWord), "r"(a0_arg) : "v4", "v5", "v6", "v7", "memory");
}

inline __attribute__((always_inline)) void VtmvVt(uint32_t tss) {
  register uint32_t a0_arg asm("a0") = tss;
  asm volatile(".word %0" : : "i"(kVtmvVtWord), "r"(a0_arg) : "v4", "v5", "v6", "v7", "memory");
}

// ---------------------------------------------------------------------------
// Tile <-> memory
// ---------------------------------------------------------------------------

// Copy a 16 x 16 int32 row-major block from memory into accumulator `tile`.
inline void PreloadTile(uint32_t tile, const int32_t *src) {
  ConfigureTileMoves();
  for (uint32_t i = 0; i < (uint32_t)kTile; ++i) {
    const int32_t *row = src + i * kTile;
    asm volatile("vle32.v v4, (%0)" : : "r"(row) : "v4", "v5", "v6", "v7", "memory");
    VtmvTv(Tss(tile, i));
  }
}

// Copy accumulator `tile` back out to a 16 x 16 int32 row-major block.
inline void ReadbackTile(uint32_t tile, int32_t *dst) {
  ConfigureTileMoves();
  for (uint32_t i = 0; i < (uint32_t)kTile; ++i) {
    int32_t *row = dst + i * kTile;
    VtmvVt(Tss(tile, i));
    asm volatile("vse32.v v4, (%0)" : : "r"(row) : "memory");
  }
}

// Same, for an fp32 tile (bit-compatible: the tile holds raw 32-bit words).
inline void ReadbackTile(uint32_t tile, float *dst) {
  ReadbackTile(tile, reinterpret_cast<int32_t *>(dst));
}

}  // namespace vme

#endif  // TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_KERNEL_COMMON_H_
