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
// VME tile-op helpers used by the per-op kernels (fp32 path).
//
// `vme_kernel_common.h` exposes the raw primitives (msetmtype, vle32 staging,
// MatmulFp32Word, ...). This header wires them into the rank-one fp32
// accumulate used by vme_matmul_f32.cc. It reproduces the sequence the
// prebuilt libcoral_trackb_matmul.a uses:
//
//   stage A/B into 16-element aligned buffers
//   msetmtype(tm=16, tk=1, mtwiden=1; vtype=SEW32/LMUL4)
//   msettm(16); msettn(16)
//   vle32.v v8 <- A, vle32.v v16 <- B
//   msettn(16)
//   vtfmm into tile 0

#ifndef TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_OPS_H_
#define TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_OPS_H_

#include <cstddef>
#include <cstdint>

#include "vme_kernel_common.h"

namespace vme_kernels {
namespace detail {

using vme::kFp32MaxK;
using vme::kTile;
using vme::kVtypeSew32Lmul4;
using vme::MatmulFp32Word;
using vme::Msetmtype;
using vme::Msettm;
using vme::Msettn;
using vme::MtypeValue;

// Accumulator tile register used by the fp32 kernels.
constexpr uint32_t kTileReg = 0;

// 16-element aligned staging buffers (one A column / one B row).
alignas(16) static float g_a_stage_f32[kTile];
alignas(16) static float g_b_stage_f32[kTile];

// T[m][n] += a[m] * b[n] for the 16x16 fp32 tile held in kTileReg.
inline __attribute__((always_inline)) void AccumulateFp32RankOne(
    const float *a_col, const float *b_row) {
  for (int i = 0; i < kTile; ++i) {
    g_a_stage_f32[i] = a_col[i];
    g_b_stage_f32[i] = b_row[i];
  }
  Msetmtype(MtypeValue(kTile, /*tk=*/kFp32MaxK, /*mtwiden=*/1),
            kVtypeSew32Lmul4);
  (void)Msettm(kTile);
  (void)Msettn(kTile);
  asm volatile("vle32.v v8, (%0)"
               :
               : "r"(g_a_stage_f32)
               : "v8", "v9", "v10", "v11", "memory");
  asm volatile("vle32.v v16, (%0)"
               :
               : "r"(g_b_stage_f32)
               : "v16", "v17", "v18", "v19", "memory");
  (void)Msettn(kTile);
  asm volatile(".word %0" : : "i"(MatmulFp32Word(kTileReg)) : "memory");
}

}  // namespace detail
}  // namespace vme_kernels

#endif  // TESTS_COCOTB_RVV_ML_OPS_VME_KERNELS_VME_OPS_H_
