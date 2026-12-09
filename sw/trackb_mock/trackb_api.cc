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
// Track B C API: the MobileNet op set.
//
// Layout of this file follows the hardware split used throughout the package:
//
//   * dense matrix work (matmul, conv after the caller's im2col) runs on the VME
//     tile engine, because it is a sum of rank-1 outer products;
//   * depthwise convolution, elementwise work and reductions run on the RVV unit.
//
// `coral_trackb_dwconv` is a depthwise convolution, which is a per-channel dot
// product rather than a matrix product: out[m][n] = sum_k in[m][n*K+k] * w[n][k].
// That is not expressible as T[i][j] += A[i]*B[j], the only accumulation the tile
// engine performs, so it lives on the RVV unit. See DepthwiseConvF32.

#include "trackb_api.h"

#include <riscv_vector.h>

#include <cstddef>
#include <cstdint>

#include "vme_kernel_common.h"
#include "vme_ops.h"

namespace {

using vme::kTile;

// ---------------------------------------------------------------------------
// Element offsets
//
// The Track B ABI passes an element offset, not a byte offset: the kernel reads
// from `base + offset` in element units. Doing the arithmetic on the typed pointer
// also keeps the shifted address as aligned as the base, so no alignment caveat
// is needed here.
// ---------------------------------------------------------------------------

inline const float *ShiftIn(const float *base, int32_t off) { return base + off; }
inline float *ShiftOut(float *base, int32_t off) { return base + off; }

// ---------------------------------------------------------------------------
// Dense matrix multiply on the VME tile engine
//
// out[M][N] = lhs[M][K] * rhs[K][N], row-major throughout. SEW32 caps KMAX at 1,
// so each depth index is one rank-1 update rather than the 4-row block the int8
// path gets; that is why fp32 is the slow path here.
// ---------------------------------------------------------------------------
void MatmulTiles(int32_t m, int32_t n, int32_t k, const float *lhs, const float *rhs, float *out) {
  alignas(16) float tile_out[kTile * kTile];
  alignas(16) float a_col[kTile];
  alignas(16) float b_row[kTile];

  const size_t rows  = static_cast<size_t>(m);
  const size_t cols  = static_cast<size_t>(n);
  const size_t depth = static_cast<size_t>(k);

  for (size_t m0 = 0; m0 < rows; m0 += kTile) {
    for (size_t n0 = 0; n0 < cols; n0 += kTile) {
      vme::ConfigureTileMoves();
      vme::Vtzero(vme_kernels::detail::kTileReg);

      for (size_t d = 0; d < depth; ++d) {
        for (size_t i = 0; i < (size_t)kTile; ++i) {
          a_col[i] = (m0 + i < rows) ? lhs[(m0 + i) * depth + d] : 0.0f;
        }
        for (size_t j = 0; j < (size_t)kTile; ++j) {
          b_row[j] = (n0 + j < cols) ? rhs[d * cols + (n0 + j)] : 0.0f;
        }
        vme_kernels::detail::AccumulateFp32RankOne(a_col, b_row);
      }

      vme::ReadbackTile(vme_kernels::detail::kTileReg, tile_out);

      for (size_t i = 0; i < (size_t)kTile && m0 + i < rows; ++i) {
        for (size_t j = 0; j < (size_t)kTile && n0 + j < cols; ++j) {
          out[(m0 + i) * cols + (n0 + j)] = tile_out[i * kTile + j];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Depthwise convolution on the RVV unit
//
//   out[m][n] = sum_{k < K} in[m][n*K + k] * w[n][k]
//
// in is row-major [M][N*K]: for each of the N output channels, its own K-tap
// window sits contiguously, so the natural reference loop is "for each channel,
// dot its K inputs with its K weights".
//
// The tile engine cannot express that. Its single primitive accumulates
// T[i][j] += A[i] * B[j], which requires the left factor to be independent of the
// output-channel index; here every channel reads different inputs. Running one
// channel per rank-1 update would use 1 of 16 tile columns and force a readback
// per channel, which is slower than the vector form and no more accurate.
//
// So the channel axis is vectorised instead. For a fixed row and tap t, the values
// in[m][n*K + t] over n are a stride-K access, and so are the weights w[n][t]; one
// strided load of each plus a fused multiply-add per tap produces a whole vector of
// channels. Accumulation runs t ascending, so the result depends only on (M, N, K).
// ---------------------------------------------------------------------------
void DepthwiseConvF32(int32_t m, int32_t n, int32_t k, const float *in, const float *w,
                      float *out) {
  const size_t rows  = static_cast<size_t>(m);
  const size_t chans = static_cast<size_t>(n);
  const size_t taps  = static_cast<size_t>(k);
  // Stride between consecutive output channels within one tap: K floats.
  const ptrdiff_t stride = static_cast<ptrdiff_t>(taps) * static_cast<ptrdiff_t>(sizeof(float));

  for (size_t r = 0; r < rows; ++r) {
    const float *row = in + r * chans * taps;
    float *dst       = out + r * chans;

    for (size_t c = 0; c < chans;) {
      const size_t vl = __riscv_vsetvl_e32m8(chans - c);

      // First tap seeds the accumulator. Both operands are strided by K, never
      // contiguous: with K > 1 consecutive channels are K floats apart.
      vfloat32m8_t acc      = __riscv_vlse32_v_f32m8(row + c * taps, stride, vl);
      const vfloat32m8_t w0 = __riscv_vlse32_v_f32m8(w + c * taps, stride, vl);
      acc                   = __riscv_vfmul_vv_f32m8(acc, w0, vl);

      for (size_t t = 1; t < taps; ++t) {
        const vfloat32m8_t iv = __riscv_vlse32_v_f32m8(row + c * taps + t, stride, vl);
        const vfloat32m8_t wv = __riscv_vlse32_v_f32m8(w + c * taps + t, stride, vl);
        acc                   = __riscv_vfmacc_vv_f32m8(acc, iv, wv, vl);
      }

      __riscv_vse32_v_f32m8(dst + c, acc, vl);
      c += vl;
    }
  }
}

// ---------------------------------------------------------------------------
// Elementwise and reduction kernels
//
// One register grouping (m8, 32 lanes at VLEN=128) is fixed for all of these:
// the C entry points carry no LMUL argument, and pinning the grouping also pins
// the summation order of the average pool, which is what keeps its result
// reproducible. Every loop takes its tail length from vsetvl, so any extent is
// legal, and each kernel reads a chunk before writing it, so in-place calls are
// safe.
// ---------------------------------------------------------------------------

// out[i] = min(max(in[i], 0), 6).
void Relu6F32(const float *in, float *out, size_t n) {
  const float *pi = in;
  float *po       = out;
  for (size_t k = n; k > 0;) {
    const size_t vl = __riscv_vsetvl_e32m8(k);
    vfloat32m8_t v  = __riscv_vle32_v_f32m8(pi, vl);
    v               = __riscv_vfmax_vf_f32m8(v, 0.0f, vl);
    v               = __riscv_vfmin_vf_f32m8(v, 6.0f, vl);
    __riscv_vse32_v_f32m8(po, v, vl);
    pi += vl;
    po += vl;
    k -= vl;
  }
}

// out[r][c] = in[r][c] + bias[c], row-major [rows][cols].
void BiasAddF32(const float *in, const float *bias, float *out, size_t rows, size_t cols) {
  for (size_t r = 0; r < rows; ++r) {
    const float *pi = in + r * cols;
    float *po       = out + r * cols;
    const float *pb = bias;
    for (size_t k = cols; k > 0;) {
      const size_t vl      = __riscv_vsetvl_e32m8(k);
      const vfloat32m8_t v = __riscv_vle32_v_f32m8(pi, vl);
      const vfloat32m8_t b = __riscv_vle32_v_f32m8(pb, vl);
      __riscv_vse32_v_f32m8(po, __riscv_vfadd_vv_f32m8(v, b, vl), vl);
      pi += vl;
      po += vl;
      pb += vl;
      k -= vl;
    }
  }
}

// out[c] = sb[c] + sum_{s < spatial} in[s * ch + c].
void AvgPoolSumF32(const float *in, const float *sb, float *out, size_t spatial,
                   size_t ch, size_t in_stride, float scale, float clamp_min,
                   float clamp_max) {
  for (size_t c = 0; c < ch;) {
    const size_t vl     = __riscv_vsetvl_e32m8(ch - c);
    vfloat32m8_t acc    = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    const vfloat32m8_t vb = __riscv_vle32_v_f32m8(sb + c, vl);
    const float *p      = in + c;
    for (size_t s = 0; s < spatial; ++s) {
      const vfloat32m8_t vx = __riscv_vle32_v_f32m8(p, vl);
      vfloat32m8_t v = __riscv_vfmacc_vf_f32m8(vb, scale, vx, vl);
      v = __riscv_vfmax_vf_f32m8(v, clamp_min, vl);
      v = __riscv_vfmin_vf_f32m8(v, clamp_max, vl);
      acc = __riscv_vfadd_vv_f32m8(acc, v, vl);
      p += in_stride;
    }
    __riscv_vse32_v_f32m8(out + c, acc, vl);
    c += vl;
  }
}

// out[i] = in[i] / divisor. True division, so it matches a scalar `x / divisor`
// bit for bit; a multiply by the reciprocal would not.
void AvgPoolDivF32(const float *in, float *out, size_t n, float divisor) {
  const float *pi = in;
  float *po       = out;
  for (size_t k = n; k > 0;) {
    const size_t vl      = __riscv_vsetvl_e32m8(k);
    const vfloat32m8_t v = __riscv_vle32_v_f32m8(pi, vl);
    __riscv_vse32_v_f32m8(po, __riscv_vfdiv_vf_f32m8(v, divisor, vl), vl);
    pi += vl;
    po += vl;
    k -= vl;
  }
}

// out[i] = in[i] + bias, scalar broadcast.
void AddScalarF32(const float *in, float *out, size_t n, float bias) {
  const float *pi = in;
  float *po       = out;
  for (size_t k = n; k > 0;) {
    const size_t vl      = __riscv_vsetvl_e32m8(k);
    const vfloat32m8_t v = __riscv_vle32_v_f32m8(pi, vl);
    __riscv_vse32_v_f32m8(po, __riscv_vfadd_vf_f32m8(v, bias, vl), vl);
    pi += vl;
    po += vl;
    k -= vl;
  }
}

// out[i][j] = res[i][j] + x[i][j] * scale + bias[j], row-major [rows][cols].
//
// One pass: load res, load x, scale x, add res, add the bias vector. Written as
// separate vector ops rather than a single fused expression so the rounding order
// matches the scalar reference exactly: (x * scale) + res + bias, evaluated left
// to right.
void ResidualScaleBiasF32(const float *res, const float *x, const float *bias, float *out,
                          size_t rows, size_t cols, float scale) {
  for (size_t r = 0; r < rows; ++r) {
    const float *pr = res + r * cols;
    const float *px = x + r * cols;
    float *po       = out + r * cols;
    const float *pb = bias;
    for (size_t k = cols; k > 0;) {
      const size_t vl       = __riscv_vsetvl_e32m8(k);
      const vfloat32m8_t vr = __riscv_vle32_v_f32m8(pr, vl);
      const vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
      const vfloat32m8_t vb = __riscv_vle32_v_f32m8(pb, vl);
      const vfloat32m8_t t  = __riscv_vfadd_vv_f32m8(__riscv_vfmul_vf_f32m8(vx, scale, vl), vr, vl);
      __riscv_vse32_v_f32m8(po, __riscv_vfadd_vv_f32m8(t, vb, vl), vl);
      pr += vl;
      px += vl;
      po += vl;
      pb += vl;
      k -= vl;
    }
  }
}

// out[i][j] = clamp(x[i][j] * scale + bias[j], 0, 6), row-major [rows][cols].
//
// vfmax/vfmin are IEEE maximumNumber/minimumNumber, so a NaN lane yields the
// non-NaN operand (0 after the low clamp). Activations never carry NaN; this is
// only to keep the behaviour defined.
void Relu6ScaleBiasF32(const float *x, const float *bias, float *out, size_t rows, size_t cols,
                       float scale) {
  for (size_t r = 0; r < rows; ++r) {
    const float *px = x + r * cols;
    float *po       = out + r * cols;
    const float *pb = bias;
    for (size_t k = cols; k > 0;) {
      const size_t vl       = __riscv_vsetvl_e32m8(k);
      const vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
      const vfloat32m8_t vb = __riscv_vle32_v_f32m8(pb, vl);
      vfloat32m8_t v        = __riscv_vfadd_vv_f32m8(__riscv_vfmul_vf_f32m8(vx, scale, vl), vb, vl);
      v                     = __riscv_vfmax_vf_f32m8(v, 0.0f, vl);
      v                     = __riscv_vfmin_vf_f32m8(v, 6.0f, vl);
      __riscv_vse32_v_f32m8(po, v, vl);
      px += vl;
      po += vl;
      pb += vl;
      k -= vl;
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Track B C entry points (MobileNet). All return void: there is no failure mode a
// caller could act on, so an invalid argument is a no-op rather than an error.
// ---------------------------------------------------------------------------

extern "C" void coral_trackb_matmul_f32(const float *lhs, int32_t off_lhs, const float *rhs,
                                        int32_t off_rhs, float *out, int32_t off_out, int32_t M,
                                        int32_t N, int32_t K) {
  if (lhs == nullptr || rhs == nullptr || out == nullptr)
    return;
  if (M <= 0 || N <= 0 || K <= 0)
    return;
  MatmulTiles(M, N, K, ShiftIn(lhs, off_lhs), ShiftIn(rhs, off_rhs), ShiftOut(out, off_out));
}

// Convolution, already lowered to a matrix product by the caller's im2col:
//
//   out[M][N] = in[M][K] * w[K][N]
//
// `in` is the im2col panel (one output row per receptive field, K taps each) and
// `w` is the flattened kernel (row per tap, column per output channel). That is
// exactly the dense matmul, so this forwards rather than duplicating the staging.
extern "C" void coral_trackb_conv(const float *in, int32_t off_in, const float *w, int32_t off_w,
                                  float *out, int32_t off_out, int32_t M, int32_t N, int32_t K) {
  coral_trackb_matmul_f32(in, off_in, w, off_w, out, off_out, M, N, K);
}

// Depthwise convolution: out[m][n] = sum_k in[m][n*K+k] * w[n][k]. Per-channel, so
// it runs on the RVV unit; DepthwiseConvF32 explains why the tile engine does not
// fit.
extern "C" void coral_trackb_dwconv(const float *in, int32_t off_in, const float *w, int32_t off_w,
                                    float *out, int32_t off_out, int32_t M, int32_t N, int32_t K) {
  if (in == nullptr || w == nullptr || out == nullptr)
    return;
  if (M <= 0 || N <= 0 || K <= 0)
    return;
  DepthwiseConvF32(M, N, K, ShiftIn(in, off_in), ShiftIn(w, off_w), ShiftOut(out, off_out));
}

extern "C" void coral_trackb_relu6(const float *in, int32_t off_in, float *out, int32_t off_out,
                                   int32_t n) {
  if (in == nullptr || out == nullptr || n <= 0)
    return;
  Relu6F32(ShiftIn(in, off_in), ShiftOut(out, off_out), static_cast<size_t>(n));
}

extern "C" void coral_trackb_bias_add(const float *in, int32_t off_in, const float *bias,
                                      int32_t off_bias, float *out, int32_t off_out, int32_t rows,
                                      int32_t cols) {
  if (in == nullptr || bias == nullptr || out == nullptr)
    return;
  if (rows <= 0 || cols <= 0)
    return;
  BiasAddF32(ShiftIn(in, off_in), ShiftIn(bias, off_bias), ShiftOut(out, off_out),
             static_cast<size_t>(rows), static_cast<size_t>(cols));
}

extern "C" void coral_trackb_avgpool_sum(const float *in, int32_t off_in, const float *sb,
                                         int32_t off_sb, float *out, int32_t off_out,
                                         int32_t spatial, int32_t ch, int32_t in_stride,
                                         float scale, float clamp_min, float clamp_max) {
  // `in` is only read when spatial > 0, so it may be null for the identity case
  // (what a tiled sweep hits when its last tile is empty).
  if (sb == nullptr || out == nullptr)
    return;
  if (spatial < 0 || ch <= 0 || in_stride <= 0)
    return;
  if (spatial == 0) {
    AvgPoolSumF32(ShiftIn(sb, off_sb), ShiftIn(sb, off_sb), ShiftOut(out, off_out), 0,
                  static_cast<size_t>(ch), static_cast<size_t>(in_stride), scale, clamp_min,
                  clamp_max);
    return;
  }
  if (in == nullptr)
    return;
  AvgPoolSumF32(ShiftIn(in, off_in), ShiftIn(sb, off_sb), ShiftOut(out, off_out),
                static_cast<size_t>(spatial), static_cast<size_t>(ch),
                static_cast<size_t>(in_stride), scale, clamp_min, clamp_max);
}

extern "C" void coral_trackb_avgpool_div(const float *in, int32_t off_in, float *out,
                                         int32_t off_out, int32_t n, float divisor) {
  if (in == nullptr || out == nullptr || n <= 0)
    return;
  // A zero divisor would write inf/NaN; this entry point cannot report an error,
  // so it is a no-op instead.
  if (divisor == 0.0f)
    return;
  AvgPoolDivF32(ShiftIn(in, off_in), ShiftOut(out, off_out), static_cast<size_t>(n), divisor);
}

extern "C" void coral_trackb_add(const float *in, int32_t off_in, float *out, int32_t off_out,
                                 int32_t n, float bias) {
  if (in == nullptr || out == nullptr || n <= 0)
    return;
  AddScalarF32(ShiftIn(in, off_in), ShiftOut(out, off_out), static_cast<size_t>(n), bias);
}

extern "C" void coral_trackb_residual_scale_bias(const float *res, int32_t off_res, const float *x,
                                                 int32_t off_x, const float *bias, int32_t off_bias,
                                                 float *out, int32_t off_out, int32_t rows,
                                                 int32_t cols, float scale) {
  if (res == nullptr || x == nullptr || bias == nullptr || out == nullptr)
    return;
  if (rows <= 0 || cols <= 0)
    return;
  ResidualScaleBiasF32(ShiftIn(res, off_res), ShiftIn(x, off_x), ShiftIn(bias, off_bias),
                       ShiftOut(out, off_out), static_cast<size_t>(rows), static_cast<size_t>(cols),
                       scale);
}

extern "C" void coral_trackb_relu6_scale_bias(const float *x, int32_t off_x, const float *bias,
                                              int32_t off_bias, float *out, int32_t off_out,
                                              int32_t rows, int32_t cols, float scale) {
  if (x == nullptr || bias == nullptr || out == nullptr)
    return;
  if (rows <= 0 || cols <= 0)
    return;
  // A NaN scale would poison every output; treat it as an invalid argument.
  if (scale != scale)
    return;
  Relu6ScaleBiasF32(ShiftIn(x, off_x), ShiftIn(bias, off_bias), ShiftOut(out, off_out),
                    static_cast<size_t>(rows), static_cast<size_t>(cols), scale);
}
