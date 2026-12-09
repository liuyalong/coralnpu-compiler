#ifndef CORAL_TRACKB_API_H
#define CORAL_TRACKB_API_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef uint16_t bf16_t;

// NOTE: these prototypes must match exactly what the compiler emits.
// `iree_codegen.ukernel.generic` lowers to a `void` function whose arguments
// are, for each shaped operand, `(base_pointer, int32_t element_offset)`,
// followed by the scalar operands. The kernels must read/write
// `base_pointer + element_offset` (element units, not bytes).

// Qwen Matrix（MNK）
void coral_trackb_matmul_bf16(const bf16_t *lhs, int32_t off_lhs, const bf16_t *rhs,
                              int32_t off_rhs, bf16_t *out, int32_t off_out, int32_t M, int32_t N,
                              int32_t K);
void coral_trackb_attention_matmul(const bf16_t *a, int32_t off_a, const bf16_t *b, int32_t off_b,
                                   bf16_t *out, int32_t off_out, int32_t M, int32_t N, int32_t K);
// Qwen RVV
void coral_trackb_softmax(const float *in, int32_t off_in, float *out, int32_t off_out,
                          int32_t rows, int32_t cols);
void coral_trackb_softmax_bf16(const bf16_t *in, int32_t off_in, bf16_t *out, int32_t off_out,
                               int32_t rows, int32_t cols);
void coral_trackb_rmsnorm_bf16(const bf16_t *in, int32_t off_in, const bf16_t *w, int32_t off_w,
                               bf16_t *out, int32_t off_out, int32_t rows, int32_t cols, float eps);
void coral_trackb_swiglu_bf16(const bf16_t *g, int32_t off_g, const bf16_t *u, int32_t off_u,
                              bf16_t *out, int32_t off_out, int32_t n);
void coral_trackb_rope(const bf16_t *in, int32_t off_in, const bf16_t *cos, int32_t off_cos,
                       const bf16_t *sin, int32_t off_sin, bf16_t *out, int32_t off_out,
                       int32_t seq, int32_t dim);
// MobileNet Matrix（MNK）
void coral_trackb_matmul_f32(const float *lhs, int32_t off_lhs, const float *rhs, int32_t off_rhs,
                             float *out, int32_t off_out, int32_t M, int32_t N, int32_t K);
void coral_trackb_conv(const float *in, int32_t off_in, const float *w, int32_t off_w, float *out,
                       int32_t off_out, int32_t M, int32_t N, int32_t K);
void coral_trackb_dwconv(const float *in, int32_t off_in, const float *w, int32_t off_w, float *out,
                         int32_t off_out, int32_t M, int32_t N, int32_t K);
// MobileNet RVV
void coral_trackb_relu6(const float *in, int32_t off_in, float *out, int32_t off_out, int32_t n);
void coral_trackb_bias_add(const float *in, int32_t off_in, const float *bias, int32_t off_bias,
                           float *out, int32_t off_out, int32_t rows, int32_t cols);
// out[j] = sum_i clamp(in[i][j]*scale + sb[j], clamp_min, clamp_max)
void coral_trackb_avgpool_sum(const float *in, int32_t off_in, const float *sb, int32_t off_sb,
                              float *out, int32_t off_out, int32_t spatial, int32_t ch,
                              int32_t in_stride, float scale, float clamp_min, float clamp_max);
void coral_trackb_avgpool_div(const float *in, int32_t off_in, float *out, int32_t off_out,
                              int32_t n, float divisor);
void coral_trackb_add(const float *in, int32_t off_in, float *out, int32_t off_out, int32_t n,
                      float bias);

// Fused residual + scaled input + per-channel bias, row-major [rows][cols]:
//
//   out[i][j] = res[i][j] + x[i][j] * scale + bias[j]
//
// One pass over the plane, so it replaces three separate elementwise kernels in a
// residual block. `scale` folds the batch-norm gamma/sigma into the same step.
void coral_trackb_residual_scale_bias(const float *res, int32_t off_res, const float *x,
                                      int32_t off_x, const float *bias, int32_t off_bias,
                                      float *out, int32_t off_out, int32_t rows, int32_t cols,
                                      float scale);

// Fused scaled input + per-channel bias + ReLU6, row-major [rows][cols]:
//
//   out[i][j] = clamp(x[i][j] * scale + bias[j], 0, 6)
//
// The tail of a fused MobileNet convolution: requantize/scale, add the bias, clip.
void coral_trackb_relu6_scale_bias(const float *x, int32_t off_x, const float *bias,
                                   int32_t off_bias, float *out, int32_t off_out, int32_t rows,
                                   int32_t cols, float scale);
#ifdef __cplusplus
}
#endif
#endif