#ifndef CORALNPU_TRANSFORMS_TRACKB_MAP_H
#define CORALNPU_TRANSFORMS_TRACKB_MAP_H
#include "compiler/Transforms/CoralNPUTrackBCommon.h"
#include <cstdint>

namespace mlir::coralnpu_compiler {

// ============================================================================
// TrackB benefit map: (kernel family, element width, work range) -> decision.
//
// This replaces the old static roofline estimate. Rows below are PLACEHOLDERS
// ("preset") until real measurements on the MPACT simulator / silicon exist.
// To retune, only edit/replace `kRows` in lookupTrackBDecision(); the lowering
// pass has no other knowledge of the policy.
//
// Row fields:
//   family    : kernel family produced by classify().
//   elemBits  : element width the row applies to (8/16/32); 0 = any width.
//   minWork   : inclusive lower bound on work; 0 = no lower bound.
//   maxWork   : inclusive upper bound on work; 0 = unbounded.
//   useTrackB : true if the TrackB kernel is expected to beat default codegen.
//   note      : rationale / data source. Use "measured:<date>/<backend>" once
//               real numbers are available, e.g. "measured:2026-02/mpact".
//
// "work" is MACs (M*N*K) for matmul-like families and result element count for
// the others. Lookup scans rows in order and returns the first match, so put
// more specific rows (exact width, narrow work range) before fallbacks.
// ============================================================================
struct TrackBDecisionRow {
  TrackBFamily family;
  unsigned elemBits;  // 0 = any
  int64_t minWork;    // 0 = none
  int64_t maxWork;    // 0 = unbounded
  bool useTrackB;
  const char *note;
};

inline const TrackBDecisionRow *lookupTrackBDecision(TrackBFamily family,
                                                     unsigned elemBits,
                                                     int64_t work) {
  static const TrackBDecisionRow kRows[] = {
      // fp32 matmul uses the real RVV kernel. The MobileNet elementwise/pool
      // families also stay on TrackB: with them on default codegen the
      // dispatches overflow the 8 KB ITCM. Other families stay on default
      // codegen for now.
      // Real VME f32 matmul now lives in trackb_mock.c (ported from
      // vme_matmul_f32.cc). The isolated contiguous test is correct but ~75x
      // slower than default, so keep f32 matmul on default for now. Set true
      // to exercise the VME kernel.
      {TrackBFamily::kMatmulF32, 0, 0, 0, false, "preset: default (VME f32 slow)"},
      {TrackBFamily::kReLU6, 0, 0, 0, true, "preset: keep ITCM under 8K"},
      {TrackBFamily::kBiasAdd, 0, 0, 0, true, "preset: keep ITCM under 8K"},
      {TrackBFamily::kAvgPoolSum, 0, 0, 0, true, "preset: keep ITCM under 8K"},
      {TrackBFamily::kAvgPoolDiv, 0, 0, 0, true, "preset: keep ITCM under 8K"},
      {TrackBFamily::kAdd, 0, 0, 0, true, "preset: keep ITCM under 8K"},
      {TrackBFamily::kResidualScaleBias, 0, 0, 0, true,
       "preset: residual_scale_bias (RVV)"},
      {TrackBFamily::kRelu6ScaleBias, 0, 0, 0, true,
       "preset: relu6_scale_bias (RVV)"},
      {TrackBFamily::kMatmulBf16, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kAttentionMatmul, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kMatmulI8, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kConv, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kDWConv, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kSoftmax, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kRMSNorm, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kSwiGLU, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kGELU, 0, 0, 0, false, "preset: default for now"},
      {TrackBFamily::kRoPE, 0, 0, 0, false, "preset: default for now"},
  };
  for (const auto &row : kRows) {
    if (row.family != family) continue;
    if (row.elemBits != 0 && row.elemBits != elemBits) continue;
    if (work < row.minWork) continue;
    if (row.maxWork != 0 && work > row.maxWork) continue;
    return &row;
  }
  return nullptr;
}

} // namespace mlir::coralnpu_compiler
#endif
