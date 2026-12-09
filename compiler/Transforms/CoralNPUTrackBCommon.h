#ifndef CORALNPU_TRANSFORMS_TRACKB_COMMON_H
#define CORALNPU_TRANSFORMS_TRACKB_COMMON_H
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringRef.h"
#include <string>

namespace mlir::coralnpu_compiler {

enum class TrackBFamily {
  kNone,
  kMatmulI8, kMatmulBf16, kMatmulF32, kAttentionMatmul, kConv, kDWConv,
  kSoftmax, kRMSNorm, kSwiGLU, kGELU, kRoPE,
  kReLU6, kBiasAdd, kAvgPoolSum, kAvgPoolDiv, kAdd,
  kResidualScaleBias, kRelu6ScaleBias
};
// kLinearFused 已移除；kMatmulI8/kDWConv 保留但 classify 当前不产生

struct TrackBSig { const char* scalars; };
inline TrackBSig trackBSig(TrackBFamily f) {
  switch (f) {
    case TrackBFamily::kMatmulI8:        return {"MNKq"};
    case TrackBFamily::kMatmulBf16:
    case TrackBFamily::kMatmulF32:
    case TrackBFamily::kConv:
    case TrackBFamily::kDWConv:
    case TrackBFamily::kAttentionMatmul: return {"MNK"};
    case TrackBFamily::kSoftmax:         return {"rc"};
    case TrackBFamily::kRMSNorm:         return {"rcf"};
    case TrackBFamily::kSwiGLU:
    case TrackBFamily::kGELU:            return {"n"};
    case TrackBFamily::kRoPE:            return {"rc"};
    case TrackBFamily::kReLU6:           return {"n"};
    case TrackBFamily::kBiasAdd:         return {"rc"};
    // spatial, ch, in_stride, scale, clamp_min, clamp_max
    case TrackBFamily::kAvgPoolSum:      return {"rctslh"};
    case TrackBFamily::kAvgPoolDiv:      return {"nf"};
    case TrackBFamily::kAdd:             return {"nf"};
    // fused elementwise: rows, cols, scale.
    case TrackBFamily::kResidualScaleBias:
    case TrackBFamily::kRelu6ScaleBias:  return {"rcs"};
    default:                             return {""};
  }
}

inline TrackBFamily classify(Operation *op) {
  // TODO（不触发）：1) 命名 linalg.matmul 未单独处理（当前全 generic）；
  //                2) kDWConv 保留枚举，depthwise 走 kConv。
  if (isa<linalg::SoftmaxOp>(op))     return TrackBFamily::kSoftmax;
  if (isa<linalg::BatchMatmulOp>(op)) return TrackBFamily::kAttentionMatmul;
  if (isa<linalg::MatmulOp>(op)) {
    if (op->getNumResults())
      if (auto t = dyn_cast<ShapedType>(op->getResult(0).getType())) {
        if (t.getElementType().isBF16()) return TrackBFamily::kMatmulBf16;
        if (t.getElementType().isF32())  return TrackBFamily::kMatmulF32;
      }
    return TrackBFamily::kNone;
  }

  auto gen = dyn_cast<linalg::GenericOp>(op);
  if (!gen) return TrackBFamily::kNone;

  int nRed = 0;
  for (auto it : gen.getIteratorTypesArray())
    if (it == utils::IteratorType::reduction) nRed++;
  int nIns = gen.getNumDpsInputs();   // ⚠️ 老版 getInputs().size()

  llvm::SmallDenseSet<llvm::StringRef> k; int nOps = 0;
  for (Operation &in : gen.getRegion().front().without_terminator()) {
    k.insert(in.getName().getStringRef()); nOps++;
  }
  auto has = [&](llvm::StringRef n){ return k.contains(n); };

  bool isF32=false,isBf16=false;
  if (op->getNumResults())
    if (auto t = dyn_cast<ShapedType>(op->getResult(0).getType())) {
      isF32=t.getElementType().isF32(); isBf16=t.getElementType().isBF16();
    }

  if (has("math.cos") && has("math.sin")) return TrackBFamily::kRoPE;
  if (nRed>=1 && has("math.rsqrt") && has("arith.mulf")) return TrackBFamily::kRMSNorm;
  if (nRed==0 && has("math.exp") && has("arith.divf")) return TrackBFamily::kSwiGLU;
  if (nRed==0 && (has("math.erf") || has("math.tanh"))) return TrackBFamily::kGELU;

  if (nRed >= 1) {
    if (nIns==2 && has("arith.maximumf") && has("arith.minimumf") && has("arith.addf"))
      return TrackBFamily::kAvgPoolSum;
    if (nIns==2 && has("arith.mulf") && has("arith.addf") && nRed>=2)
      return TrackBFamily::kConv;
    if (nIns==2 && has("arith.mulf") && has("arith.addf") && nRed==1 && nOps<=3) {
      if (isBf16) return TrackBFamily::kMatmulBf16;
      if (isF32)  return TrackBFamily::kMatmulF32;
      return TrackBFamily::kNone;
    }
    // i8 matmul（当前无；启用时连同 api/mock 打开）：
    // if (nIns==2 && has("arith.muli") && has("arith.addi") && nRed==1)
    //   return TrackBFamily::kMatmulI8;
    return TrackBFamily::kNone;
  }

  if (isF32) {
    if (has("arith.maximumf") && has("arith.minimumf")) {
      // relu6(x*scale + bias) fuses two inputs; plain relu6 has one.
      if (nIns==2 && has("arith.mulf") && has("arith.addf"))
        return TrackBFamily::kRelu6ScaleBias;
      return TrackBFamily::kReLU6;
    }
    if (nIns==1 && has("arith.divf") && !has("arith.mulf"))    return TrackBFamily::kAvgPoolDiv;
    // residual + x*scale + bias: three inputs, no reduction, mulf+addf.
    if (nIns==3 && has("arith.mulf") && has("arith.addf"))
      return TrackBFamily::kResidualScaleBias;
    if (nIns==2 && has("arith.mulf") && has("arith.addf"))     return TrackBFamily::kBiasAdd;
    if (nIns==1 && has("arith.addf") && !has("arith.mulf"))    return TrackBFamily::kAdd;
  }
  return TrackBFamily::kNone;
}

inline std::string calleeName(TrackBFamily f, Operation *op) {
  bool bf16=false;
  if (op->getNumResults())
    if (auto t = dyn_cast<ShapedType>(op->getResult(0).getType()))
      bf16=t.getElementType().isBF16();
  switch (f) {
    case TrackBFamily::kMatmulI8:        return "coral_trackb_matmul_i8";
    case TrackBFamily::kMatmulBf16:      return "coral_trackb_matmul_bf16";
    case TrackBFamily::kMatmulF32:       return "coral_trackb_matmul_f32";
    case TrackBFamily::kAttentionMatmul: return "coral_trackb_attention_matmul";
    case TrackBFamily::kConv:            return "coral_trackb_conv";
    case TrackBFamily::kDWConv:          return "coral_trackb_dwconv";
    case TrackBFamily::kRMSNorm: return bf16?"coral_trackb_rmsnorm_bf16":"coral_trackb_rmsnorm";
    case TrackBFamily::kSwiGLU:  return bf16?"coral_trackb_swiglu_bf16":"coral_trackb_swiglu";
    case TrackBFamily::kSoftmax: return bf16?"coral_trackb_softmax_bf16":"coral_trackb_softmax";
    case TrackBFamily::kRoPE:    return "coral_trackb_rope";
    case TrackBFamily::kGELU:    return bf16?"coral_trackb_gelu_bf16":"coral_trackb_gelu";
    case TrackBFamily::kReLU6:       return "coral_trackb_relu6";
    case TrackBFamily::kBiasAdd:     return "coral_trackb_bias_add";
    case TrackBFamily::kAvgPoolSum:  return "coral_trackb_avgpool_sum";
    case TrackBFamily::kAvgPoolDiv:  return "coral_trackb_avgpool_div";
    case TrackBFamily::kAdd:         return "coral_trackb_add";
    case TrackBFamily::kResidualScaleBias:
      return "coral_trackb_residual_scale_bias";
    case TrackBFamily::kRelu6ScaleBias:
      return "coral_trackb_relu6_scale_bias";
    default: return "";
  }
}

} // namespace
#endif
