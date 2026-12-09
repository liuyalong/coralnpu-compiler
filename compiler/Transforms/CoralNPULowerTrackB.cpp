#include "compiler/Transforms/Passes.h"
#include "compiler/Transforms/CoralNPUTrackBCommon.h"
#include "compiler/Transforms/CoralNPUTrackBMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/IR/Builders.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenDialect.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/UKernelOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include <algorithm>
#include <tuple>
#include <utility>

namespace mlir::coralnpu_compiler {
#define GEN_PASS_DEF_CORALNPULOWERTRACKB
#include "compiler/Transforms/Passes.h.inc"
namespace {

class CoralNPULowerTrackBPass
    : public impl::CoralNPULowerTrackBBase<CoralNPULowerTrackBPass> {
public:
  using Base::Base;
  // Set from the target backend option; false keeps fp32 matmul on default.
  bool trackBMatmul = true;
  void runOnOperation() override {
    func::FuncOp fn=getOperation();
    OpBuilder b(&getContext());
    auto module=fn->getParentOfType<ModuleOp>();
    if (!module) return;

    SmallVector<std::pair<Operation*,TrackBFamily>> hits;
    // If a map-selected op does not match its C prototype we cannot emit a
    // correct call. Replacing only the other ops in the same function leaves
    // the mismatched op on default codegen and overflows the 8 KB ITCM, so
    // fall back to default codegen for the whole function.
    bool abiMismatch=false;
    fn.walk([&](Operation *op){
      TrackBFamily fam=classify(op);
      if (fam==TrackBFamily::kNone) return;
      bool want=beatsDefault(op,fam);
      if (want && !matchesTrackBAbi(op,fam)) { abiMismatch=true; return; }
      // A non-contiguous matmul tile cannot use the stride-less kernel; skip
      // just that op (leave it on default) but still replace the other ops in
      // the function (e.g. the fused epilogue).
      if (want && isMatmulFamily(fam) && !isContiguousMatmul(op)) return;
      if (want) hits.push_back({op,fam});
    });
    if (abiMismatch || hits.empty()) return;
    for (auto &pr:hits)
      rewriteToUkernel(b,pr.first,pr.second);
  }

private:
  // Shaped operands (DPS inputs + inits) each family's prototype expects.
  static int expectedShapedOperands(TrackBFamily fam){
    switch (fam){
      case TrackBFamily::kMatmulI8:
      case TrackBFamily::kMatmulBf16:
      case TrackBFamily::kMatmulF32:
      case TrackBFamily::kAttentionMatmul:
      case TrackBFamily::kConv:
      case TrackBFamily::kDWConv:
      case TrackBFamily::kRMSNorm:
      case TrackBFamily::kSwiGLU:
      case TrackBFamily::kBiasAdd:
      case TrackBFamily::kAvgPoolSum:
      case TrackBFamily::kRelu6ScaleBias: return 3;
      case TrackBFamily::kSoftmax:
      case TrackBFamily::kGELU:
      case TrackBFamily::kReLU6:
      case TrackBFamily::kAvgPoolDiv:
      case TrackBFamily::kAdd: return 2;
      case TrackBFamily::kRoPE:
      case TrackBFamily::kResidualScaleBias: return 4;
      default: return -1;
    }
  }
  static bool isMatmulFamily(TrackBFamily fam){
    switch (fam){
      case TrackBFamily::kMatmulI8:
      case TrackBFamily::kMatmulBf16:
      case TrackBFamily::kMatmulF32:
      case TrackBFamily::kAttentionMatmul:
      case TrackBFamily::kConv:
      case TrackBFamily::kDWConv: return true;
      default: return false;
    }
  }
  // The matmul kernels take no strides: they assume the tile is a contiguous
  // [M][K] / [K][N] / [M][N] block. Only replace when that holds (the tile
  // covers full N and K, or the operand was not sliced).
  bool isContiguousMatmul(Operation *op){
    auto dps=dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps) return false;
    int64_t M,N,K; std::tie(M,N,K)=matmulMNK(op);
    // Tensors are logically contiguous, so an extract_slice tile is
    // contiguous exactly when it covers the full innermost extent (with step
    // 1) and the innermost source extent equals the tile's inner size. For
    // rank > 2, dims before the last two must also be fully covered.
    auto contiguous=[&](Value v,int64_t inner)->bool{
      auto slice=v.getDefiningOp<tensor::ExtractSliceOp>();
      if (!slice) return true;
      auto srcTy=dyn_cast<ShapedType>(slice.getSource().getType());
      auto dstTy=dyn_cast<ShapedType>(slice.getResult().getType());
      if (!srcTy || !dstTy || !srcTy.hasStaticShape() ||
          !dstTy.hasStaticShape())
        return false;
      int rank=dstTy.getRank();
      auto sizes=slice.getStaticSizes();
      auto strides=slice.getStaticStrides();
      auto offsets=slice.getStaticOffsets();
      if (rank<2 || static_cast<int>(sizes.size())!=rank ||
          static_cast<int>(strides.size())!=rank ||
          static_cast<int>(offsets.size())!=rank)
        return false;
      if (ShapedType::isDynamic(sizes[rank-1]) ||
          ShapedType::isDynamic(strides[rank-1]) ||
          ShapedType::isDynamic(offsets[rank-1]))
        return false;
      if (sizes[rank-1]!=srcTy.getShape()[rank-1] ||
          strides[rank-1]!=1 || offsets[rank-1]!=0)
        return false;
      for (int i=0;i<rank-2;++i) {
        if (ShapedType::isDynamic(sizes[i]) ||
            sizes[i]!=srcTy.getShape()[i] ||
            strides[i]!=1 || offsets[i]!=0)
          return false;
      }
      return srcTy.getShape()[rank-1]==inner;
    };
    auto ins=dps.getDpsInputs();
    if (ins.size()<2 || dps.getDpsInits().empty()) return false;
    return contiguous(ins[0],K) && contiguous(ins[1],N) &&
           contiguous(dps.getDpsInits()[0],N);
  }
  bool matchesTrackBAbi(Operation *op, TrackBFamily fam){
    auto dps=dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps) return false;
    int n=0;
    for (Value v:dps.getDpsInputs()) if (isa<ShapedType>(v.getType())) ++n;
    for (Value v:dps.getDpsInits()) if (isa<ShapedType>(v.getType())) ++n;
    int expected=expectedShapedOperands(fam);
    return expected<0 || n==expected;
  }
  // For kResidualScaleBias the generic body is
  //   addf(residual, addf(mulf(x, scale), bias))
  // where `scale` is a captured arith.constant. Extract it; return false when
  // it is not a constant so the caller can leave the op on default codegen.
  static bool extractMulScale(Operation *op, float &scale){
    auto gen=dyn_cast<linalg::GenericOp>(op);
    if (!gen) return false;
    for (Operation &inner:gen.getRegion().front().without_terminator()){
      auto mul=dyn_cast<arith::MulFOp>(inner);
      if (!mul) continue;
      for (Value v : {mul.getLhs(), mul.getRhs()}){
        auto cst=v.getDefiningOp<arith::ConstantOp>();
        if (!cst) continue;
        if (auto fa=dyn_cast<FloatAttr>(cst.getValue())){
          scale=static_cast<float>(fa.getValueAsDouble());
          return true;
        }
      }
    }
    return false;
  }
  // Extract a float constant used by divf (divisor) or addf (bias).
  template <typename OpTy>
  static bool extractConstOperand(Operation *op, float &value){
    auto gen=dyn_cast<linalg::GenericOp>(op);
    if (!gen) return false;
    for (Operation &inner:gen.getRegion().front().without_terminator()){
      auto bin=dyn_cast<OpTy>(inner);
      if (!bin) continue;
      for (Value v : {bin.getLhs(), bin.getRhs()}){
        auto cst=v.getDefiningOp<arith::ConstantOp>();
        if (!cst) continue;
        if (auto fa=dyn_cast<FloatAttr>(cst.getValue())){
          value=static_cast<float>(fa.getValueAsDouble());
          return true;
        }
      }
    }
    return false;
  }

  // Decision policy (preset, later measured) lives in CoralNPUTrackBMap.h.
  // `work` is MACs for matmul-like families and result element count otherwise.
  bool beatsDefault(Operation *op, TrackBFamily fam){
    // The fp32 matmul decision is controlled by the runtime option so the map
    // row does not require a rebuild to A/B it.
    if (fam==TrackBFamily::kMatmulF32){
      if (!trackBMatmul) return false;
      return ioBytes(op) <= 64*1024*1024;
    }
    const TrackBDecisionRow *row =
        lookupTrackBDecision(fam, elemBits(op), workOf(op,fam));
    if (!row || !row->useTrackB) return false;
    // Safety cap carried over from the previous heuristic: do not route very
    // large dispatches that would blow up DTCM/stack.
    int64_t bytes=ioBytes(op);
    return bytes <= (isZvtEligible(fam) ? 64 : 16) * 1024 * 1024;
  }
  unsigned elemBits(Operation *op){
    if (auto s=resultShaped(op)) return s.getElementTypeBitWidth();
    return 0;
  }
  int64_t workOf(Operation *op, TrackBFamily fam){
    switch (fam){
      case TrackBFamily::kMatmulI8: case TrackBFamily::kMatmulBf16:
      case TrackBFamily::kMatmulF32: case TrackBFamily::kAttentionMatmul:
      case TrackBFamily::kConv: case TrackBFamily::kDWConv:{
        int64_t M,N,K; std::tie(M,N,K)=matmulMNK(op); return M*N*K; }
      default: return numElems(op);
    }
  }
  int64_t ioBytes(Operation *op){
    int64_t t=0;
    auto add=[&](Value v){ if(auto m=dyn_cast<ShapedType>(v.getType()))
      if(m.hasStaticShape()) t+=m.getNumElements()*(m.getElementTypeBitWidth()/8); };
    for (Value in:op->getOperands()) add(in);
    if (!op->getResults().empty()) for (Value o:op->getResults()) add(o);
    return t;
  }
  ShapedType resultShaped(Operation *op){
    if (!op->getResults().empty())
      if (auto s=dyn_cast<ShapedType>(op->getResult(0).getType())) return s;
    if (auto dps=dyn_cast<DestinationStyleOpInterface>(op))
      if (!dps.getDpsInits().empty())
        if (auto s=dyn_cast<ShapedType>(dps.getDpsInits()[0].getType())) return s;
    return nullptr;
  }
  std::tuple<int64_t,int64_t,int64_t> matmulMNK(Operation *op){
    int64_t M=1,N=1,K=1;
    if (auto c=resultShaped(op))
      if (c.getRank()>=2){ M=c.getShape()[c.getRank()-2]; N=c.getShape()[c.getRank()-1]; }
    for (Value v:op->getOperands())
      if (auto a=dyn_cast<ShapedType>(v.getType()))
        if (a.getRank()>=2){ K=a.getShape()[a.getRank()-1]; break; }
    return std::make_tuple(M,N,K);
  }
  std::pair<int64_t,int64_t> rowsCols(Operation *op, TrackBFamily fam){
    if (fam==TrackBFamily::kAvgPoolSum){
      int64_t spatial=1,ch=1;
      for (Value v:op->getOperands())
        if (auto m=dyn_cast<ShapedType>(v.getType()))
          if (m.getRank()>=2){ spatial=m.getShape()[0]; break; }
      if (auto o=resultShaped(op)) if (o.hasStaticShape()) ch=o.getNumElements();
      return {spatial,ch};
    }
    if (auto r=resultShaped(op)){
      if (r.getRank()>=2){auto s=r.getShape(); return {s[r.getRank()-2],s[r.getRank()-1]};}
      if (r.getRank()==1) return {1,r.getShape()[0]};
    }
    return {1,1};
  }
  int64_t numElems(Operation *op){
    if (auto m=resultShaped(op)) if (m.hasStaticShape()) return m.getNumElements();
    return 1;
  }
  // Row stride (in elements) of the first input, using the slice source shape
  // so it stays correct when the channel dimension is tiled.
  int64_t inputRowStride(Operation *op){
    auto dps=dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps || dps.getDpsInputs().empty()) return 0;
    Value in=dps.getDpsInputs()[0];
    Type ty=in.getType();
    if (auto slice=in.getDefiningOp<tensor::ExtractSliceOp>())
      ty=slice.getSource().getType();
    if (auto s=dyn_cast<ShapedType>(ty))
      if (s.hasStaticShape() && s.getRank()>=2)
        return s.getShape()[s.getRank()-1];
    return 0;
  }
  bool isZvtEligible(TrackBFamily f){
    return f==TrackBFamily::kMatmulI8||f==TrackBFamily::kMatmulBf16||
           f==TrackBFamily::kMatmulF32||f==TrackBFamily::kAttentionMatmul||
           f==TrackBFamily::kConv||f==TrackBFamily::kDWConv;
  }
  void declareExtern(ModuleOp m, OpBuilder &b, StringRef name, TrackBFamily fam,
                     Operation *op, llvm::StringSet<> &declared){
    if (!declared.insert(name).second) return;
    if (m.lookupSymbol<func::FuncOp>(name)) return;
    Type i32=b.getI32Type(), f32=b.getF32Type();
    auto ptrTy=LLVM::LLVMPointerType::get(b.getContext());
    SmallVector<Type> ins;
    for (Value v:op->getOperands())
      if (isa<MemRefType>(v.getType())) ins.push_back(ptrTy);
    for (const char* p=trackBSig(fam).scalars; *p; ++p){
      if (*p=='q') ins.append({i32,f32,i32,f32});
      else if (*p=='f') ins.push_back(f32);
      else ins.push_back(i32);
    }
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(m.getBody());
    auto fn=b.create<func::FuncOp>(m.getLoc(),name,b.getFunctionType(ins,{i32}));
    fn.setPrivate();
  }
  Value memrefToPtr(OpBuilder &b, Location loc, Value memref){
    Value idx=b.create<memref::ExtractAlignedPointerAsIndexOp>(loc,memref);
    Value i64=b.create<arith::IndexCastOp>(loc,b.getI64Type(),idx);
    return b.create<LLVM::IntToPtrOp>(loc,LLVM::LLVMPointerType::get(b.getContext()),i64);
  }
  // Replace the matched linalg op with `iree_codegen.ukernel.generic`.
  // IREE bufferizes it through its DstBufferizable interface and
  // LowerUKernelOpsToCalls turns it into a bare-pointer func.call:
  //   (base_ptr, offset) per shaped operand, then the scalar operands.
  void rewriteToUkernel(OpBuilder &b, Operation *op, TrackBFamily fam){
    auto dps=dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps) return;
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPoint(op);
    Location loc=op->getLoc();
    std::string callee=calleeName(fam,op);
    auto ci=[&](int64_t c)->Value{ return b.create<arith::ConstantIntOp>(loc,c,32); };
    int64_t M=1,N=1,K=1,n=numElems(op);
    if (fam==TrackBFamily::kMatmulI8||fam==TrackBFamily::kMatmulBf16||
        fam==TrackBFamily::kMatmulF32||fam==TrackBFamily::kConv||
        fam==TrackBFamily::kDWConv||fam==TrackBFamily::kAttentionMatmul)
      std::tie(M,N,K)=matmulMNK(op);
    int64_t r,c; std::tie(r,c)=rowsCols(op,fam);
    float scale=1.0f;
    if ((fam==TrackBFamily::kResidualScaleBias||
         fam==TrackBFamily::kRelu6ScaleBias||
         fam==TrackBFamily::kAvgPoolSum) &&
        !extractMulScale(op,scale))
      return;
    // 'f' is the real divisor (avgpool_div) or bias (add), not a placeholder.
    float fScalar=1.0f;
    if (fam==TrackBFamily::kAvgPoolDiv){
      if (!extractConstOperand<arith::DivFOp>(op,fScalar)) return;
    } else if (fam==TrackBFamily::kAdd){
      if (!extractConstOperand<arith::AddFOp>(op,fScalar)) return;
    }
    // avgpool_sum also passes the input row stride and the clamp bounds.
    int64_t inStride=0;
    float clampMin=0.0f, clampMax=0.0f;
    if (fam==TrackBFamily::kAvgPoolSum){
      inStride=inputRowStride(op);
      if (inStride<=0) return;
      if (!extractConstOperand<arith::MaximumFOp>(op,clampMin)) return;
      if (!extractConstOperand<arith::MinimumFOp>(op,clampMax)) return;
    }
    SmallVector<Value> scalars;
    for (const char* p=trackBSig(fam).scalars; *p; ++p){
      switch (*p){
        case 'M': scalars.push_back(ci(M)); break;
        case 'N': scalars.push_back(ci(N)); break;
        case 'K': scalars.push_back(ci(K)); break;
        case 'n': scalars.push_back(ci(n)); break;
        case 'r': scalars.push_back(ci(r)); break;
        case 'c': scalars.push_back(ci(c)); break;
        case 'f': scalars.push_back(mkF32(b,loc,fScalar)); break;
        case 't': scalars.push_back(ci(inStride)); break;
        case 's': scalars.push_back(mkF32(b,loc,scale)); break;
        case 'l': scalars.push_back(mkF32(b,loc,clampMin)); break;
        case 'h': scalars.push_back(mkF32(b,loc,clampMax)); break;
        case 'q': scalars.push_back(ci(0)); scalars.push_back(mkF32(b,loc,1.0f));
                  scalars.push_back(ci(0)); scalars.push_back(mkF32(b,loc,1.0f)); break;
      }
    }
    // Drop the strides from the ukernel ABI (empty list per shaped operand);
    // the kernels take a contiguous base pointer plus an element offset.
    SmallVector<SmallVector<int64_t>> stridedDims;
    auto addStrided=[&](ValueRange vs){
      for (Value v:vs)
        if (isa<ShapedType>(v.getType())) stridedDims.push_back({});
    };
    addStrided(dps.getDpsInputs());
    addStrided(dps.getDpsInits());
    addStrided(scalars);
    // Mark the callee as statically linked. Without this IREE rewrites the
    // call into a runtime import (environment.import_thunk), which the
    // bare-metal CoralNPU CRT does not resolve; `hal.import.static` keeps a
    // normal external call that the linker binds against libtrackb_mock.a.
    NamedAttrList fnDefAttrs;
    fnDefAttrs.append("hal.import.static", b.getUnitAttr());
    auto uk=b.create<mlir::iree_compiler::IREE::Codegen::UKernelGenericOp>(
        loc, op->getResultTypes(), callee, dps.getDpsInputs(),
        dps.getDpsInits(), scalars, fnDefAttrs.getDictionary(b.getContext()),
        stridedDims);
    op->replaceAllUsesWith(uk->getResults());
    op->erase();
  }
  Value mkF32(OpBuilder &b, Location loc, float v){
    return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(v));
  }
};
} // namespace
std::unique_ptr<Pass> createCoralNPULowerTrackBPass(){
  return std::make_unique<CoralNPULowerTrackBPass>();
}
std::unique_ptr<Pass> createCoralNPULowerTrackBPass(bool trackBMatmul){
  auto pass=std::make_unique<CoralNPULowerTrackBPass>();
  pass->trackBMatmul=trackBMatmul;
  return pass;
}
} // namespace

