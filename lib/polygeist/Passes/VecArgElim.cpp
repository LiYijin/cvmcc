#include "NPU/MyDebug.h"
#include "NPU/NPUDialect.h"
#include "PassDetails.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

using namespace mlir;
using namespace polygeist;

/*

%acc = scf.for() arg (%iter=%input) {
    %res = ... 
    yield %res
}

%acc 和 %iter 分配同一个
*/
namespace {
class VecArgElim : public VecArgElimBase<VecArgElim> {
  void impl(gpu::GPUFuncOp& gpuFunc){
    ICT_DEBUG("Before VecArgElim:");
    gpuFunc.dump();
    ICT_DEBUG("Before VecArgElim End");
    
    auto builder = OpBuilder(gpuFunc->getContext());
    
    gpuFunc.walk([&builder](scf::ForOp forOp){
        std::vector<scf::YieldOp> AllYields;
        forOp.walk([&AllYields](scf::YieldOp yield){AllYields.push_back(yield);});
        
        auto Size=forOp.getNumResults();
        for(decltype(Size) I=0;I<Size;I++){
            // 对应 yield 产生复制指令

            auto ResValue=forOp.getResult(I);
            auto ArgValue=forOp.getRegionIterArg(I);
            auto InputValue=forOp.getInitArgs()[I];

            auto ValueType=ResValue.getType();
            if(ValueType.isa<VectorType>()){
                // 创建对应的 value : ForArgPlaceholderOp
                builder.setInsertionPoint(forOp.getOperation());
                auto placeholderop = builder.create<npu::ForArgPlaceholderOp>(forOp.getLoc(), ValueType);
                auto DstValue=placeholderop.getResult();
                // 替换 scf.for 的 result
                ResValue.replaceAllUsesWith(DstValue);
                // 替换参数在 for 内的使用
                ArgValue.replaceAllUsesWith(DstValue);
                // 复制 input 到 value
                builder.create<npu::MovUBToUBOp>(forOp.getLoc(), DstValue, InputValue);
                // 复制 yield 对应的值到 value
                for(auto& yield:AllYields){
                    auto YieldValue=yield.getOperand(I);
                    builder.setInsertionPoint(yield.getOperation());
                    builder.create<npu::MovUBToUBOp>(forOp.getLoc(), DstValue, YieldValue);
                }
            }
        }
    });

    ICT_DEBUG("After VecArgElim:");
    gpuFunc.dump();
    ICT_DEBUG("After VecArgElim End");
  }
public:
  void runOnOperation() override {
    getOperation()->walk([&](gpu::GPUFuncOp gpuFunc) {impl(gpuFunc);});
  }
};
} // namespace

std::unique_ptr<Pass> mlir::polygeist::createVecArgElimPass() {
  return std::make_unique<VecArgElim>();
}