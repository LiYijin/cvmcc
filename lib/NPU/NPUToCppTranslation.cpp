//===- NPUToCppTranslation.cpp - MLIR to Cambricon BANG-C/C++ calls -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

#include "mlir/Support/IndentedOstream.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include "llvm/Demangle/Demangle.h"

#include "NPU/NPUDialect.h"
#include "NPU/NPUToCppTranslation.h"

#include <cstdlib>
#include <stack>
#include <utility>

#define DEBUG_TYPE "npu-to-cpp"

using namespace mlir;
using namespace mlir::memref;
using namespace mlir::arith;
using namespace mlir::emitc;
using llvm::formatv;

/// This file was copied from
/// `llvm-project/mlir/lib/Target/Cpp/TranslateToCpp.cpp`.

/// Convenience functions to produce interleaved output with functions returning
/// a LogicalResult. This is different than those in STLExtras as functions used
/// on each element doesn't return a string.
template <typename ForwardIterator, typename UnaryFunctor,
          typename NullaryFunctor>
inline LogicalResult
interleaveWithError(ForwardIterator begin, ForwardIterator end,
                    UnaryFunctor eachFn, NullaryFunctor betweenFn) {
  if (begin == end)
    return success();
  if (failed(eachFn(*begin)))
    return failure();
  ++begin;
  for (; begin != end; ++begin) {
    betweenFn();
    if (failed(eachFn(*begin)))
      return failure();
  }
  return success();
}

template <typename Container, typename UnaryFunctor, typename NullaryFunctor>
inline LogicalResult interleaveWithError(const Container &c,
                                         UnaryFunctor eachFn,
                                         NullaryFunctor betweenFn) {
  return interleaveWithError(c.begin(), c.end(), eachFn, betweenFn);
}

template <typename Container, typename UnaryFunctor>
inline LogicalResult interleaveCommaWithError(const Container &c,
                                              raw_ostream &os,
                                              UnaryFunctor eachFn) {
  return interleaveWithError(c.begin(), c.end(), eachFn, [&]() { os << ", "; });
}

// For llvm GEPOp, such as:
//   %4 = llvm.getelementptr %0[%3] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f32
// We need print '+' between its operands.
template <typename Container, typename UnaryFunctor>
inline LogicalResult interleaveAddWithError(const Container &c, raw_ostream &os,
                                            UnaryFunctor eachFn) {
  return interleaveWithError(c.begin(), c.end(), eachFn,
                             [&]() { os << " + "; });
}

namespace {
/// Emitter that uses dialect specific emitters to emit C++ code.
struct CppEmitter {
  llvm::DenseMap<Type, std::string> localAggregates;
  llvm::DenseSet<Value> tileBuffers;
  llvm::DenseSet<Value> localCachedBuffers;
  bool inLocalCacheFastPath = false;
  llvm::DenseMap<Value, std::string> localOrigName;
  void *activeStateRecurrence = nullptr;
  llvm::DenseSet<Operation *> preEmittedOps;
  struct CachedTileRead {
    Value mem;
    Value offset;
    Value upperBound;
    std::string bufName;
    std::string validName;
  };
  SmallVector<CachedTileRead, 4> tileReadCache;
  unsigned tileCacheId = 0;
  bool groupY = false;
  bool fuseX = false;
  bool fuseZ = false;
  bool persistentX = false;
  Operation *partitionedStage = nullptr;
  StringRef dotAxis;
  Operation *dotLoop = nullptr;
  Operation *dotEpilogue = nullptr;
  Operation *dotStore = nullptr;
  Value dotOutput, dotSum;
  // General dotAxis=="X" vectorized epilogue (out[col*os] = dotSum + optional bias[col*bs])
  struct DotXEpilogue {
    Value outMem, outIdx, outStep;
    Value biasMem, biasIdx, biasStep;
    bool valid = false;
  } dotXEpilogue;
  llvm::DenseMap<Value, Value> rowPitches;
  Operation *tileCopy = nullptr;
  Operation *broadcastRead = nullptr;
  Operation *prefixScan = nullptr, *memoExp = nullptr;
  Value selectedColumn, lookupColumn;
  memref::StoreOp prefixAppend;
  explicit CppEmitter(raw_ostream &os, bool declareVariablesAtTop);

  /// Emits attribute or returns failure.
  LogicalResult emitAttribute(Location loc, Attribute attr);

  /// Emits operation 'op' with/without training semicolon or returns failure.
  LogicalResult emitOperation(Operation &op, bool trailingSemicolon);

  /// Emits type 'type' or returns failure.
  LogicalResult emitType(Location loc, Type type);

  /// Emits array of types as a std::tuple of the emitted types.
  /// - emits void for an empty array;
  /// - emits the type of the only element for arrays of size one;
  /// - emits a std::tuple otherwise;
  LogicalResult emitTypes(Location loc, ArrayRef<Type> types);

  /// Emits array of types as a std::tuple of the emitted types independently of
  /// the array size.
  LogicalResult emitTupleType(Location loc, ArrayRef<Type> types);

  /// Emits an assignment for a variable which has been declared previously.
  LogicalResult emitVariableAssignment(OpResult result);

  /// Emits a variable declaration for a result of an operation.
  LogicalResult emitVariableDeclaration(OpResult result,
                                        bool trailingSemicolon);

  /// Emits the variable declaration and assignment prefix for 'op'.
  /// - emits separate variable followed by std::tie for multi-valued operation;
  /// - emits single type followed by variable for single result;
  /// - emits nothing if no value produced by op;
  /// Emits final '=' operator where a type is produced. Returns failure if
  /// any result type could not be converted.
  LogicalResult emitAssignPrefix(Operation &op);

  /// Emits a label for the block.
  LogicalResult emitLabel(Block &block);

  /// Emits the operands and atttributes of the operation. All operands are
  /// emitted first and then all attributes in alphabetical order.
  LogicalResult emitOperandsAndAttributes(Operation &op,
                                          ArrayRef<StringRef> exclude = {});

  /// Emits the operands of the operation. All operands are emitted in order.
  LogicalResult emitOperands(Operation &op);

  /// Emits the operands of the operation. All operands should be added
  /// together.
  LogicalResult emitAddLikeOperands(Operation &op);

  /// Return the existing or a new name for a Value.
  StringRef getOrCreateName(Value val);

  /// Return the existing or a new label of a Block.
  StringRef getOrCreateName(Block &block);

  /// Create a new name for a Value.
  void createValueName(Value val, StringRef name);
  void overrideValueName(Value val, StringRef name) {
    valueMapper.insert(val, name.str());
  }

  /// Whether to map an mlir integer to a unsigned integer in C++.
  bool shouldMapToUnsigned(IntegerType::SignednessSemantics val);

  /// RAII helper function to manage entering/exiting C++ scopes.
  struct Scope {
    Scope(CppEmitter &emitter)
        : valueMapperScope(emitter.valueMapper),
          blockMapperScope(emitter.blockMapper), emitter(emitter) {
      emitter.valueInScopeCount.push(emitter.valueInScopeCount.top());
      emitter.labelInScopeCount.push(emitter.labelInScopeCount.top());
    }
    ~Scope() {
      emitter.valueInScopeCount.pop();
      emitter.labelInScopeCount.pop();
    }

  private:
    llvm::ScopedHashTableScope<Value, std::string> valueMapperScope;
    llvm::ScopedHashTableScope<Block *, std::string> blockMapperScope;
    CppEmitter &emitter;
  };

  /// Returns wether the Value is assigned to a C++ variable in the scope.
  bool hasValueInScope(Value val);

  // Returns whether a label is assigned to the block.
  bool hasBlockLabel(Block &block);

  /// Returns the output stream.
  raw_indented_ostream &ostream() { return os; };

  /// Returns if all variables for op results and basic block arguments need to
  /// be declared at the beginning of a function.
  bool shouldDeclareVariablesAtTop() { return declareVariablesAtTop; };

private:
  using ValueMapper = llvm::ScopedHashTable<Value, std::string>;
  using BlockMapper = llvm::ScopedHashTable<Block *, std::string>;

  /// Output stream to emit to.
  raw_indented_ostream os;

  /// Boolean to enforce that all variables for op results and block
  /// arguments are declared at the beginning of the function. This also
  /// includes results from ops located in nested regions.
  bool declareVariablesAtTop;

  /// Map from value to name of C++ variable that contain the name.
  ValueMapper valueMapper;

  /// Map from block to name of C++ label.
  BlockMapper blockMapper;

  /// The number of values in the current scope. This is used to declare the
  /// names of values in a scope.
  std::stack<int64_t> valueInScopeCount;
  std::stack<int64_t> labelInScopeCount;
};
} // namespace

static LogicalResult printConstantOp(CppEmitter &emitter, Operation *operation,
                                     Attribute value) {
  OpResult result = operation->getResult(0);

  // Only emit an assignment as the variable was already declared when printing
  // the FuncOp.
  if (emitter.shouldDeclareVariablesAtTop()) {
    // Skip the assignment if the emitc.constant has no value.
    if (auto oAttr = dyn_cast<emitc::OpaqueAttr>(value)) {
      if (oAttr.getValue().empty())
        return success();
    }

    if (failed(emitter.emitVariableAssignment(result)))
      return failure();
    return emitter.emitAttribute(operation->getLoc(), value);
  }

  // Emit a variable declaration for an emitc.constant op without value.
  if (auto oAttr = dyn_cast<emitc::OpaqueAttr>(value)) {
    if (oAttr.getValue().empty())
      // The semicolon gets printed by the emitOperation function.
      return emitter.emitVariableDeclaration(result,
                                             /*trailingSemicolon=*/false);
  }

  if (auto vecType = dyn_cast<VectorType>(result.getType())) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();

    auto denseAttr = dyn_cast<DenseFPElementsAttr>(value);
    assert(denseAttr && denseAttr.isSplat());

    auto &os = emitter.ostream();
    os << "__bang_write_value(" << emitter.getOrCreateName(result) << ", "
       << vecType.getNumElements() << ", ";

    auto attr = FloatAttr::get(vecType.getElementType(), denseAttr.getSplatValue<APFloat>());
    if (failed(emitter.emitAttribute(result.getLoc(), attr)))
      return failure();
    os << ")";
    return success();
  }

  // Emit a variable declaration.
  if (failed(emitter.emitAssignPrefix(*operation)))
    return failure();

  return emitter.emitAttribute(operation->getLoc(), value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    emitc::ConstantOp constantOp) {
  Operation *operation = constantOp.getOperation();
  Attribute value = constantOp.getValue();

  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    emitc::VariableOp variableOp) {
  Operation *operation = variableOp.getOperation();
  Attribute value = variableOp.getValue();

  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    arith::ConstantOp constantOp) {
  Operation *operation = constantOp.getOperation();
  Attribute value = constantOp.getValue();

  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    func::ConstantOp constantOp) {
  Operation *operation = constantOp.getOperation();
  Attribute value = constantOp.getValueAttr();

  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    LLVM::ConstantOp constantOp) {
  Operation *operation = constantOp.getOperation();
  Attribute value = constantOp.getValueAttr();

  return printConstantOp(emitter, operation, value);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    LLVM::UndefOp undefOp) {
  auto result = undefOp->getResult(0);
  // LLVM undef can be any value. Pick zero for scalar loop initializers
  // so that copying a loop-carried value never reads uninitialized C++ data.
  if (result.getType().isIntOrIndexOrFloat()) {
    if (failed(emitter.emitAssignPrefix(*undefOp)))
      return failure();
    emitter.ostream() << "0";
    return success();
  }
  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, false)))
      return failure();
  }
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    LLVM::ZeroOp zeroOp) {
  auto& os = emitter.ostream();
  if (failed(emitter.emitAssignPrefix(*zeroOp.getOperation())))
    return failure();
  
  os << "(";
  if (failed(emitter.emitType(zeroOp.getLoc(), zeroOp.getType())))
    return failure();
  os << ")0";

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    emitc::AssignOp assignOp) {
  auto variableOp = cast<emitc::VariableOp>(assignOp.getVar().getDefiningOp());
  OpResult result = variableOp->getResult(0);

  if (auto vecTy = dyn_cast<VectorType>(result.getType())) {
    // Since the vector type will be lowered as an array on nram which is not
    // assignable, so we should overload the emitter using a nram to nram memcpy
    // instead.
    if (!emitter.hasValueInScope(result))
      return failure();

    emitter.ostream() << "__memcpy(" << emitter.getOrCreateName(result) << ", "
                      << emitter.getOrCreateName(assignOp.getValue()) << ", "
                      << vecTy.getNumElements() *
                             vecTy.getElementTypeBitWidth() / 8
                      << ", NRAM2NRAM)";
  } else {
    if (failed(emitter.emitVariableAssignment(result)))
      return failure();

    emitter.ostream() << emitter.getOrCreateName(assignOp.getValue());
  }
  return success();
}

// Process the builtin.unrealized_conversion_cast operation:
//   %0 = "builtin.unrealized_conversion_cast"(%1) : (index) -> i32
//   ->
//   %0 = %1; (%1 has been converted to i32)
template <typename OpTy>
LogicalResult printCStyleCastOp(CppEmitter &emitter, OpTy operation) {
  if (failed(emitter.emitAssignPrefix(*operation)))
    return failure();
  raw_ostream &os = emitter.ostream();
  os << "(";
  emitter.emitType(
      operation.getLoc(),
      operation->getResult(0)
          .getType()); // require add type cast same to the operation's type
  os << ")";
  if (emitter.inLocalCacheFastPath &&
      isa<UnrealizedConversionCastOp>(operation.getOperation()) &&
      operation->getNumOperands() == 1) {
    if (auto it = emitter.localOrigName.find(operation->getOperand(0));
        it != emitter.localOrigName.end()) {
      os << it->second;
      return success();
    }
  }
  if (failed(emitter.emitOperands(*operation)))
    return failure();
  return success();
}

template <typename OpTy>
static LogicalResult printArithBinaryOp(CppEmitter &emitter, OpTy arithOp,
                                        StringRef opcode) {
  auto &os = emitter.ostream();

  auto lhs = arithOp.getLhs();
  auto rhs = arithOp.getRhs();

  if (failed(emitter.emitAssignPrefix(*arithOp.getOperation()))) {
    arithOp->emitError("cannot declare variable");
    return failure();
  }

  if (!emitter.hasValueInScope(lhs) || !emitter.hasValueInScope(rhs))
    return failure();

  if (arithOp->hasAttr("cvmcc.unsigned_index"))
    os << "(uint64_t)";
  if constexpr (std::is_same_v<OpTy, arith::DivUIOp> ||
                std::is_same_v<OpTy, arith::DivSIOp>) {
    if (arithOp->hasAttr("cvmcc.index_div")) {
      auto x = emitter.getOrCreateName(lhs), y = emitter.getOrCreateName(rhs);
      // A negative signed operand also fails the unsigned range check.
      const char *wide = std::is_same_v<OpTy, arith::DivUIOp> ? "uint64_t" : "int64_t";
      if constexpr (std::is_same_v<OpTy, arith::DivUIOp>)
        os << "(uint64_t)" << x << " < (uint64_t)" << y << " ? 0 : ";
      os << "(((uint64_t)" << x << " | (uint64_t)" << y
         << ") <= 0xffffffffULL ? (" << wide << ")((uint32_t)" << x
         << " / (uint32_t)" << y << ") : (" << wide << ")" << x
         << " / (" << wide << ")" << y << ")";
      return success();
    }
  }
  if constexpr (std::is_same_v<OpTy, arith::ShRUIOp> ||
                std::is_same_v<OpTy, arith::ShLIOp>) {
    auto bits = lhs.getType().getIntOrFloatBitWidth();
    if (bits > 1) os << "(uint" << bits << "_t)";
  }
  os << "(" << emitter.getOrCreateName(lhs) << ") " << opcode << " ("
     << emitter.getOrCreateName(rhs) << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, arith::ShLIOp lshOp) {
  return printArithBinaryOp(emitter, lshOp, "<<");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::DivSIOp divOp) {
  return printArithBinaryOp(emitter, divOp, "/");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::DivUIOp divOp) {
  return printArithBinaryOp(emitter, divOp, "/");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::RemSIOp remOp) {
  return printArithBinaryOp(emitter, remOp, "%");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::RemUIOp remOp) {
  return printArithBinaryOp(emitter, remOp, "%");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::MulIOp mulOp) {
  return printArithBinaryOp(emitter, mulOp, "*");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::DivFOp divOp) {
  return printArithBinaryOp(emitter, divOp, "/");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::AddIOp addOp) {
  return printArithBinaryOp(emitter, addOp, "+");
}
static LogicalResult printOperation(CppEmitter &emitter, arith::AddFOp addOp) {
  return printArithBinaryOp(emitter, addOp, "+");
}
static LogicalResult printOperation(CppEmitter &emitter, arith::SubIOp subOp) {
  return printArithBinaryOp(emitter, subOp, "-");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::AndIOp andOp) {
  return printArithBinaryOp(emitter, andOp, "&");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::XOrIOp xorOp) {
  return printArithBinaryOp(emitter, xorOp, "^");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::OrIOp orOp) {
  return printArithBinaryOp(emitter, orOp, "|");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::ShRSIOp shrOp) {
  return printArithBinaryOp(emitter, shrOp, ">>");
}

static LogicalResult printOperation(CppEmitter &emitter, arith::ShRUIOp shrOp) {
  return printArithBinaryOp(emitter, shrOp, ">>");
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    arith::MaxNumFOp maxOp) {
  auto &os = emitter.ostream();
  auto lhs = maxOp.getLhs();
  auto rhs = maxOp.getRhs();

  if (failed(emitter.emitAssignPrefix(*maxOp.getOperation())))
    return failure();

  if (!emitter.hasValueInScope(lhs) || !emitter.hasValueInScope(rhs))
    return failure();
  os << "__cn_scalar_max_f32(";
  os << emitter.getOrCreateName(lhs);
  os << ", ";
  os << emitter.getOrCreateName(rhs);
  os << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
  arith::MinNumFOp minOp) {
  auto &os = emitter.ostream();
  auto lhs = minOp.getLhs();
  auto rhs = minOp.getRhs();

  if (failed(emitter.emitAssignPrefix(*minOp.getOperation())))
    return failure();

  if (!emitter.hasValueInScope(lhs) || !emitter.hasValueInScope(rhs))
    return failure();
  os << "__cn_scalar_min_f32(";
  os << emitter.getOrCreateName(lhs);
  os << ", ";
  os << emitter.getOrCreateName(rhs);
  os << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, arith::CmpIOp &cmpOp) {
  auto &os = emitter.ostream();

  auto lhs = cmpOp.getLhs();
  auto rhs = cmpOp.getRhs();

  // cncc 5.8 InstCombine can cycle folding paired signed bounds on
  // an i64 phi into a single unsigned range check. Materialize only
  // the sign test of such values, leaving ordinary comparisons alone.
  if (!emitter.shouldDeclareVariablesAtTop() && lhs.getType().isInteger(64) &&
      (lhs.getDefiningOp<scf::IfOp>() || lhs.getDefiningOp<emitc::VariableOp>()) &&
      cmpOp.getPredicate() == arith::CmpIPredicate::slt &&
      matchPattern(rhs, m_Zero()) &&
      llvm::any_of(lhs.getUsers(), [](Operation *user) {
        auto cmp = dyn_cast<arith::CmpIOp>(user);
        return cmp && cmp.getPredicate() == arith::CmpIPredicate::sge;
      }))
    os << "volatile ";

  if (failed(emitter.emitAssignPrefix(*cmpOp.getOperation())))
    return failure();

  if (!emitter.hasValueInScope(lhs) || !emitter.hasValueInScope(rhs))
    return failure();

  // MLIR index has no signedness. BANG declares it as size_t, so
  // comparisons like (index - 1) >= 0 must recover signed semantics.
  auto pred = cmpOp.getPredicate();
  bool signedIndex = lhs.getType().isIndex() &&
      (pred == arith::CmpIPredicate::slt || pred == arith::CmpIPredicate::sle ||
       pred == arith::CmpIPredicate::sgt || pred == arith::CmpIPredicate::sge);
  std::string cast = signedIndex ? "(int64_t)" : "";
  if (auto it = dyn_cast<IntegerType>(lhs.getType())) {
    if (it.getWidth() > 1 &&
        (pred == arith::CmpIPredicate::ult || pred == arith::CmpIPredicate::ule ||
         pred == arith::CmpIPredicate::ugt || pred == arith::CmpIPredicate::uge))
      cast = "(uint" + std::to_string(it.getWidth()) + "_t)";
  }
  os << cast << emitter.getOrCreateName(lhs);

  switch (cmpOp.getPredicate()) {
  case arith::CmpIPredicate::eq:
    os << " == ";
    break;
  case arith::CmpIPredicate::ne:
    os << " != ";
    break;
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge:
    os << " >= ";
    break;
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt:
    os << " > ";
    break;
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule:
    os << " <= ";
    break;
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult:
    os << " < ";
    break;
  }

  os << cast << emitter.getOrCreateName(rhs);

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, arith::CmpFOp &cmpOp) {
  auto &os = emitter.ostream();

  auto lhs = cmpOp.getLhs();
  auto rhs = cmpOp.getRhs();

  if (failed(emitter.emitAssignPrefix(*cmpOp.getOperation())))
    return failure();

  if (!emitter.hasValueInScope(lhs) || !emitter.hasValueInScope(rhs))
    return failure();

  os << emitter.getOrCreateName(lhs);

  switch (cmpOp.getPredicate()) {
  case arith::CmpFPredicate::OEQ:
    os << " == ";
    break;
  case arith::CmpFPredicate::UNE:
    os << " != ";
    break;
  case arith::CmpFPredicate::OGE:
    os << " >= ";
    break;
  case arith::CmpFPredicate::OGT:
    os << " > ";
    break;
  case arith::CmpFPredicate::OLE:
    os << " <= ";
    break;
  case arith::CmpFPredicate::OLT:
    os << " < ";
    break;
  }

  os << emitter.getOrCreateName(rhs);

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    arith::IndexCastOp castOp) {
  raw_ostream &os = emitter.ostream();
  Operation &op = *castOp.getOperation();

  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  os << "(";
  if (failed(emitter.emitType(op.getLoc(), op.getResult(0).getType())))
    return failure();
  os << ") ";
  os << emitter.getOrCreateName(castOp.getOperand());

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    arith::SelectOp selectOp) {
  auto &os = emitter.ostream();

  auto cond = selectOp.getCondition();
  auto trueValue = selectOp.getTrueValue();
  auto falseValue = selectOp.getFalseValue();

  if (!emitter.hasValueInScope(cond) || !emitter.hasValueInScope(trueValue) ||
      !emitter.hasValueInScope(falseValue))
    return failure();

  if (failed(emitter.emitAssignPrefix(*(selectOp.getOperation()))))
    return failure();

  os << "(" << emitter.getOrCreateName(cond) << ") ? ("
     << emitter.getOrCreateName(trueValue) << ") : ("
     << emitter.getOrCreateName(falseValue) << ")";
  return success();
}

// Check whether `result` is only used to be stored into another nram buffer,
// if so, replace it with the target nram buffer. Do this optimization will
// save a temp nram buffer and a nram2nram memcpy.
static bool reuseBuffer(CppEmitter &emitter, OpResult result) {
  auto vecType = dyn_cast<VectorType>(result.getType());
  if (!vecType)
    return false;
  
  // FIXME(wcao): Enable this may cause the warnings for cnas, because of
  // after loop unrolling and constant propagation, the offsets of memory
  // operands in some instructions will be out of bound.
  // To ensure the correctness, we just ignore above code right now.
  if (!result.getOwner()->getParentOfType<scf::ForOp>()) {
    auto nextOp = result.getOwner()->getNextNode();
    if (auto op = dyn_cast_or_null<npu::MovUBToUBWriteOp>(nextOp)) {
      if (op.getValueToStore() == result) {
        assert(!emitter.shouldDeclareVariablesAtTop());
        auto &os = emitter.ostream();

        if (failed(emitter.emitType(result.getLoc(), vecType.getElementType())))
          return false;
        
        os << "* " << emitter.getOrCreateName(result) << " = (";

        if (failed(emitter.emitType(result.getLoc(), vecType.getElementType())))
          return false;

        os << "*)" << emitter.getOrCreateName(op.getDstAddr()) << ";\n"; 
        op->erase(); // Make sure this op will not be emitted again.

        return true;
      }
    }
  }

  // Reuse nram buffers via loop iterations.
  if (result.hasOneUse()) {
    auto& opOperand = *result.use_begin();
    auto* userOp = opOperand.getOwner();
    if (isa<scf::YieldOp>(userOp) && isa<scf::ForOp>(userOp->getParentOp())) {
      auto forOp = userOp->getParentOfType<scf::ForOp>();
      auto varName = emitter.getOrCreateName(forOp.getResult(opOperand.getOperandNumber()));
      emitter.createValueName(result, varName);
      return true;
    }
  }

  return false;
}

static LogicalResult printLLVMLdStOp(CppEmitter &emitter, LLVM::LoadOp loadOp) {
  auto &os = emitter.ostream();
  auto loc = loadOp.getLoc();

  auto resultType = loadOp.getType();
  auto addr = loadOp.getAddr();

  if (!emitter.hasValueInScope(addr))
    return failure();

  if (auto vecType = dyn_cast<VectorType>(resultType)) {
    auto eltType = vecType.getElementType();
    auto result = loadOp->getResult(0);
    if (!emitter.shouldDeclareVariablesAtTop() &&
        !reuseBuffer(emitter, result)) {
      if (failed(emitter.emitVariableDeclaration(result, true)))
        return failure();
    }

    os << "__memcpy(" << emitter.getOrCreateName(result) << ", (";
    (void)emitter.emitType(loc, eltType);
    os << "*)" << emitter.getOrCreateName(addr) << ", "
       << vecType.getNumElements() * vecType.getElementTypeBitWidth() / 8
       << ", GDRAM2NRAM)";
  } else if (resultType.isInteger(32) && !loadOp.getVolatile_()) {
    // CUDA frequently accesses floating storage through packed integer
    // pointers. Preserve the representation without introducing a C++
    // strict-aliasing violation during cncc optimization.
    if (failed(emitter.emitAssignPrefix(*loadOp.getOperation())))
      return failure();
    auto name = emitter.getOrCreateName(loadOp.getResult());
    os << "0; __builtin_memcpy(&" << name << ", "
       << emitter.getOrCreateName(addr) << ", sizeof(" << name << "))";
  } else {
    if (failed(emitter.emitAssignPrefix(*loadOp.getOperation())))
      return failure();

    os << "*((";
    if (failed(emitter.emitType(loc, resultType)))
      return failure();

    os << "*) (" << emitter.getOrCreateName(addr) << "))";
  }
  return success();
}

static LogicalResult printMemRef(CppEmitter &emitter, Value addr,
                                 ValueRange indices) {
  auto &os = emitter.ostream();
  if (!emitter.hasValueInScope(addr))
    return failure();

  os << emitter.getOrCreateName(addr) << "[";

  if (indices.size() == 0) {
    os << "0";
  } else if (indices.size() == 1) {
    os << emitter.getOrCreateName(indices.front());
  } else {
    SmallVector<int64_t> strides;
    int64_t offset;

    if (failed(getStridesAndOffset(cast<MemRefType>(addr.getType()), strides,
                                   offset)))
      return failure();

    assert(strides.size() == indices.size());
    for (auto [index, stride] : llvm::zip(indices, strides)) {
      os << stride << "*" << emitter.getOrCreateName(index) << " + ";
    }
    os << " " << offset;
  }

  os << "]";
  return success();
}

static LogicalResult printOperation(CppEmitter &e, LLVM::ICmpOp op) {
  auto pred = op.getPredicate();
  if (pred != LLVM::ICmpPredicate::eq && pred != LLVM::ICmpPredicate::ne)
    return op.emitOpError("unsupported LLVM comparison");
  if (failed(e.emitAssignPrefix(*op.getOperation())))
    return failure();
  e.ostream() << e.getOrCreateName(op.getLhs())
              << (pred == LLVM::ICmpPredicate::eq ? " == " : " != ")
              << e.getOrCreateName(op.getRhs());
  return success();
}

static LogicalResult printOperation(CppEmitter &e, memref::AtomicRMWOp op) {
  auto type = op.getMemRefType();
  auto scalar = op.getValue().getType();
  bool fp = op.getKind() == arith::AtomicRMWKind::addf &&
            (scalar.isF16() || scalar.isBF16() || scalar.isF32());
  if ((!fp && (op.getKind() != arith::AtomicRMWKind::addi ||
               !scalar.isInteger(32))) || type.getRank() != 1 ||
      !type.getLayout().isIdentity() || type.getMemorySpaceAsInt() != 0)
    return op.emitOpError("expected a global int32 or floating-point atomic add");
  auto &os = e.ostream();
  if (failed(e.emitAssignPrefix(*op.getOperation())))
    return failure();
  auto name = e.getOrCreateName(op.getResult());
  // Task-private NRAM has no concurrent writers. BANG atomic add
  // requires a GDRAM destination and cannot operate on this pointer.
  Value base = op.getMemref();
  while (auto cast = base.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumOperands() != 1)
      break;
    base = cast->getOperand(0);
  }
  if (base.getDefiningOp<npu::AllocaOp>()) {
    auto ptr = e.getOrCreateName(op.getMemref());
    auto index = e.getOrCreateName(op.getIndices()[0]);
    if (fp) {
      os << ptr << "[" << index << "];\n" << ptr << "[" << index
         << "] += " << e.getOrCreateName(op.getValue());
      return success();
    }
    os << ptr << "[" << index << "];\n" << ptr << "[" << index
       << "] = (int32_t)((uint32_t)" << name << " + (uint32_t)"
       << e.getOrCreateName(op.getValue()) << ")";
    return success();
  }
  if (e.inLocalCacheFastPath &&
      e.localCachedBuffers.contains(op.getMemref())) {
    auto ptr = e.getOrCreateName(op.getMemref());
    auto index = e.getOrCreateName(op.getIndices()[0]);
    if (fp) {
      os << ptr << "[" << index << "];\n"
         << ptr << "[" << index << "] += " << e.getOrCreateName(op.getValue());
    } else {
      os << ptr << "[" << index << "];\n"
         << ptr << "[" << index << "] = (int32_t)((uint32_t)" << name
         << " + (uint32_t)" << e.getOrCreateName(op.getValue()) << ")";
    }
    if (op.use_empty()) os << "; (void)" << name;
    return success();
  }
  if (scalar.isF16()) {
    os << "(__half)(float)__cn_scalar_atomic_add_f16((half*)"
       << e.getOrCreateName(op.getMemref()) << " + "
       << e.getOrCreateName(op.getIndices()[0]) << ", (half)(float)"
       << e.getOrCreateName(op.getValue()) << ")";
    if (op.use_empty()) os << "; (void)" << name;
    return success();
  }
  os << "0;\n__nram__ ";
  if (failed(e.emitType(op.getLoc(), scalar))) return failure();
  os << " old_" << name << "[1];\n"
     << "__bang_atomic_add(old_" << name << ", " << e.getOrCreateName(op.getMemref())
     << " + " << e.getOrCreateName(op.getIndices()[0]) << ", "
     << e.getOrCreateName(op.getValue()) << ", 1);\n"
     << name << " = old_" << name << "[0]";
  if (op.use_empty()) os << "; (void)" << name;
  return success();
}

static LogicalResult printMemrefLdStOp(CppEmitter &emitter,
                                       memref::LoadOp loadOp) {
  auto &os = emitter.ostream();
  auto loc = loadOp.getLoc();

  auto resultType = loadOp.getType();
  auto addr = loadOp.getMemref();
  if (emitter.tileCopy == loadOp.getOperation()) {
    os << "__nram__ ";
    if (failed(emitter.emitType(loc, resultType)))
      return failure();
    os << " tileCopy[1024];\n__memcpy(tileCopy, " << emitter.getOrCreateName(addr)
       << ", lanes * sizeof(*tileCopy), GDRAM2NRAM)";
    return success();
  }
  if (failed(emitter.emitAssignPrefix(*loadOp.getOperation())))
    return failure();
  if (emitter.broadcastRead == loadOp.getOperation()) {
    os << "broadcast[" << emitter.getOrCreateName(loadOp.getIndices()[0])
       << " - firstGroup]";
    return success();
  }
  if (emitter.tileBuffers.contains(addr)) {
    os << "tile_" << emitter.getOrCreateName(addr) << "["
       << emitter.getOrCreateName(loadOp.getIndices()[0]) << " - tileBase]";
    return success();
  }
  if (failed(printMemRef(emitter, addr, loadOp.getIndices())))
    return failure();
  return success();
}

static LogicalResult printMemrefLdStOp(CppEmitter &emitter,
                                       memref::StoreOp storeOp) {
  auto &os = emitter.ostream();
  auto loc = storeOp.getLoc();
  auto value = storeOp.getValue();
  auto addr = storeOp.getMemRef();

  auto resultType = storeOp.getValue().getType();
  if (failed(emitter.emitAssignPrefix(*storeOp.getOperation())))
    return failure();
  if (emitter.tileCopy) {
    os << "__memcpy(" << emitter.getOrCreateName(addr) << " + "
       << emitter.getOrCreateName(storeOp.getIndices()[0])
       << ", tileCopy, lanes * sizeof(*tileCopy), NRAM2GDRAM)";
    return success();
  }
  if (emitter.tileBuffers.contains(addr))
    os << "tile_" << emitter.getOrCreateName(addr) << "["
       << emitter.getOrCreateName(storeOp.getIndices()[0]) << " - tileBase]";
  else if (failed(printMemRef(emitter, addr, storeOp.getIndices())))
    return failure();

  os << " = " << emitter.getOrCreateName(value);

  return success();
}

static LogicalResult printLLVMLdStOp(CppEmitter &emitter,
                                     LLVM::StoreOp storeOp) {
  auto &os = emitter.ostream();
  auto loc = storeOp.getLoc();

  auto value = storeOp.getValue();
  auto addr = storeOp.getAddr();

  if (auto vecType = dyn_cast<VectorType>(value.getType())) {
    auto eltType = vecType.getElementType();

    os << "__memcpy((";
    (void)emitter.emitType(loc, eltType);
    os << "*)" << emitter.getOrCreateName(addr) << ", "
       << emitter.getOrCreateName(value) << ", "
       << vecType.getNumElements() * vecType.getElementTypeBitWidth() / 8
       << ", NRAM2GDRAM)";
  } else if (value.getType().isInteger(32) && !storeOp.getVolatile_()) {
    auto name = emitter.getOrCreateName(value);
    os << "__builtin_memcpy(" << emitter.getOrCreateName(addr) << ", &"
       << name << ", sizeof(" << name << "))";
  } else {
    os << "*(";

    if (failed(emitter.emitType(loc, value.getType())))
      return failure();

    os << "*)(" << emitter.getOrCreateName(addr) << ")"
       << " = " << emitter.getOrCreateName(value);
  }

  return success();
}

// For example, the gep operation:
//   %4 = llvm.getelementptr %0[%3] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f32
//   ->
//   __gm__ float *%4 = (__gm__ float *)%0 + %3;
// Keep device diagnostics on the exceptional path. Inline literal printf
// formats because a CUDA module constant is not a BANG global pointer.
static LogicalResult printOperation(CppEmitter &e, LLVM::CallOp op) {
  if (op.getCallee() != "printf" || !op->use_empty() || !op->getNumOperands())
    return op.emitOpError("expected a device printf with unused result");
  auto gep = op->getOperand(0).getDefiningOp<LLVM::GEPOp>();
  if (!gep)
    return op.emitOpError("expected a literal format string");
  auto address = gep.getBase().getDefiningOp<LLVM::AddressOfOp>();
  if (!address)
    return op.emitOpError("expected a constant format address");
  auto global = SymbolTable::lookupNearestSymbolFrom<LLVM::GlobalOp>(
      address, address.getGlobalNameAttr());
  if (!global || !global.getConstant())
    return op.emitOpError("expected a constant format");
  auto text = dyn_cast_if_present<StringAttr>(global.getValueOrNull());
  if (!text || text.getValue().empty() || text.getValue().back() != 0)
    return op.emitOpError("expected a terminated string literal");
  auto &os = e.ostream();
  os << "printf(\"";
  os.write_escaped(text.getValue().drop_back());
  os << "\"";
  for (Value v : op->getOperands().drop_front())
    os << ", " << e.getOrCreateName(v);
  os << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &e, LLVM::AddressOfOp op) {
  for (auto *user : op->getUsers()) {
    auto gep = dyn_cast<LLVM::GEPOp>(user);
    if (!gep || !llvm::all_of(gep.getRawConstantIndices(),
                              [](int32_t i) { return i == 0; }))
      return op.emitOpError("expected a zero-offset format string");
    for (auto &use : gep->getUses())
      if (use.getOperandNumber() != 0 || !isa<LLVM::CallOp>(use.getOwner()))
        return op.emitOpError("unsupported literal use");
  }
  return success();
}

static LogicalResult printLLVMGEPOp(CppEmitter &emitter,
                                    LLVM::GEPOp llvmGEPOp) {
  raw_ostream &os = emitter.ostream();

  if (llvmGEPOp.getBase().getDefiningOp<LLVM::AddressOfOp>())
    return success();
  // The following is same as: emitter.emitAssignPrefix(*operation);
  auto resultType = llvmGEPOp.getRes().getType();
  // The result of GEPOp must be a pointer type.
  if (auto ptrType = resultType.dyn_cast<LLVM::LLVMPointerType>()) {
    if (ptrType.isOpaque()) {
      // Add element type to the ptrType.
      if (!(llvmGEPOp.getElemType())) {
        return emitError(llvmGEPOp.getLoc(),
                         "ICT_ERROR(): llvm.getElementPtr has no elemType!");
      }
      ptrType = LLVM::LLVMPointerType::get(llvmGEPOp.getContext(),
                                           *(llvmGEPOp.getElemType()),
                                           ptrType.getAddressSpace());
    }
    if (failed(emitter.emitType(llvmGEPOp.getLoc(), ptrType)))
      return failure();

    os << " " << emitter.getOrCreateName(llvmGEPOp.getRes()) << " = ";

    os << "(";
    if (failed(emitter.emitType(llvmGEPOp.getLoc(), ptrType)))
      return failure();
    os << ") ";

    LLVM_DEBUG(llvm::dbgs() << "\nICT_DEBUG(): " << llvmGEPOp << "\n");
    auto indices = llvmGEPOp.getRawConstantIndices();

    assert(llvmGEPOp.getElemType().has_value());

    unsigned offset = 0, dynamicIndex = 0;
    Type elemType =
        LLVM::LLVMArrayType::get(llvmGEPOp.getElemType().value(), 1);
    auto moduleOp = llvmGEPOp->getParentOfType<ModuleOp>();

    DataLayout dataLayout(moduleOp);

    os << "((int8_t*)" << emitter.getOrCreateName(llvmGEPOp.getBase());

    for (auto index : indices) {
      assert(elemType != nullptr);
      LLVM_DEBUG(llvm::dbgs() << "\tindex is " << index << "\n"
                              << "\telemType is " << elemType << "\n"
                              << "\toffset is " << offset << "\n");

      bool isDynamic = (index == LLVM::GEPOp::kDynamicIndex);

      if (auto structType = dyn_cast<LLVM::LLVMStructType>(elemType)) {
        auto elemTypes = structType.getBody();
        if (isDynamic || index < 0 || size_t(index) >= elemTypes.size())
          return llvmGEPOp.emitOpError("invalid struct member index");
        // GEP field offsets are relative to the start of this struct.
        // LLVM omits implicit padding from the field list.
        uint64_t fieldOffset = 0;
        for (int32_t j = 0; j <= index; ++j) {
          if (!structType.isPacked())
            fieldOffset = llvm::alignTo(
                fieldOffset, dataLayout.getTypeABIAlignment(elemTypes[j]));
          if (j < index)
            fieldOffset += dataLayout.getTypeSize(elemTypes[j]);
        }
        offset += fieldOffset;
        elemType = elemTypes[index];
      } else if (auto arrayType = dyn_cast<LLVM::LLVMArrayType>(elemType)) {
        elemType = arrayType.getElementType();
        if (isDynamic) {
          os << " + "
             << emitter.getOrCreateName(llvmGEPOp->getOperand(++dynamicIndex))
             << " * " << dataLayout.getTypeSize(elemType);
        } else {
          offset += (index * dataLayout.getTypeSize(elemType));
        }
      } else {
        return llvmGEPOp->emitOpError(
                   "ICT_ERROR(): Unsupport elemType for GEPOp: ")
               << elemType;
      }
    }

    if (offset > 0) {
      LLVM_DEBUG(llvm::dbgs() << "\toffset = " << offset << "\n");
      os << " + " << offset;
    }
    os << ")";

    return success();
  }
  return failure();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VMaxF32Op maxOp) {
  auto &os = emitter.ostream();
  auto result = maxOp->getResult(0);
  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  if (!emitter.hasValueInScope(maxOp.getLhs()) ||
      !emitter.hasValueInScope(maxOp.getRhs())) {
    return maxOp->emitOpError("ICT_ERROR(): operator was not defined!");
  }
  os << "__cn_vector_max_f32(";

  auto dstType = maxOp.getType();
  auto dstElemType = dstType.getElementType();
  // npu binary's addrsapce must be 6.
  auto dstPtrType = LLVM::LLVMPointerType::get(dstElemType, 6);

  auto numElems = maxOp.getNumElems();
  if (numElems % 8 != 0) {
    return maxOp->emitOpError(
        "ICT_ERROR(): npu vmax_f32 op's numElems is not multiple of 8!");
  }

  os << numElems << ", "
     << "(float *)" << emitter.getOrCreateName(maxOp.getRes()) << ", "
     << "(float *)" << emitter.getOrCreateName(maxOp.getLhs()) << ", "
     << "(float *)" << emitter.getOrCreateName(maxOp.getRhs()) << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VMinF32Op minOp) {
  auto &os = emitter.ostream();
  auto result = minOp->getResult(0);
  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  if (!emitter.hasValueInScope(minOp.getLhs()) ||
      !emitter.hasValueInScope(minOp.getRhs())) {
    return minOp->emitOpError("ICT_ERROR(): operator was not defined!");
  }
  os << "__cn_vector_min_f32(";

  auto dstType = minOp.getType();
  auto dstElemType = dstType.getElementType();
  // npu binary's addrsapce must be 6.
  auto dstPtrType = LLVM::LLVMPointerType::get(dstElemType, 6);

  auto numElems = minOp.getNumElems();
  if (numElems % 8 != 0) {
    return minOp->emitOpError(
        "ICT_ERROR(): npu vmin_f32 op's numElems is not multiple of 8!");
  }

  os << numElems << ", "
     << "(float *)" << emitter.getOrCreateName(minOp.getRes()) << ", "
     << "(float *)" << emitter.getOrCreateName(minOp.getLhs()) << ", "
     << "(float *)" << emitter.getOrCreateName(minOp.getRhs()) << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::MovUBToUBWriteOp movOp) {
  auto &os = emitter.ostream();
  auto vecTy = movOp.getValueToStore().getType();

  os << "__memcpy(" << emitter.getOrCreateName(movOp.getDstAddr()) << ", "
     << emitter.getOrCreateName(movOp.getValueToStore()) << ", "
     << vecTy.getNumElements() * vecTy.getElementTypeBitWidth() / 8
     << ", NRAM2NRAM)";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::MovUBToUBReadOp movOp) {
  auto &os = emitter.ostream();
  auto vecTy = movOp.getRes().getType();
  auto srcAddr = movOp.getSrcAddr();

  Operation::result_range results = movOp->getResults();

  assert(results.size() == 1);

  bool canFold = true;

  for (auto user : movOp->getUsers()) {
    if (user->getBlock() == movOp->getBlock()) {
      auto prevOp = user->getPrevNode();
      while (prevOp && !llvm::is_contained(srcAddr.getUsers(), prevOp)) {
        prevOp = prevOp->getPrevNode();
      }

      if (prevOp != movOp.getOperation()) {
        canFold = false;
        break;
      }
    }
  }

  if (canFold) {
    auto vecType = dyn_cast<VectorType>(results[0].getType());

    if (failed(emitter.emitType(movOp.getLoc(), vecType.getElementType())))
      return failure();
        
    os << "* " << emitter.getOrCreateName(results[0]) << " = (";

    if (failed(emitter.emitType(movOp.getLoc(), vecType.getElementType())))
      return failure();

    os << "*)" << emitter.getOrCreateName(movOp.getSrcAddr());
    return success();
  }

  
  if (!emitter.shouldDeclareVariablesAtTop()) {
    for (OpResult result : results) {
      if (failed(emitter.emitVariableDeclaration(result,
                                                 /*trailingSemicolon=*/true)))
        return failure();
    }
  }

  os << "__memcpy(" << emitter.getOrCreateName(movOp.getRes()) << ", "
     << emitter.getOrCreateName(movOp.getSrcAddr()) << ", "
     << vecTy.getNumElements() * vecTy.getElementTypeBitWidth() / 8
     << ", NRAM2NRAM)";
  return success();
}

// Process the npu.mov_out_to_ub operation:
//   %5 = "npu.mov_out_to_ub"(%4) <{numElems = 8 : i32}> : (!llvm.ptr<1>) ->
//   vector<8xf32>
//   ->
//   copy_gm_to_ubuf((__ubuf__ float *)i5, (__gm__ float *)i4, 0, 1, 1, 0, 0);
//      (copy 8 elements from i4 to i5)
// copy_gm_to_ubuf(dst, src, 0, nburst, burstlen, srcstride, dststride)
// I don't know the meaning of 1st immediate value, i.e. the '0'
//    burstlen: the number of chunks of 32Bytes(i.e. 256bits).
//    nburst, srcstride, dststride: default value is 1.
static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::MovOutToUBOp movOutToUBOp) {
  raw_ostream &os = emitter.ostream();
  Operation::result_range results = movOutToUBOp->getResults();
  if (!emitter.shouldDeclareVariablesAtTop() &&
      !reuseBuffer(emitter, results[0])) {
    for (OpResult result : results) {
      if (failed(emitter.emitVariableDeclaration(result,
                                                 /*trailingSemicolon=*/true)))
        return failure();
    }
  }

  os << "__memcpy("; // callee name

  auto movType = movOutToUBOp.getRes().getType(); // Res type is vector<Nxf32>
  // TODO: Here should modify emitType() to print VectorType, but it has no
  // addrspace info, so temporarily process it here.
  assert(isa<VectorType>(movType) &&
         "ICT_ERROR(): mov_out_to_ub's res type is not vector type!");
  auto vecType = movType.cast<VectorType>();

  auto elemType =
      vecType.getElementType(); // vector's element type, such as float

  os << emitter.getOrCreateName(movOutToUBOp.getRes()) << ", "
     << emitter.getOrCreateName(movOutToUBOp.getSrcAddr());

  if (vecType.getShape().size() != 1) {
    return emitError(movOutToUBOp.getLoc(),
                     "ICT_ERROR(): mov_out_to_ub's res type is not 1D vector!");
  }
  auto numElems = vecType.getShape()[0];
  // NPU should has no basic type which size > float(i.e. 4 bytes), so here mod
  // 8 is enough.
  if (numElems % 8 != 0) {
    return emitError(movOutToUBOp.getLoc(),
                     "ICT_ERROR(): mov_out_to_ub's res type's numElems is not "
                     "multiple of 8!");
  }

  auto burstLen = numElems * elemType.getIntOrFloatBitWidth() / 8;
  os << ", " << burstLen << ", GDRAM2NRAM)";

  return success();
}

// Process the npu.mov_ub_to_out operation:
// "npu.mov_ub_to_out"(%9, %8) <{numElems = 8 : i32}> : (!llvm.ptr<1>,
// vector<8xf32>) -> ()
// ->
// copy_ubuf_to_gm((__gm__ float *)i9, (__ubuf__ float *)i8, 0, 1, 1, 0, 0);
// The arguments of copy_ubuf_to_gm is the same as copy_gm_to_ubuf.
static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::MovUBToOutOp movUBToOUTOp) {
  raw_ostream &os = emitter.ostream();

  os << "__memcpy("; // callee name
  // get mov_ub_to_out's element type.
  auto movType =
      movUBToOUTOp.getValueToStore().getType(); // Res type is vector<Nxf32>
  assert(isa<VectorType>(movType) &&
         "ICT_ERROR(): mov_ub_to_out's res type is not vector type!");

  auto vecType = movType.cast<VectorType>();

  auto elemType =
      vecType.getElementType(); // vector's element type, such as float

  os << emitter.getOrCreateName(movUBToOUTOp.getDstAddr()) << ", "
     << emitter.getOrCreateName(movUBToOUTOp.getValueToStore());

  if (vecType.getShape().size() != 1) {
    return emitError(movUBToOUTOp.getLoc(),
                     "ICT_ERROR(): mov_ub_to_out's res type is not 1D vector!");
  }
  auto numElems = vecType.getShape()[0];
  // NPU should has no basic type which size > float(i.e. 4 bytes), so here mod
  // 8 is enough.
  if (numElems % 8 != 0) {
    return emitError(movUBToOUTOp.getLoc(),
                     "ICT_ERROR(): mov_ub_to_out's res type's numElems is not "
                     "multiple of 8!");
  }

  auto burstLen = numElems * elemType.getIntOrFloatBitWidth() / 8;

  os << ", " << burstLen << ", NRAM2GDRAM)";

  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::LoadF32Op loadOp) {
  auto &os = emitter.ostream();
  auto result = loadOp->getResult(0);
  if (failed(emitter.emitAssignPrefix(*loadOp.getOperation()))) {
    return failure();
  }

  if (!emitter.hasValueInScope(loadOp.getSrcVector())) {
    return loadOp->emitOpError("ICT_ERROR(): operator was not defined!");
  }

  os << emitter.getOrCreateName(loadOp.getSrcVector()) << "[0]";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::AtomicAddF32Op op) {
  auto &os = emitter.ostream();

  auto dstAddr = op.getDstAddr();
  auto valueToAdd = op.getValueToAdd();
  auto numElems = op.getNumElems();

  if (!emitter.hasValueInScope(dstAddr) ||
      !emitter.hasValueInScope(valueToAdd)) {
    return op->emitOpError("ICT_ERROR(): operator not defined!");
  }

  if (numElems % 8 != 0) {
    return op->emitOpError(
        "ICT_ERROR(): atomic_add's res type's numElems is not "
        "multiple of 8!");
  }

  os << "__bang_atomic_add(" << emitter.getOrCreateName(valueToAdd) << ", "
     << emitter.getOrCreateName(dstAddr) << ", "
     << emitter.getOrCreateName(valueToAdd) << ", " << numElems << ")";
  return success();
}

// Generic emitter for npu unary operations.
template <typename OpTy>
static LogicalResult printNPUUnaryOp(CppEmitter &emitter, OpTy npuUOp) {
  auto &os = emitter.ostream();
  auto result = npuUOp->getResult(0);
  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  if (!emitter.hasValueInScope(npuUOp->getOperand(0))) {
    return npuUOp->emitOpError("ICT_ERROR(): operator was not defined!");
  }

  auto intrinsic =
      llvm::StringSwitch<StringRef>(npuUOp->getName().stripDialect())
          .Case("vtanh_f32", "__bang_active_tanh")
          .Case("vexp_f32", "__bang_active_exp")
          .Case("vrecip_f32", "__bang_active_reciphp")
          .Case("vsigmoid_f32", "__bang_active_sigmoid")
          .Case("vsqrt_f32", "__bang_active_sqrthp")
          .Case("vrsqrt_f32", "__bang_active_rsqrthp")
          .Case("vabs_f32", "__bang_active_abs")
          .Case("vlog_f32", "__bang_active_loghp")
          .Case("vgelu_f32", "__bang_active_gelu")
          .Default("");                     // TODO

  if (intrinsic.empty())
    return npuUOp->emitOpError("ICT_ERROR(): unknown npu unary op!");

  os << intrinsic << "(";

  auto dstType = npuUOp.getType();
  auto dstElemType = dstType.getElementType();
  // npu binary's addrsapce must be 6.
  auto dstPtrType = LLVM::LLVMPointerType::get(dstElemType, 6);

  os << emitter.getOrCreateName(npuUOp.getRes()) << ", "
     << emitter.getOrCreateName(npuUOp->getOperand(0)) << ", ";

  auto numElems = npuUOp.getNumElems();
  if (numElems % 8 != 0) {
    return npuUOp->emitOpError(
        "ICT_ERROR(): npu binary op's numElems is not multiple of 8!");
  }

  os << numElems << ")";
  return success();
}

// Generic emitter for npu binary operations.
template <typename OpTy>
static LogicalResult printNPUBinOp(CppEmitter &emitter, OpTy npuBinOp) {
  auto &os = emitter.ostream();
  auto result = npuBinOp->getResult(0);

  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  if (!emitter.hasValueInScope(npuBinOp.getLhs()) ||
      !emitter.hasValueInScope(npuBinOp.getRhs())) {
    return npuBinOp->emitOpError("ICT_ERROR(): operator was not defined!");
  }

  auto intrinsic =
      llvm::StringSwitch<StringRef>(npuBinOp->getName().stripDialect())
          .Cases("vadd_f32", "vadd", "__bang_add")
          .Cases("vsub_f32", "vsub", "__bang_sub")
          .Cases("vmul_f32", "vmul", "__bang_mul")
          .Cases("vdiv_f32", "vdiv", "__bang_div")
          .Default("");

  if (intrinsic.empty())
    return npuBinOp->emitOpError("ICT_ERROR(): unknown binary op!");

  os << intrinsic;

  if (!isa<VectorType>(npuBinOp.getRhs().getType()))
    os << "_scalar";

  os << "(";

  auto dstType = npuBinOp.getType();
  auto dstElemType = dstType.getElementType();
  // npu binary's addrsapce must be 6.
  auto dstPtrType = LLVM::LLVMPointerType::get(dstElemType, 6);

  os << emitter.getOrCreateName(npuBinOp.getRes()) << ", "
     << emitter.getOrCreateName(npuBinOp.getLhs()) << ", "
     << emitter.getOrCreateName(npuBinOp.getRhs()) << ", ";

  auto numElems = npuBinOp.getNumElems();
  if (numElems % 8 != 0) {
    return npuBinOp->emitOpError(
        "ICT_ERROR(): npu binary op's numElems is not multiple of 8!");
  }

  os << numElems << ")";
  return success();
}

#define DEFINE_NPU_BINOP_EMITTER(OpTy)                                         \
  static LogicalResult printNPUOp(CppEmitter &emitter, npu::OpTy op) {         \
    return printNPUBinOp<>(emitter, op);                                       \
  }

DEFINE_NPU_BINOP_EMITTER(VAddF32Op)
DEFINE_NPU_BINOP_EMITTER(VSubF32Op)
DEFINE_NPU_BINOP_EMITTER(VMulF32Op)
// DEFINE_NPU_BINOP_EMITTER(VDivF32Op)

#undef DEFINE_NPU_BINOP_EMITTER

#define DEFINE_NPU_UNARYOP_EMITTER(OpTy)                                       \
  static LogicalResult printNPUOp(CppEmitter &emitter, OpTy op) {              \
    return printNPUUnaryOp<>(emitter, op);                                     \
  }

DEFINE_NPU_UNARYOP_EMITTER(npu::VExpF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VTanhF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VRecipF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VSigmoidF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VSqrtF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VRsqrtF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VAbsF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VLogF32Op)
DEFINE_NPU_UNARYOP_EMITTER(npu::VGeluF32Op)

#undef DEFINE_NPU_UNARYOP_EMITTER

static LogicalResult printNPUOp(CppEmitter &emitter, npu::MOVEVF32Op op) {
  auto &os = emitter.ostream();
  auto result = op->getResult(0);
  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  if (!emitter.hasValueInScope(op->getOperand(0))) {
    return op->emitOpError("ICT_ERROR(): operator was not defined!");
  }

  auto numElems = op.getNumElems();
  if (numElems % 8 != 0) {
    return op->emitOpError(
        "ICT_ERROR(): npu binary op's numElems is not multiple of 8!");
  }

  os << "__bang_write_value(" << emitter.getOrCreateName(result) << ", "
     << numElems << ", " << emitter.getOrCreateName(op->getOperand(0)) << ")";

  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::BlockIdOp blockId) {
  auto &os = emitter.ostream();

  if (failed(emitter.emitAssignPrefix(*blockId.getOperation())))
    return failure();

  if ((emitter.persistentX || emitter.fuseX) && blockId.getDimension() == "X")
    os << "logicalX";
  else if (emitter.dotAxis == blockId.getDimension())
    os << "(int64_t)taskId" << emitter.dotAxis << " * dotGroup + dotLane";
  else if (emitter.partitionedStage && blockId.getDimension() == "Y")
    os << "taskIdY / laneGroups";
  else if (emitter.groupY && blockId.getDimension() == "Y")
    os << "logicalY";
  else
    os << "taskId" << blockId.getDimension();
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::BlockNumOp blockNum) {
  auto &os = emitter.ostream();

  if (failed(emitter.emitAssignPrefix(*blockNum.getOperation())))
    return failure();

  if (emitter.persistentX && blockNum.getDimension() == "X") {
    os << "blocksX";
    return success();
  }
  os << "taskDim" << blockNum.getDimension();
  if (emitter.fuseX && blockNum.getDimension() == "X")
    os << " * rowsX";
  if (emitter.dotAxis == blockNum.getDimension())
    os << " * dotGroup";
  if (emitter.partitionedStage && blockNum.getDimension() == "Y")
    os << " / laneGroups";
  if (emitter.groupY && blockNum.getDimension() == "Y")
    os << " * rowsY";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::AllocaOp allocaOp) {
  auto &os = emitter.ostream();

  if (allocaOp->use_empty())
    os << "// ";

  os << "__nram__ int8_t " << emitter.getOrCreateName(allocaOp) << "["
     << allocaOp.getNumElems() << "]";

  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::TransposeOp transOp) {
  auto &os = emitter.ostream();
  auto result = transOp->getResult(0);

  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  os << "__bang_transpose(" << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(transOp.getInput()) << ", "
     << transOp.getNumRows() << ", " << transOp.getNumCols() << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::ReshapeFilterOp reshapeOp) {
  auto &os = emitter.ostream();
  auto result = reshapeOp->getResult(0);

  auto input = reshapeOp.getInput();
  auto transOp = input.getDefiningOp<npu::TransposeOp>();
  assert(transOp != nullptr && "Input of reshape_filter is not a transpose!");

  // Try to reuse the buffer of the input vector of transpose op.
  // TODO(wcao): Implement a static memory planner to do memory reuse!!
  input = transOp.getInput();
  if (llvm::range_size(input.getUsers()) == 1) {
    emitter.createValueName(result, emitter.getOrCreateName(input));
  } else if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  os << "__bang_reshape_filter(" << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(reshapeOp.getInput()) << ", "
     << reshapeOp.getBatch() << ", " << reshapeOp.getChannels() << ", "
     << reshapeOp.getHeight() << ", " << reshapeOp.getWidth() << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::MlpOp mlpOp) {
  auto &os = emitter.ostream();
  auto result = mlpOp->getResult(0);

  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  auto filter = mlpOp.getFilter();
  auto filterType = cast<VectorType>(filter.getType());

  // Declare a wram buffer with the same size of the filter vector,
  // and copy the filter data from npu to wram.
  os << "__wram__ ";
  if (failed(emitter.emitType(mlpOp.getLoc(), filterType.getElementType())))
    return failure();

  os << " " << emitter.getOrCreateName(filter) << "_wram["
     << filterType.getNumElements() << "];\n";

  os << "__memcpy(" << emitter.getOrCreateName(filter) << "_wram, "
     << emitter.getOrCreateName(filter) << ", "
     << filterType.getNumElements() *
            filterType.getElementType().getIntOrFloatBitWidth() / 8
     << ", NRAM2WRAM);\n";

  // Invoke the __bang_mlp intrisinc function.
  os << "__bang_mlp(" << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(mlpOp.getInput()) << ", "
     << emitter.getOrCreateName(filter) << "_wram, " << mlpOp.getNumRows()
     << ", " << mlpOp.getNumCols() << ")";

  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VReduceF32Op op) {
  auto &os = emitter.ostream();
  if (failed(emitter.emitAssignPrefix(*op.getOperation())))
    return failure();

  os << "__cn_vector_reduce_" << op.getKind() << "_f32(" << op.getNumElems()
     << ", (float*)" << emitter.getOrCreateName(op.getInput()) << ")";
  return success();
}


// Emit the BANG C float32 integral intrinsic.
//
// For prefix sum, BANG requires a 16x16 float lower-triangular matrix
// in a 4096-byte WRAM region. The matrix is a hardware implementation
// detail of this NPU op and is materialized locally by the backend.
//
// Layout:
//   row 0 : 1 0 0 ... 0
//   row 1 : 1 1 0 ... 0
//   ...
//   row 15: 1 1 1 ... 1
//
// The remaining elements of the 4096-byte kernel buffer are zero.
static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::VIntegralF32Op op) {
  auto &os = emitter.ostream();

  auto result = op->getResult(0);
  auto input = op.getInput();

  if (!emitter.hasValueInScope(input)) {
    return op->emitOpError(
        "ICT_ERROR(): integral input was not defined!");
  }

  auto inputType = dyn_cast<VectorType>(input.getType());
  auto resultType = dyn_cast<VectorType>(result.getType());

  if (!inputType || !resultType) {
    return op->emitOpError(
        "ICT_ERROR(): integral input and result must be vectors!");
  }

  if (!inputType.getElementType().isF32() ||
      !resultType.getElementType().isF32()) {
    return op->emitOpError(
        "ICT_ERROR(): integral currently supports float32 only!");
  }

  if (inputType.getRank() != 1 || resultType.getRank() != 1) {
    return op->emitOpError(
        "ICT_ERROR(): integral currently supports 1D vectors only!");
  }

  auto numElems = op.getNumElems();

  // BANG float integral requires size * sizeof(float) to be 64-byte aligned.
  if (numElems <= 0 || numElems % 16 != 0) {
    return op->emitOpError(
        "ICT_ERROR(): integral float32 numElems must be "
        "a positive multiple of 16!");
  }

  if (numElems * sizeof(float) > 65472) {
    return op->emitOpError(
        "ICT_ERROR(): integral input exceeds BANG size limit!");
  }

  if (inputType.getNumElements() != numElems ||
      resultType.getNumElements() != numElems) {
    return op->emitOpError(
        "ICT_ERROR(): integral vector size does not match numElems!");
  }

  // __bang_integral forbids dst/src overlap.
  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  auto resultName = emitter.getOrCreateName(result);

  std::string kernelNram =
      "__integral_kernel_nram_" + resultName.str();
  std::string kernelWram =
      "__integral_kernel_wram_" + resultName.str();

  // BANG requires exactly 4096 bytes of kernel storage.
  os << "__nram__ float " << kernelNram << "[1024];\n";
  os << "__wram__ float " << kernelWram << "[1024];\n";

  // Initialize the whole kernel buffer to zero.
  os << "__bang_write_value(" << kernelNram
     << ", 1024, (float)0.0f);\n";

  // Materialize the 16x16 lower-triangular matrix.
  //
  // Every row begins at a 64-byte boundary because:
  //   16 floats * 4 bytes = 64 bytes.
  for (int row = 0; row < 16; ++row) {
    os << "__bang_write_value(" << kernelNram
       << " + " << row * 16
       << ", " << row + 1
       << ", (float)1.0f);\n";
  }

  os << "__memcpy("
     << kernelWram << ", "
     << kernelNram
     << ", 4096, NRAM2WRAM);\n";

  os << "__bang_integral("
     << resultName << ", "
     << emitter.getOrCreateName(input) << ", "
     << kernelWram << ", "
     << numElems << ")";

  return success();
}


// Emit reverse cumulative sum using the already-supported BANG integral:
//
//   prefix[i] = sum(input[0:i])
//   total     = prefix[numElems - 1]
//   result[i] = total - prefix[i] + input[i]
//
// This intentionally keeps VIntegralF32Op unchanged so the already-validated
// forward cumsum path is unaffected.
static LogicalResult printNPUOp(
    CppEmitter &emitter,
    npu::VReverseIntegralF32Op op) {
  auto &os = emitter.ostream();

  auto result = op->getResult(0);
  auto input = op.getInput();

  if (!emitter.hasValueInScope(input)) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral input was not defined!");
  }

  auto inputType = dyn_cast<VectorType>(input.getType());
  auto resultType = dyn_cast<VectorType>(result.getType());

  if (!inputType || !resultType) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral input and result must be vectors!");
  }

  if (!inputType.getElementType().isF32() ||
      !resultType.getElementType().isF32()) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral currently supports float32 only!");
  }

  if (inputType.getRank() != 1 ||
      resultType.getRank() != 1) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral currently supports 1D vectors only!");
  }

  auto numElems = op.getNumElems();

  if (numElems <= 0 || numElems % 16 != 0) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral float32 numElems must be "
        "a positive multiple of 16!");
  }

  if (numElems * sizeof(float) > 65472) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral input exceeds BANG size limit!");
  }

  if (inputType.getNumElements() != numElems ||
      resultType.getNumElements() != numElems) {
    return op->emitOpError(
        "ICT_ERROR(): reverse integral vector size does not match numElems!");
  }

  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  auto resultName = emitter.getOrCreateName(result);
  auto inputName = emitter.getOrCreateName(input);

  std::string prefixName =
      "__reverse_integral_prefix_" + resultName.str();

  std::string totalVecName =
      "__reverse_integral_total_vec_" + resultName.str();

  std::string tempName =
      "__reverse_integral_temp_" + resultName.str();

  std::string kernelNram =
      "__reverse_integral_kernel_nram_" + resultName.str();

  std::string kernelWram =
      "__reverse_integral_kernel_wram_" + resultName.str();

  os << "__nram__ float "
     << prefixName << "[" << numElems << "];\n";

  os << "__nram__ float "
     << totalVecName << "[" << numElems << "];\n";

  os << "__nram__ float "
     << tempName << "[" << numElems << "];\n";

  os << "__nram__ float "
     << kernelNram << "[1024];\n";

  os << "__wram__ float "
     << kernelWram << "[1024];\n";

  // Same valid 16x16 lower-triangular kernel used by VIntegralF32Op.
  os << "__bang_write_value("
     << kernelNram
     << ", 1024, (float)0.0f);\n";

  for (int row = 0; row < 16; ++row) {
    os << "__bang_write_value("
       << kernelNram
       << " + " << row * 16
       << ", " << row + 1
       << ", (float)1.0f);\n";
  }

  os << "__memcpy("
     << kernelWram << ", "
     << kernelNram
     << ", 4096, NRAM2WRAM);\n";

  // Inclusive forward prefix sum.
  os << "__bang_integral("
     << prefixName << ", "
     << inputName << ", "
     << kernelWram << ", "
     << numElems << ");\n";

  // Broadcast the final prefix value (= total sum).
  //
  // __bang_write_value accepts a runtime float scalar value.
  os << "__bang_write_value("
     << totalVecName << ", "
     << numElems << ", "
     << prefixName << "[" << (numElems - 1) << "]);\n";

  // temp = total - prefix
  os << "__bang_sub("
     << tempName << ", "
     << totalVecName << ", "
     << prefixName << ", "
     << numElems << ");\n";

  // result = temp + input
  os << "__bang_add("
     << resultName << ", "
     << tempName << ", "
     << inputName << ", "
     << numElems << ")";

  return success();
}


// Emit a fixed-length float32 inclusive prefix product.
//
// The scalar cumulative-product recurrence has a loop-carried dependency,
// so it cannot be converted directly into one vector multiply.
//
// Instead, perform a seven-stage Hillis-Steele parallel scan in NRAM:
//
//   offset = 1, 2, 4, 8, 16, 32, 64
//
// At each stage:
//
//   snapshot = result
//   result[i] = snapshot[i] * snapshot[i - offset]
//
// for i >= offset. Elements below offset remain unchanged.
//
// All arithmetic is performed with the native BANG __bang_mul primitive.
static LogicalResult printNPUOp(
    CppEmitter &emitter,
    npu::VCumprodF32Op op) {
  auto &os = emitter.ostream();

  auto result = op->getResult(0);
  auto input = op.getInput();

  if (!emitter.hasValueInScope(input)) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod input was not defined!");
  }

  auto inputType =
      dyn_cast<VectorType>(input.getType());

  auto resultType =
      dyn_cast<VectorType>(result.getType());

  if (!inputType || !resultType) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod input and result must be vectors!");
  }

  if (!inputType.getElementType().isF32() ||
      !resultType.getElementType().isF32()) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod currently supports float32 only!");
  }

  if (inputType.getRank() != 1 ||
      resultType.getRank() != 1) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod currently supports 1D vectors only!");
  }

  auto numElems = op.getNumElems();

  if (numElems != 128) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod currently supports exactly 128 elements!");
  }

  if (inputType.getNumElements() != numElems ||
      resultType.getNumElements() != numElems) {
    return op->emitOpError(
        "ICT_ERROR(): cumprod vector size does not match numElems!");
  }

  if (!emitter.shouldDeclareVariablesAtTop()) {
    if (failed(
            emitter.emitVariableDeclaration(
                result,
                true)))
      return failure();
  }

  auto resultName =
      emitter.getOrCreateName(result);

  auto inputName =
      emitter.getOrCreateName(input);

  std::string tempName =
      "__cumprod_scan_tmp_" +
      resultName.str();

  os << "__nram__ float "
     << tempName
     << "[128];\n";

  // Initial scan state.
  os << "__memcpy("
     << resultName << ", "
     << inputName
     << ", 128 * sizeof(float), NRAM2NRAM);\n";

  const int offsets[] = {
      1, 2, 4, 8, 16, 32, 64
  };

  for (int stage = 0; stage < 7; ++stage) {
    int offset = offsets[stage];
    int count = 128 - offset;

    // Snapshot the previous scan stage because every element in this
    // stage must read values from the same previous stage.
    os << "__memcpy("
       << tempName << ", "
       << resultName
       << ", 128 * sizeof(float), NRAM2NRAM);\n";

    os << "__bang_mul("
       << resultName << " + " << offset << ", "
       << tempName << " + " << offset << ", "
       << tempName << ", "
       << count << ")";

    if (stage != 6)
      os << ";\n";
  }

  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VFusionF32Op op) {
  auto &os = emitter.ostream();
  auto result = op->getResult(0);

  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  os << "__bang_fusion(" << op.getKind() << ", "
     << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(op.getSrc0()) << ", "
     << emitter.getOrCreateName(op.getSrc1()) << ", "
     << emitter.getOrCreateName(op.getSrc2()) << ", " << op.getNumSrcElems();

  if (op.getNumSegElems().has_value()) {
    os << ", " << op.getNumSegElems().value();
  }

  os << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter,
                                npu::VCmpF32Op cmpOp) {
  auto &os = emitter.ostream();
  auto result = cmpOp->getResult(0);

  if (!emitter.shouldDeclareVariablesAtTop() && !reuseBuffer(emitter, result)){
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
  }

  os << "__bang_" << cmpOp.getPredicate() << "("
     << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(cmpOp.getLhs()) << ", "
     << emitter.getOrCreateName(cmpOp.getRhs()) << ", "
     << cmpOp.getNumElems() << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VFilterF32Op op) {
  auto &os = emitter.ostream();
  auto result = op->getResult(0);
  auto lhs = op.getLhs();
  auto rhs = op.getRhs();

  if (lhs.hasOneUse()) {
    emitter.createValueName(result, emitter.getOrCreateName(lhs));
  } else {
    if (!emitter.shouldDeclareVariablesAtTop()) {
      if (failed(emitter.emitVariableDeclaration(result, true)))
        return failure();
    }
    os << "__memcpy(" << emitter.getOrCreateName(result) << ", "
       << emitter.getOrCreateName(lhs) << ", "
       << op.getNumElems() << " * sizeof(float), NRAM2NRAM);\n";
  }

  os << "__bang_filter(" << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(rhs) << ", "
     << emitter.getOrCreateName(op.getIndex()) << ", "
     << op.getNumElems() << ")";
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::VCmpFilterF32Op op) {
  auto &os = emitter.ostream();
  auto result = op->getResult(0);
  auto lhs = op.getLhs();
  auto rhs = op.getRhs();

  auto varName = emitter.getOrCreateName(result);
  auto numElems = op.getNumElems();

  // NOTE:The result `__bang_fcmpfilter` is composed of two parts.
  // The first part is the number of selected elements in <src0>,
  // whose data type is unsigned int, and the second part is the selected elements.
  // So we defined a nram arrary with one extra element to hold the first part.
  os << "__nram__ float __" << varName << "[" << 1+numElems << "];\n"
     << "float * " << varName << " = &__" << varName << "[1];\n";

  os << "__bang_fcmpfilter(CMP_" << op.getMode().upper() << ", __" 
     << emitter.getOrCreateName(result) << ", "
     << emitter.getOrCreateName(lhs) << ", "
     << emitter.getOrCreateName(rhs) << ", "
     << op.getNumElems() << ")";
  return success();
}

static LogicalResult printBinaryOperation(CppEmitter &emitter,
                                          Operation *operation,
                                          StringRef binaryOperator) {
  raw_ostream &os = emitter.ostream();

  if (failed(emitter.emitAssignPrefix(*operation)))
    return failure();
  os << emitter.getOrCreateName(operation->getOperand(0));
  os << " " << binaryOperator;
  os << " " << emitter.getOrCreateName(operation->getOperand(1));

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::AddOp addOp) {
  Operation *operation = addOp.getOperation();

  return printBinaryOperation(emitter, operation, "+");
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::DivOp divOp) {
  Operation *operation = divOp.getOperation();

  return printBinaryOperation(emitter, operation, "/");
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::MulOp mulOp) {
  Operation *operation = mulOp.getOperation();

  return printBinaryOperation(emitter, operation, "*");
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::RemOp remOp) {
  Operation *operation = remOp.getOperation();

  return printBinaryOperation(emitter, operation, "%");
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::SubOp subOp) {
  Operation *operation = subOp.getOperation();

  return printBinaryOperation(emitter, operation, "-");
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::CmpOp cmpOp) {
  Operation *operation = cmpOp.getOperation();

  StringRef binaryOperator;

  switch (cmpOp.getPredicate()) {
  case emitc::CmpPredicate::eq:
    binaryOperator = "==";
    break;
  case emitc::CmpPredicate::ne:
    binaryOperator = "!=";
    break;
  case emitc::CmpPredicate::lt:
    binaryOperator = "<";
    break;
  case emitc::CmpPredicate::le:
    binaryOperator = "<=";
    break;
  case emitc::CmpPredicate::gt:
    binaryOperator = ">";
    break;
  case emitc::CmpPredicate::ge:
    binaryOperator = ">=";
    break;
  case emitc::CmpPredicate::three_way:
    binaryOperator = "<=>";
    break;
  }

  return printBinaryOperation(emitter, operation, binaryOperator);
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    cf::BranchOp branchOp) {
  raw_ostream &os = emitter.ostream();
  Block &successor = *branchOp.getSuccessor();

  for (auto pair :
       llvm::zip(branchOp.getOperands(), successor.getArguments())) {
    Value &operand = std::get<0>(pair);
    BlockArgument &argument = std::get<1>(pair);
    os << emitter.getOrCreateName(argument) << " = "
       << emitter.getOrCreateName(operand) << ";\n";
  }

  os << "goto ";
  if (!(emitter.hasBlockLabel(successor)))
    return branchOp.emitOpError("unable to find label for successor block");
  os << emitter.getOrCreateName(successor);
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    cf::CondBranchOp condBranchOp) {
  raw_indented_ostream &os = emitter.ostream();
  Block &trueSuccessor = *condBranchOp.getTrueDest();
  Block &falseSuccessor = *condBranchOp.getFalseDest();

  os << "if (" << emitter.getOrCreateName(condBranchOp.getCondition())
     << ") {\n";

  os.indent();

  // If condition is true.
  for (auto pair : llvm::zip(condBranchOp.getTrueOperands(),
                             trueSuccessor.getArguments())) {
    Value &operand = std::get<0>(pair);
    BlockArgument &argument = std::get<1>(pair);
    os << emitter.getOrCreateName(argument) << " = "
       << emitter.getOrCreateName(operand) << ";\n";
  }

  os << "goto ";
  if (!(emitter.hasBlockLabel(trueSuccessor))) {
    return condBranchOp.emitOpError("unable to find label for successor block");
  }
  os << emitter.getOrCreateName(trueSuccessor) << ";\n";
  os.unindent() << "} else {\n";
  os.indent();
  // If condition is false.
  for (auto pair : llvm::zip(condBranchOp.getFalseOperands(),
                             falseSuccessor.getArguments())) {
    Value &operand = std::get<0>(pair);
    BlockArgument &argument = std::get<1>(pair);
    os << emitter.getOrCreateName(argument) << " = "
       << emitter.getOrCreateName(operand) << ";\n";
  }

  os << "goto ";
  if (!(emitter.hasBlockLabel(falseSuccessor))) {
    return condBranchOp.emitOpError()
           << "unable to find label for successor block";
  }
  os << emitter.getOrCreateName(falseSuccessor) << ";\n";
  os.unindent() << "}";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, func::CallOp callOp) {
  if (failed(emitter.emitAssignPrefix(*callOp.getOperation())))
    return failure();

  raw_ostream &os = emitter.ostream();
  StringRef callee = callOp.getCallee();
  if (callee == "__nvvm_bar_warp_sync" && callOp.getNumOperands() == 1) {
    const char *block = std::getenv("POLYGEIST_GPU_KERNEL_BLOCK_SIZE");
    if (block && StringRef(block) == "1") {
      os << "(void)" << emitter.getOrCreateName(callOp.getOperand(0));
      return success();
    }
  }
  if (callee == "__nv_exp2f" && callOp.getNumOperands() == 1) {
    os << "__cn_scalar_exp2_f32(" << emitter.getOrCreateName(callOp.getOperand(0))
       << ")";
    return success();
  }
  if (callee == "__nv_byte_perm" && callOp.getNumOperands() == 3) {
    // __byte_perm uses three selector bits per output byte, unlike the
    // sign-replicating variant of the PTX prmt instruction.
    auto low = emitter.getOrCreateName(callOp.getOperand(0));
    auto high = emitter.getOrCreateName(callOp.getOperand(1));
    auto perm = emitter.getOrCreateName(callOp.getOperand(2));
    for (unsigned i = 0; i < 4; ++i) {
      if (i) os << " | ";
      os << "((uint32_t)((((uint64_t)(uint32_t)" << high
         << " << 32 | (uint32_t)" << low << ") >> (8 * ((" << perm
         << " >> " << 4 * i << ") & 7))) & 255u) << " << 8 * i << ")";
    }
    return success();
  }
  if (callee == "__nv_ffs" && callOp.getNumOperands() == 1) {
    // cncc cannot select the LLVM cttz instruction. Isolate the low bit
    // using unsigned arithmetic and count leading zeros instead.
    auto x = emitter.getOrCreateName(callOp.getOperand(0));
    os << "(" << x << " ? 32 - __cn_scalar_clz_u32((uint32_t)" << x
       << " & (0u - (uint32_t)" << x << ")) : 0)";
    return success();
  }
  if (callee == "__nvvm_ldg_f" && callOp.getNumOperands() == 1) {
    os << "*(" << emitter.getOrCreateName(callOp.getOperand(0)) << ")";
    return success();
  }
  if ((callee == "__nvvm_ldg_ui4" || callee == "__nvvm_ldg_f4") &&
      callOp.getNumOperands() == 2 && callOp.getNumResults() == 0) {
    os << "__builtin_memcpy(" << emitter.getOrCreateName(callOp.getOperand(1))
       << ", " << emitter.getOrCreateName(callOp.getOperand(0)) << ", 16)";
    return success();
  }
  // A one-thread block has only lane zero. Every defined shuffle
  // result comes from that lane (including out-of-range up/down).
  // Never apply this to a serialized multi-lane CUDA block.
  if (callee.starts_with("__nvvm_shfl_sync_") &&
      callOp.getNumOperands() == 4 &&
      callOp.getResult(0).getType() == callOp.getOperand(1).getType()) {
    const char *block = std::getenv("POLYGEIST_GPU_KERNEL_BLOCK_SIZE");
    if (block && StringRef(block) == "1") {
      os << "(";
      for (unsigned i : {0u, 2u, 3u})
        os << "(void)" << emitter.getOrCreateName(callOp.getOperand(i)) << ", ";
      os << emitter.getOrCreateName(callOp.getOperand(1)) << ")";
      return success();
    }
  }
  if (callee == "__nv_cvt_float_to_fp8" && callOp.getNumOperands() == 3) {
    // Round the binary32 significand directly, including the extra shift
    // for FP8 subnormals. Avoid double rounding through a half.
    auto result = emitter.getOrCreateName(callOp.getResult(0));
    os << "0;\n{\n  uint32_t bits = __builtin_bit_cast(uint32_t, "
       << emitter.getOrCreateName(callOp.getOperand(0)) << ");\n"
       << "  bool sat = " << emitter.getOrCreateName(callOp.getOperand(1))
       << " != 0;\n  bool e5 = " << emitter.getOrCreateName(callOp.getOperand(2))
       << R"( != 0;
  unsigned sign = (bits >> 24) & 128;
  unsigned mag = bits & 0x7fffffff;
  unsigned mant = mag & 0x7fffff;
  int precision = e5 ? 2 : 3;
  int exponent = int(mag >> 23) - 127 + (e5 ? 15 : 7);
  unsigned maxval = e5 ? 123 : 126;
  unsigned value = 0;
  if (mag > 0x7f800000) {
    sign = 0;
    value = 127;
  } else if (exponent >= -precision) {
    int shift = 23 - precision;
    if (exponent <= 0) {
      shift += 1 - exponent;
      mant |= 0x800000;
      exponent = 0;
    }
    unsigned halfway = 1u << (shift - 1);
    unsigned tail = mant & (2 * halfway - 1);
    value = (unsigned(exponent) << precision) + (mant >> shift);
    if (tail > halfway || (tail == halfway && (value & 1))) ++value;
    if (value > maxval) value = sat ? maxval : maxval + 1;
  }
  )" << result << " = (int8_t)(sign | value);\n}";
    return success();
  }
  if (callee == "__nvvm_atom_cas_gen_i" && callOp.getNumOperands() == 3) {
    auto result = emitter.getOrCreateName(callOp.getResult(0));
    os << "0;\n__nram__ int32_t old_" << result << "[1];\n"
       << "__bang_atomic_cas(old_" << result << ", ";
    if (failed(emitter.emitOperands(*callOp.getOperation())))
      return failure();
    os << ");\n" << result << " = old_" << result << "[0]";
    return success();
  }
  if ((callee == "__nv_int_as_float" || callee == "__nv_float_as_int" ||
       callee == "__nv_float_as_uint") &&
      callOp.getNumOperands() == 1) {
    os << "__builtin_bit_cast("
       << (callee == "__nv_int_as_float" ? "float" : "int32_t") << ", "
       << emitter.getOrCreateName(callOp.getOperand(0)) << ")";
    return success();
  }
  if (callee == "__nv_fmaf")
    callee = "__cn_scalar_fma_f32";
  if (callee == "__nv_floorf")
    callee = "__cn_scalar_floor_f32";
  if ((callee == "__nv_fadd_rn" || callee == "__nv_fmul_rn") &&
      callOp.getNumOperands() == 2) {
    os << emitter.getOrCreateName(callOp.getOperand(0))
       << (callee == "__nv_fadd_rn" ? " + " : " * ")
       << emitter.getOrCreateName(callOp.getOperand(1));
    return success();
  }
  if (callee == "__nv_frcp_rn" && callOp.getNumOperands() == 1) {
    os << "1.0f / " << emitter.getOrCreateName(callOp.getOperand(0));
    return success();
  }
  if (callee == "__nv_finitef")
    callee = "__builtin_isfinite";
  else if (callee == "__nv_log1pf")
    callee = "__cn_scalar_log1p_f32";
  os << callee << "(";
  if (failed(emitter.emitOperands(*callOp.getOperation())))
    return failure();
  os << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::CallOp callOp) {
  raw_ostream &os = emitter.ostream();
  Operation &op = *callOp.getOperation();

  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  os << callOp.getCallee();

  auto emitArgs = [&](Attribute attr) -> LogicalResult {
    if (auto t = dyn_cast<IntegerAttr>(attr)) {
      // Index attributes are treated specially as operand index.
      if (t.getType().isIndex()) {
        int64_t idx = t.getInt();
        if ((idx < 0) || (idx >= op.getNumOperands()))
          return op.emitOpError("invalid operand index");
        if (!emitter.hasValueInScope(op.getOperand(idx)))
          return op.emitOpError("operand ")
                 << idx << "'s value not defined in scope";
        os << emitter.getOrCreateName(op.getOperand(idx));
        return success();
      }
    }
    if (failed(emitter.emitAttribute(op.getLoc(), attr)))
      return failure();

    return success();
  };

  if (callOp.getTemplateArgs()) {
    os << "<";
    if (failed(
            interleaveCommaWithError(*callOp.getTemplateArgs(), os, emitArgs)))
      return failure();
    os << ">";
  }

  os << "(";

  LogicalResult emittedArgs =
      callOp.getArgs()
          ? interleaveCommaWithError(*callOp.getArgs(), os, emitArgs)
          : emitter.emitOperands(op);
  if (failed(emittedArgs))
    return failure();
  os << ")";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    emitc::ApplyOp applyOp) {
  raw_ostream &os = emitter.ostream();
  Operation &op = *applyOp.getOperation();

  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  os << applyOp.getApplicableOperator();
  os << emitter.getOrCreateName(applyOp.getOperand());

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::CastOp castOp) {
  raw_ostream &os = emitter.ostream();
  Operation &op = *castOp.getOperation();

  if (failed(emitter.emitAssignPrefix(op)))
    return failure();
  os << "(";
  if (failed(emitter.emitType(op.getLoc(), op.getResult(0).getType())))
    return failure();
  os << ") ";
  if (op.hasAttr("cvmcc.unsigned_source")) {
    auto bits = castOp.getOperand().getType().getIntOrFloatBitWidth();
    if (bits > 1)
      os << "(uint" << bits << "_t)";
  }
  os << emitter.getOrCreateName(castOp.getOperand());

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    emitc::IncludeOp includeOp) {
  raw_ostream &os = emitter.ostream();

  os << "#include ";
  if (includeOp.getIsStandardInclude())
    os << "<" << includeOp.getInclude() << ">";
  else
    os << "\"" << includeOp.getInclude() << "\"";

  return success();
}

// Recognize a masked, sequential FP32 reduction over rows. Vectorize across
// independent columns, keeping the original predicate and row order. The
// caller opts in for kernels with disjoint input and output buffers.
namespace {
struct ColumnReduction {
  scf::ForOp rows;
  emitc::IfOp mask;
  memref::LoadOp load;
  memref::StoreOp store;
  Value stride, outputBase;

  bool match(scf::ForOp cols) {
    if (!cols->use_empty() || !cols.getInductionVar().getType().isIndex() ||
        !matchPattern(cols.getStep(), m_One()))
      return false;
    bool valid = true;
    cols.walk([&](Operation *op) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (loop != cols) {
          valid &= !rows && loop->getBlock() == cols.getBody();
          rows = loop;
        }
      } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
        valid &= cols.isDefinedOutsideOfLoop(read.getMemref());
        if (isa<FloatType>(read.getType())) {
          valid &= !load;
          load = read;
        }
      } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
        valid &= !store;
        store = write;
      } else if (auto assign = dyn_cast<emitc::AssignOp>(op)) {
        // Never discard a write to a variable visible outside the row.
        auto owner = op->getParentOfType<scf::ForOp>();
        valid &=
            owner != cols && !owner.isDefinedOutsideOfLoop(assign.getVar());
      } else if (!isa<emitc::IfOp, emitc::VariableOp, emitc::YieldOp,
                      scf::YieldOp, emitc::CastOp, emitc::AddOp,
                      arith::IndexCastOp, arith::AddIOp, arith::MulIOp,
                      arith::CmpIOp, arith::AndIOp, arith::XOrIOp,
                      arith::ExtFOp, arith::TruncFOp>(op))
        valid = false;
    });
    if (!valid || !rows || !load || !store ||
        store->getBlock() != cols.getBody() ||
        !rows.getInductionVar().getType().isIndex() ||
        !cols.isDefinedOutsideOfLoop(rows.getStep()) ||
        !cols.isDefinedOutsideOfLoop(rows.getLowerBound()) ||
        !cols.isDefinedOutsideOfLoop(rows.getUpperBound()) ||
        !load.getMemRefType().getLayout().isIdentity() ||
        !store.getMemRefType().getLayout().isIdentity() ||
        load.getIndices().size() != 1 || store.getIndices().size() != 1 ||
        load.getMemref() == store.getMemRef() ||
        llvm::any_of(store.getMemRef().getUsers(),
                     [&](Operation *user) {
                       return user != store && cols->isAncestor(user);
                     }) ||
        !cols.isDefinedOutsideOfLoop(store.getMemRef()))
      return false;

    Type ty = load.getType();
    if (!(ty.isF32() || ty.isF16() || ty.isBF16()) ||
        store.getValue().getType() != ty)
      return false;
    Value result = store.getValue();
    if (!ty.isF32()) {
      auto trunc = result.getDefiningOp<arith::TruncFOp>();
      if (!trunc)
        return false;
      result = trunc.getIn();
    }
    auto sum = dyn_cast<OpResult>(result);
    if (!sum || sum.getOwner() != rows || !sum.getType().isF32())
      return false;
    unsigned n = sum.getResultNumber();
    if (!matchPattern(rows.getInitArgs()[n], m_AnyZeroFloat()))
      return false;
    Value acc = rows.getRegionIterArgs()[n];
    Value next = rows.getBody()->getTerminator()->getOperand(n);
    mask = dyn_cast<emitc::IfOp>(load->getParentOp());
    if (!mask || mask->getBlock() != rows.getBody() ||
        mask.getElseRegion().empty() ||
        !next.getDefiningOp<emitc::VariableOp>())
      return false;
    // Both arms must define the reduction, and nothing else may observe
    // intermediate sums.
    auto update = [&](Region &region) -> Value {
      for (auto assign : region.getOps<emitc::AssignOp>())
        if (assign.getVar() == next)
          return assign.getValue();
      return {};
    };
    Value added = update(mask.getThenRegion());
    if (!added || update(mask.getElseRegion()) != acc ||
        llvm::range_size(next.getUses()) != 3 ||
        llvm::range_size(acc.getUses()) != 2)
      return false;
    auto add = added.getDefiningOp<emitc::AddOp>();
    if (!add || add->getOperand(0) != acc)
      return false;
    Value input = add->getOperand(1);
    if (auto ext = input.getDefiningOp<arith::ExtFOp>())
      input = ext.getIn();
    if (input != load.getResult() ||
        load->getBlock() != &mask.getThenRegion().front())
      return false;

    auto dst = store.getIndices()[0].getDefiningOp<arith::AddIOp>();
    auto src = load.getIndices()[0].getDefiningOp<arith::AddIOp>();
    if (!dst || !src || !cols.isDefinedOutsideOfLoop(dst.getRhs()))
      return false;
    outputBase = dst.getRhs();
    Value col = dst.getLhs();
    if (col != cols.getInductionVar()) {
      auto mul = col.getDefiningOp<arith::MulIOp>();
      if (!mul || mul.getLhs() != cols.getInductionVar())
        return false;
      Value scale = mul.getRhs();
      while (scale.getDefiningOp() &&
             isa<arith::IndexCastOp, emitc::CastOp>(scale.getDefiningOp()))
        scale = scale.getDefiningOp()->getOperand(0);
      if (!matchPattern(scale, m_One()))
        return false;
    }
    auto offset = src.getRhs().getDefiningOp<arith::MulIOp>();
    if (!offset || offset.getLhs() != col ||
        !cols.isDefinedOutsideOfLoop(offset.getRhs()))
      return false;
    stride = offset.getRhs();

    // No extra row result may feed the output or address calculation.
    for (auto result : rows.getResults())
      if (result != sum && !llvm::all_of(result.getUsers(), [](Operation *op) {
            return isa<scf::YieldOp>(op);
          }))
        return false;

    // Reject column-dependent predicates, metadata reads and row bases.
    // Extra integer iter_args produced by lowering continue are dead copies:
    // their values may only flow to other dead copies or the loop yield.
    llvm::DenseSet<Value> varying;
    SmallVector<Value> work{cols.getInductionVar()};
    llvm::append_range(work, cols.getRegionIterArgs());
    llvm::append_range(work, rows.getRegionIterArgs());
    work.push_back(load.getResult());
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!varying.insert(v).second)
        continue;
      for (Operation *user : v.getUsers()) {
        if (user == load || user == store || isa<scf::YieldOp>(user))
          continue;
        if (auto assign = dyn_cast<emitc::AssignOp>(user)) {
          work.push_back(assign.getVar());
          continue;
        }
        if (user == rows && v != rows.getUpperBound() &&
            v != rows.getLowerBound() && v != rows.getStep())
          continue;
        if (!isa<arith::IndexCastOp, arith::MulIOp, arith::AddIOp,
                 arith::ExtFOp, emitc::AddOp>(user))
          return false;
        work.push_back(user->getResult(0));
      }
    }
    return !varying.contains(src.getLhs());
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp cols) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    Type ty = load.getType();
    StringRef data = ty.isF16() ? "half" : "__bang_bfloat16";
    os << "if (" << name(stride) << " == 1) {\n";
    os.indent();
    os << "constexpr size_t tile = 4096;\n"
       << "__nram__ float sums[tile], values[tile];\n";
    if (!ty.isF32())
      os << "__nram__ " << data << " packed[tile];\n";
    // Batch adjacent active rows into a single DMA. The runtime address
    // test also covers sparse masks, padded layouts and partial tiles.
    os << "__nram__ " << (ty.isF32() ? "float" : data)
       << " batch[8 * tile];\n";
    auto beginLoop = [&](scf::ForOp loop, StringRef step) {
      auto iv = name(loop.getInductionVar());
      os << "for (size_t " << iv << " = " << name(loop.getLowerBound()) << "; "
         << iv << " < " << name(loop.getUpperBound()) << "; " << iv
         << " += " << step << ") {\n";
      os.indent();
      for (Value arg : loop.getRegionIterArgs())
        e.createValueName(arg, "0");
    };
    beginLoop(cols, "tile");
    auto col = name(cols.getInductionVar());
    os << "size_t left = " << name(cols.getUpperBound()) << " - " << col
       << ";\n"
       << "size_t count = left < tile ? left : tile;\n"
       << "size_t width = (count + 63) / 64 * 64;\n"
       << "__bang_write_value(sums, width, 0.0f);\n";
    // Emit the original routing logic, but omit dead address calculations
    // and scalar carry variables. Keep nested branches intact.
    llvm::DenseSet<Value> needed{mask->getOperand(0), load.getIndices()[0]};
    auto collect = [&](Operation *end) {
      for (auto *op = end->getPrevNode(); op; op = op->getPrevNode()) {
        if (op->getNumResults() && !needed.contains(op->getResult(0)))
          continue;
        op->walk([&](Operation *child) {
          for (Value operand : child->getOperands())
            needed.insert(operand);
        });
      }
    };
    collect(load);
    collect(mask);
    collect(rows);
    auto prefix = [&](Operation *end) {
      for (Operation &op : *end->getBlock()) {
        if (&op == end)
          break;
        if (op.getNumResults() && !needed.contains(op.getResult(0)))
          continue;
        if (failed(e.emitOperation(op, true)))
          return failure();
      }
      return success();
    };
    if (failed(prefix(rows)))
      return failure();
    os << "size_t first = 0, pending = 0;\n";
    os << "auto flush = [&]() {\n";
    os.indent();
    {
      os << "if (pending) {\n";
      os.indent();
      os << "__memcpy(batch, " << name(load.getMemref())
         << " + first, pending * count * sizeof(batch[0]), GDRAM2NRAM);\n"
         << "for (size_t r = 0; r < pending; ++r) {\n";
      os.indent();
      if (!ty.isF32())
        os << (ty.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
           << "(values, batch + r * count, width);\n";
      os << "__bang_add(sums, sums, "
         << (ty.isF32() ? "batch + r * count" : "values") << ", width);\n";
      os.unindent() << "}\n";
      os << "pending = 0;\n";
      os.unindent() << "}\n";
    }
    os.unindent() << "};\n";
    beginLoop(rows, name(rows.getStep()));
    if (failed(prefix(mask)))
      return failure();
    os << "if (" << name(mask->getOperand(0)) << ") {\n";
    os.indent();
    if (failed(prefix(load)))
      return failure();
    StringRef buf = ty.isF32() ? "values" : "packed";
    os << "size_t address = " << name(load.getIndices()[0]) << ";\n"
       << "if (pending == 8 || width != count || "
          "address != first + pending * count) {\n";
    os.indent();
    os << "flush();\n";
    os.unindent() << "}\n";
    os << "if (!pending) first = address;\n++pending;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
    os << "flush();\n";
    if (!ty.isF32())
      os << (ty.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
         << "(packed, sums, width);\n";
    os << "__memcpy(" << name(store.getMemRef()) << " + " << name(outputBase)
       << " + " << col << ", " << (ty.isF32() ? "sums" : "packed")
       << ", count * sizeof(" << buf << "[0]), NRAM2GDRAM);\n";
    os.unindent() << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};
// High-precision vectorized FP32 exp(src) -> dst (~1.5e-7 max relative error
// over [-88, 88]), using 3 scratch FP32 NRAM buffers (t0, t1, t2) and 1 int32
// NRAM buffer (ki) of width `w`. `dst` may alias `src`.
static void emitBangVecExpF32(raw_indented_ostream &os, StringRef dst,
                              StringRef src, StringRef t0, StringRef t1,
                              StringRef t2, StringRef ki, StringRef w) {
  os << "{\n";
  os.indent();
  os << "__bang_maximum_scalar(" << t0 << ", " << src << ", -87.33654475f, "
     << w << ");\n"
     << "__bang_minimum_scalar(" << t0 << ", " << t0 << ", 88.37626266f, "
     << w << ");\n"
     << "__bang_mul_scalar(" << t1 << ", " << t0
     << ", 1.4426950408889634f, " << w << ");\n"
     << "__bang_float2int32_rn(" << ki << ", " << t1 << ", " << w << ", 0);\n"
     << "__bang_int322float(" << t1 << ", " << ki << ", " << w << ", 0);\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 0.693145751953125f, "
     << w << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1
     << ", 1.428606765330187e-6f, " << w << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << t1 << ", " << t0 << ", 0.0013888889f, " << w
     << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.008333334f, " << w
     << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.041666668f, " << w
     << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.16666667f, " << w
     << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.5f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << w << ");\n"
     << "__bang_add_scalar(" << ki << ", " << ki << ", 127, " << w << ");\n"
     << "__bang_mul_scalar(" << ki << ", " << ki << ", 8388608, " << w
     << ");\n"
     << "__bang_mul(" << dst << ", " << t1 << ", (float*)" << ki << ", " << w
     << ");\n";
  os.unindent() << "}\n";
}

// High-precision vectorized FP32 log1p(y) for y in [0, 1] (~1e-7 relative err).
static void emitBangVecLog1p01F32(raw_indented_ostream &os, StringRef dst,
                                  StringRef y, StringRef t0, StringRef t1,
                                  StringRef t2, StringRef w) {
  os << "{\n";
  os.indent();
  os << "__bang_add_scalar(" << t0 << ", " << y << ", 2.0f, " << w << ");\n"
     << "__bang_div(" << t0 << ", " << y << ", " << t0 << ", " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t0 << ", " << t0 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 0.090909091f, " << w
     << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.111111111f, " << w
     << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.142857143f, " << w
     << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.2f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.333333333f, " << w
     << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 1.0f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t0 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << dst << ", " << t2 << ", 2.0f, " << w << ");\n";
  os.unindent() << "}\n";
}

// Vectorize straight-line floating point maps and FP32 sums. This requires
// independent lanes, and for reductions permission to reassociate additions.
// A conversion on either side of the arithmetic stays at the storage boundary.
struct FloatTile {
  llvm::DenseMap<Value, Value> offsets;
  llvm::DenseSet<Value> arrays;
  memref::StoreOp output;
  Value summand, last, exclusiveEnd;
  arith::CmpFOp maximum;
  Block *body = nullptr;
  memref::StoreOp fill;
  bool constFill = false;

  // Fuse a single-use reciprocal(1 + exp(-x)) chain only inside
  // opt-in floating point tiles. Scalar lowering retains CUDA intrinsics.
  llvm::DenseSet<Operation *> fused;
  llvm::DenseMap<Operation *, Value> sigmoid;
  bool matchSigmoid(emitc::CallOp neg) {
    auto next = [&](Operation *op) -> Operation * {
      if (!op || op->getNumResults() != 1 || !op->getResult(0).hasOneUse() ||
          !op->getResult(0).getType().isF32())
        return nullptr;
      auto *user = *op->getResult(0).getUsers().begin();
      return user->getBlock() == body ? user : nullptr;
    };
    if (neg.getCallee() != "-" || neg->getNumOperands() != 1 ||
        !arrays.contains(neg->getOperand(0)))
      return false;
    auto exp = dyn_cast_or_null<emitc::CallOp>(next(neg));
    if (!exp || exp.getCallee() != "__cn_scalar_exp_f32" ||
        exp->getNumOperands() != 1)
      return false;
    auto add = dyn_cast_or_null<func::CallOp>(next(exp));
    if (!add || add.getCallee() != "__nv_fadd_rn" ||
        add.getNumOperands() != 2 ||
        !(matchPattern(add.getOperand(0), m_OneFloat()) ||
          matchPattern(add.getOperand(1), m_OneFloat())))
      return false;
    auto inv = dyn_cast_or_null<func::CallOp>(next(add));
    if (!inv || inv.getCallee() != "__nv_frcp_rn" ||
        inv.getNumOperands() != 1 || inv.getNumResults() != 1 ||
        !inv.getResult(0).getType().isF32())
      return false;
    fused.insert(neg);
    fused.insert(exp);
    fused.insert(add);
    sigmoid[inv] = neg->getOperand(0);
    return true;
  }

  // A prefix mask expressed as signed(last - iv) >= 0 may guard the
  // loads. Copy just the active prefix, then fill inactive output lanes.
  bool matchPrefix(scf::ForOp loop, emitc::IfOp branch) {
    if (loop.getNumResults() || body->getOperations().size() != 4 ||
        branch.getElseRegion().empty())
      return false;
    auto cmp = branch->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp->getBlock() != body)
      return false;
    if (cmp.getPredicate() == arith::CmpIPredicate::ult) {
      // size_t prefixes may remain in their original form, iv < end.
      auto cast = cmp.getLhs().getDefiningOp<arith::IndexCastOp>();
      if (!cast || cast.getIn() != loop.getInductionVar() ||
          !cast.getType().isInteger(64) || cast->getBlock() != body ||
          !loop.isDefinedOutsideOfLoop(cmp.getRhs()))
        return false;
      exclusiveEnd = cmp.getRhs();
    } else {
      if (cmp.getPredicate() != arith::CmpIPredicate::sge ||
          !matchPattern(cmp.getRhs(), m_Zero()))
        return false;
      auto sub = cmp.getLhs().getDefiningOp<arith::SubIOp>();
      if (!sub || sub.getRhs() != loop.getInductionVar() ||
          !loop.isDefinedOutsideOfLoop(sub.getLhs()) || sub->getBlock() != body)
        return false;
      last = sub.getLhs();
    }
    Block &other = branch.getElseRegion().front();
    if (other.getOperations().size() != 3 || !isa<arith::AddIOp>(other.front()))
      return false;
    fill = dyn_cast<memref::StoreOp>(other.getTerminator()->getPrevNode());
    if (!fill || !loop.isDefinedOutsideOfLoop(fill.getValue()))
      return false;
    body = &branch.getThenRegion().front();
    return true;
  }
  emitc::IfOp select;
  SmallVector<Value, 2> sources;

  // Version a tail-guarded CUDA lane loop when uniform layout flags
  // select the linear index. Keep the original loop for all other layouts.
  Value base, limit, origin;
  SmallVector<std::pair<Value, bool>> predicates;
  SmallVector<Operation *> setup;
  llvm::DenseSet<Operation *> skip;
  llvm::DenseSet<Value> linear;
  bool matchLanes(scf::ForOp loop) {
    APInt n;
    if (loop.getNumResults() ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) ||
        n.getSExtValue() < 2 || n.getSExtValue() > 4096)
      return false;
    auto outside = [&](Value v) { return loop.isDefinedOutsideOfLoop(v); };
    emitc::IfOp guard;
    memref::StoreOp init;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (guard)
        return false;
      if (auto branch = dyn_cast<emitc::IfOp>(op))
        guard = branch;
      else if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (init || !outside(store.getValue()) || !outside(store.getMemRef()) ||
            store.getIndices().size() != 1 ||
            !matchPattern(store.getIndices()[0], m_Zero()) ||
            !isa<LLVM::LLVMStructType>(store.getValue().getType()))
          return false;
        init = store;
        setup.push_back(&op);
      } else if (!isa<arith::IndexCastOp, emitc::CastOp, arith::AddIOp,
                      arith::CmpIOp>(op))
        return false;
    }
    if (!guard || !guard.getElseRegion().empty())
      return false;
    auto cmp = guard->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        !outside(cmp.getRhs()) || !cmp.getLhs().getType().isInteger(64))
      return false;
    limit = cmp.getRhs();
    Value index = cmp.getLhs();
    auto widen = [](Value v) {
      auto cast = v.getDefiningOp<emitc::CastOp>();
      if (cast && cast->hasAttr("cvmcc.unsigned_source") &&
          cast->getOperand(0).getType().isInteger(32) &&
          v.getType().isInteger(64))
        return cast->getOperand(0);
      return v;
    };
    auto sum = widen(index).getDefiningOp<arith::AddIOp>();
    if (!sum || !outside(sum.getLhs()))
      return false;
    auto lane = widen(sum.getRhs()).getDefiningOp<arith::IndexCastOp>();
    if (!lane || lane.getIn() != loop.getInductionVar() ||
        !lane.getType().isInteger(32))
      return false;
    base = sum.getLhs();
    body = &guard.getThenRegion().front();
    llvm::DenseSet<Value> vars;
    Value addr = index, field, flag, test;
    for (Operation &op : body->without_terminator()) {
      if (auto var = dyn_cast<emitc::VariableOp>(op)) {
        if (!var.getType().isInteger(64))
          return false;
        vars.insert(var);
      } else if (auto branch = dyn_cast<emitc::IfOp>(op)) {
        Value pred = branch->getOperand(0);
        if ((!outside(pred) && pred != test) || branch.getElseRegion().empty())
          return false;
        auto direct = [&](Region &r) {
          llvm::DenseSet<Value> found;
          for (Operation &a : r.front().without_terminator()) {
            auto assign = dyn_cast<emitc::AssignOp>(a);
            if (!assign || assign.getValue() != addr ||
                !vars.contains(assign.getVar()) ||
                !found.insert(assign.getVar()).second)
              return false;
          }
          return !found.empty() && found.size() == vars.size();
        };
        bool positive = direct(branch.getThenRegion());
        if (!positive && !direct(branch.getElseRegion()))
          return false;
        predicates.emplace_back(pred, positive);
        linear.insert(vars.begin(), vars.end());
        vars.clear();
      } else if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (origin || !predicates.empty() || add.getRhs() != index ||
            !outside(add.getLhs()))
          return false;
        origin = add.getLhs();
        addr = add;
      } else if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
        if (!init || field || gep->getNumOperands() != 1 ||
            !outside(gep.getBase()))
          return false;
        Value ptr = gep.getBase();
        while (ptr != init.getMemRef()) {
          auto cast = ptr.getDefiningOp<UnrealizedConversionCastOp>();
          if (!cast || cast->getNumOperands() != 1)
            return false;
          ptr = cast->getOperand(0);
        }
        if (ptr != init.getMemRef())
          return false;
        field = gep.getResult();
        setup.push_back(&op);
      } else if (auto load = dyn_cast<LLVM::LoadOp>(op)) {
        if (!field || flag || load.getAddr() != field || load.getVolatile_())
          return false;
        flag = load.getResult();
        setup.push_back(&op);
      } else if (auto check = dyn_cast<arith::CmpIOp>(op)) {
        if (!flag || test || check.getLhs() != flag || !outside(check.getRhs()))
          return false;
        test = check;
        setup.push_back(&op);
      } else if (isa<arith::IndexCastOp>(op)) {
        if (!linear.contains(op.getOperand(0)))
          return false;
      } else
        continue;
      skip.insert(&op);
    }
    return vars.empty() && !predicates.empty() && (!init || test);
  }

  // Independent affine maps can have several outputs and interleaved
  // fields. Preserve the storage type of each transfer. All loads must
  // precede the first store, including when input and output alias.
  struct Access {
    SmallVector<Value, 2> bias;
    Value step;
  };
  llvm::DenseMap<Value, Access> accesses;
  SmallVector<memref::StoreOp, 2> stores;
  bool affineMap = false;

  static bool isUnit(Value scalar) {
    while (auto *cast = scalar.getDefiningOp()) {
      if (!isa<emitc::CastOp, arith::IndexCastOp, arith::ExtUIOp>(cast) ||
          !cast->getOperand(0).getType().isIntOrIndex())
        break;
      scalar = cast->getOperand(0);
    }
    return matchPattern(scalar, m_One());
  }

  static bool local(Value buffer) {
    return cast<MemRefType>(buffer.getType()).getMemorySpaceAsInt() == 5;
  }

  // The target index ABI is 64-bit. Never discard a narrowing cast.
  static bool indexIdentity(Operation *op) {
    return isa_and_nonnull<arith::IndexCastOp>(op) &&
           (op->getOperand(0).getType().isInteger(64) ||
            op->getResult(0).getType().isInteger(64));
  }

  bool matchAccess(scf::ForOp loop, Value index) {
    Access a;
    Value pos = index;
    bool scaled = false;
    while (Operation *op = pos.getDefiningOp()) {
      if (indexIdentity(op)) {
        pos = op->getOperand(0);
        continue;
      }
      if (!isa<arith::AddIOp, arith::MulIOp>(op))
        break;
      Value next = op->getOperand(0), term = op->getOperand(1);
      if (!loop.isDefinedOutsideOfLoop(term))
        std::swap(next, term);
      if (!loop.isDefinedOutsideOfLoop(term))
        return false;
      if (isa<arith::AddIOp>(op)) {
        if (scaled)
          return false;
        a.bias.push_back(term);
      } else if (!isUnit(term)) {
        if (scaled)
          return false;
        scaled = true;
        a.step = term;
      }
      pos = next;
    }
    // CUDA grid-stride lowering can retain (iv / step) * step.
    if (auto div = pos.getDefiningOp<arith::DivUIOp>()) {
      if (!isUnit(div.getRhs()))
        return false;
      pos = div.getLhs();
    }
    if (pos != loop.getInductionVar())
      return false;
    accesses[index] = a;
    return true;
  }

  bool match(scf::ForOp loop, bool lanes = false) {
    if (loop.getNumResults() > 1 ||
        !loop.getInductionVar().getType().isIndex() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !isUnit(loop.getStep()))
      return false;
    Value iv = loop.getInductionVar();
    const char *affine = std::getenv("CUDA2BANG_VECTORIZE_AFFINE");
    affineMap = !lanes && affine && StringRef(affine) == "1";
    auto contiguous = [&](Value mem, ValueRange pos) {
      auto type = cast<MemRefType>(mem.getType());
      Type t = type.getElementType();
      if (!loop.isDefinedOutsideOfLoop(mem) || pos.size() != 1 ||
          !(t.isF16() || t.isBF16() || t.isF32()) ||
          !type.getLayout().isIdentity())
        return false;
      if (lanes) {
        auto cast = pos[0].getDefiningOp<arith::IndexCastOp>();
        return cast && linear.contains(cast.getIn());
      }
      if (affineMap)
        return matchAccess(loop, pos[0]) &&
               (!local(mem) || !accesses[pos[0]].step);
      auto stripIv = [](Value v) {
        while (Operation *op = v.getDefiningOp()) {
          if (!isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                   arith::ExtUIOp>(op) ||
              !op->getOperand(0).getType().isIntOrIndex())
            break;
          v = op->getOperand(0);
        }
        return v;
      };
      Value p = pos[0];
      if (auto ic = p.getDefiningOp<arith::IndexCastOp>())
        if (ic.getIn().getType().isInteger(64))
          p = ic.getIn();
      if (stripIv(p) == iv)
        return true;
      auto add = p.getDefiningOp<arith::AddIOp>();
      if (!add)
        return false;
      Value lhs = add.getLhs(), rhs = add.getRhs();
      if (stripIv(lhs) == iv && loop.isDefinedOutsideOfLoop(rhs)) {
        offsets[pos[0]] = rhs;
        return true;
      }
      if (stripIv(rhs) == iv && loop.isDefinedOutsideOfLoop(lhs)) {
        offsets[pos[0]] = lhs;
        return true;
      }
      return false;
    };
    if (lanes)
      return matchLanes(loop) && matchBody(loop, contiguous);
    body = loop.getBody();
    if (auto branch = dyn_cast_if_present<emitc::IfOp>(
            body->getTerminator()->getPrevNode()))
      if (!matchPrefix(loop, branch))
        return false;
    return matchBody(loop, contiguous);
  }

  template <typename Check> bool matchBody(scf::ForOp loop, Check contiguous) {
    Value iv = loop.getInductionVar();
    Operation *reduce = nullptr;
    if (loop.getNumResults()) {
      Value yielded = body->getTerminator()->getOperand(0);
      Value arg = loop.getRegionIterArgs()[0];
      if (auto add = yielded.getDefiningOp<emitc::AddOp>()) {
        if (add->getBlock() != body || !yielded.getType().isF32() ||
            add->getOperand(0) != arg || !arg.hasOneUse())
          return false;
        reduce = add;
        summand = add->getOperand(1);
      } else if (auto pick = yielded.getDefiningOp<arith::SelectOp>()) {
        maximum = pick.getCondition().getDefiningOp<arith::CmpFOp>();
        if (!maximum || maximum->getBlock() != body ||
            maximum.getPredicate() != arith::CmpFPredicate::OGT ||
            maximum.getLhs() != pick.getTrueValue() ||
            maximum.getRhs() != arg || pick.getFalseValue() != arg ||
            !pick.getTrueValue().getDefiningOp<memref::LoadOp>())
          return false;
        reduce = pick;
        summand = pick.getTrueValue();
      } else
        return false;
    }
    unsigned buffers = 0;
    for (Operation &op : body->without_terminator()) {
      if (skip.contains(&op))
        continue;
      if (output && (!affineMap || isa<memref::LoadOp, emitc::VariableOp>(op)))
        return false;
      // Hoist a uniform choice of two buffers out of the lane loop.
      if (auto var = dyn_cast<emitc::VariableOp>(op)) {
        if (select)
          return false;
        select = dyn_cast_if_present<emitc::IfOp>(op.getNextNode());
        if (!select || !loop.isDefinedOutsideOfLoop(select->getOperand(0)))
          return false;
        for (Region &arm : select->getRegions()) {
          if (!llvm::hasSingleElement(arm) ||
              arm.front().getOperations().size() != 3)
            return false;
          auto read = dyn_cast<memref::LoadOp>(arm.front().front());
          auto set = dyn_cast<emitc::AssignOp>(
              *arm.front().getTerminator()->getPrevNode());
          if (!read || !set || set.getVar() != var.getResult() ||
              set.getValue() != read.getResult() ||
              !contiguous(read.getMemref(), read.getIndices()) ||
              read.getIndices()[0] != iv)
            return false;
          sources.push_back(read.getMemref());
        }
        if (sources.size() != 2)
          return false;
        ++buffers;
      } else if (&op == select.getOperation()) {
        continue;
      } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
        if (!contiguous(read.getMemref(), read.getIndices()) ||
            (!maximum && !read.getType().isF32() &&
             !(!affineMap && !fill && read->hasOneUse() &&
               isa<memref::StoreOp>(*read->getUsers().begin())) &&
             !llvm::all_of(read->getUsers(),
                           [](Operation *u) { return isa<arith::ExtFOp>(u); })))
          return false;
        ++buffers;
      } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
        if (!reduce && !affineMap && !fill && !select && !base &&
            stores.empty() && arrays.empty() &&
            loop.isDefinedOutsideOfLoop(write.getValue()) &&
            contiguous(write.getMemRef(), write.getIndices())) {
          constFill = true;
          stores.push_back(write);
          output = write;
          continue;
        }
        if (reduce || !contiguous(write.getMemRef(), write.getIndices()) ||
            !arrays.contains(write.getValue()) ||
            (!write.getValue().getType().isF32() &&
             !(!affineMap && !fill &&
               write.getValue().getDefiningOp<memref::LoadOp>()) &&
             !write.getValue().getDefiningOp<arith::TruncFOp>()))
          return false;
        if (fill && (fill.getMemRef() != write.getMemRef() ||
                     !contiguous(fill.getMemRef(), fill.getIndices()) ||
                     offsets.lookup(fill.getIndices()[0]) !=
                         offsets.lookup(write.getIndices()[0])))
          return false;
        if (affineMap) {
          Value stride = accesses[write.getIndices()[0]].step;
          APInt n;
          if (stride && !loop->hasAttr("cvmcc.descriptor_map") &&
              (!matchPattern(stride, m_ConstantInt(&n)) ||
                         n.getSExtValue() != 2))
            return false;
        }
        stores.push_back(write);
        output = write;
        continue;
      } else if (isa<arith::AddIOp>(op) ||
                 (!affineMap &&
                  isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                      arith::ExtUIOp>(op) &&
                  op.getResult(0).getType().isIntOrIndex()) ||
                 (affineMap && (isa<arith::MulIOp>(op) || indexIdentity(&op))) ||
                 (affineMap && isa<arith::DivUIOp>(op) && isUnit(op.getOperand(1))) || &op == reduce ||
                 &op == maximum.getOperation())
        continue;
      else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
        if (!arrays.contains(op.getOperand(0)) ||
            (isa<arith::ExtFOp>(op)
                 ? !op.getResult(0).getType().isF32()
                 : !op.getOperand(0).getType().isF32() ||
                       !op.getResult(0).hasOneUse() ||
                       !isa<memref::StoreOp>(
                           *op.getResult(0).getUsers().begin())))
          return false;
      } else if (fused.contains(&op)) {
        continue;
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        if (!sigmoid.count(&op) &&
            (call.getCallee() != "__nv_fmul_rn" || op.getNumOperands() != 2 ||
             op.getNumResults() != 1 || !op.getResult(0).getType().isF32() ||
             !arrays.contains(op.getOperand(0)) ||
             !arrays.contains(op.getOperand(1))))
          return false;
        ++buffers;
      } else if (auto call = dyn_cast<emitc::CallOp>(op)) {
        if (matchSigmoid(call))
          continue;
        if (call.getCallee() != "__cn_scalar_exp_f32" ||
            op.getNumOperands() != 1 || !arrays.contains(op.getOperand(0)) ||
            op.getNumResults() != 1 || !op.getResult(0).getType().isF32())
          return false;
        ++buffers;
      } else if (isa<emitc::AddOp, emitc::MulOp, emitc::SubOp, emitc::DivOp>(
                     op)) {
        if (isa<emitc::DivOp>(op) &&
            !loop.isDefinedOutsideOfLoop(op.getOperand(1)))
          return false;
        if (!op.getResult(0).getType().isF32() ||
            (!arrays.contains(op.getOperand(0)) &&
             !(affineMap && isa<emitc::MulOp, emitc::AddOp>(op) &&
               loop.isDefinedOutsideOfLoop(op.getOperand(0)) &&
               arrays.contains(op.getOperand(1)))) ||
            (!arrays.contains(op.getOperand(1)) &&
             !loop.isDefinedOutsideOfLoop(op.getOperand(1))))
          return false;
        ++buffers;
      } else
        return false;
      arrays.insert(op.getResult(0));
    }
    if (!constFill && output && !output.getValue().getType().isF32() &&
        output.getValue().getDefiningOp<memref::LoadOp>() && arrays.size() != 1)
      return false;
    if (affineMap && (fill || select || maximum || stores.size() > 2))
      return false;
    return buffers <= (affineMap ? 10u : 6u) &&
           (output || (summand && arrays.contains(summand)));
  }

  // Trace the Y block coordinate up to a single independent affine map.
  // A missing pitch means the operand is shared across the group. Reject
  // indirect Y-dependent lookups, side effects and non-affine uses.
  bool matchRows(scf::ForOp loop, llvm::DenseMap<Value, Value> &pitches) {
    if (!match(loop) || !affineMap || !output || summand || !skip.empty() ||
        !isa<gpu::ReturnOp>(loop->getNextNode()))
      return false;
    llvm::DenseSet<Value> ids;
    llvm::DenseMap<Value, Value> scaled;
    for (Operation &op : *loop->getBlock()) {
      if (&op == loop.getOperation())
        break;
      if (auto id = dyn_cast<npu::BlockIdOp>(op)) {
        if (id.getDimension() == "Y")
          ids.insert(op.getResult(0));
        continue;
      }
      if (isa<memref::StoreOp>(op))
        return false;
      auto varying = [&](Value v) { return ids.count(v) || scaled.count(v); };
      if (op.getNumRegions()) {
        if (op.walk([&](Operation *sub) {
                if (isa<memref::StoreOp>(sub) ||
                    llvm::any_of(sub->getOperands(), varying))
                  return WalkResult::interrupt();
                return WalkResult::advance();
              }).wasInterrupted())
          return false;
      }
      if (llvm::none_of(op.getOperands(), varying))
        continue;
      Value x = op.getOperand(0);
      if (isa<arith::IndexCastOp, UnrealizedConversionCastOp, emitc::CastOp>(
              op) &&
          ids.count(x) && op.getNumResults() == 1 && op.getNumOperands() == 1)
        ids.insert(op.getResult(0));
      else if (isa<arith::MulIOp>(op) && ids.count(x) &&
               !varying(op.getOperand(1)) &&
               op.getResult(0).getType().isInteger(64))
        scaled[op.getResult(0)] = op.getOperand(1);
      else if (isa<arith::AddIOp>(op) && !varying(x) &&
               scaled.count(op.getOperand(1)))
        scaled[op.getResult(0)] = scaled.lookup(op.getOperand(1));
      else if (indexIdentity(&op) && scaled.count(x))
        scaled[op.getResult(0)] = scaled.lookup(x);
      else
        return false;
    }
    if (ids.empty() || scaled.count(loop.getUpperBound()) ||
        ids.count(loop.getUpperBound()))
      return false;
    for (auto &entry : accesses) {
      auto &a = entry.second;
      Value pitch;
      for (Value term : a.bias) {
        if (ids.count(term))
          return false;
        if (Value p = scaled.lookup(term)) {
          if (pitch)
            return false;
          pitch = p;
        }
      }
      APInt step;
      if (a.step && (!pitch || !matchPattern(a.step, m_ConstantInt(&step)) ||
                     step.getSExtValue() != 2))
        return false;
      pitches[entry.first] = pitch;
    }
    for (auto store : stores)
      if (!pitches.lookup(store.getIndices()[0]))
        return false;
    return true;
  }

  // A group of logical blocks shares the left vector. The right vectors
  // form a dense row panel or adjacent columns of a pitched matrix.
  // Leave the scalar epilogue (bias, conversion, output strides) intact.
  bool dotOperands(scf::ForOp loop, memref::LoadOp &lhs, memref::LoadOp &rhs) {
    if (!affineMap || !summand || maximum ||
        !matchPattern(loop.getInitArgs()[0], m_PosZeroFloat()))
      return false;
    auto mul = summand.getDefiningOp<emitc::MulOp>();
    if (!mul)
      return false;
    auto source = [](Value v) {
      if (auto ext = v.getDefiningOp<arith::ExtFOp>())
        v = ext.getIn();
      return v.getDefiningOp<memref::LoadOp>();
    };
    lhs = source(mul->getOperand(0));
    rhs = source(mul->getOperand(1));
    return lhs && rhs && lhs != rhs && lhs->getBlock() == body &&
           rhs->getBlock() == body && !local(lhs.getMemref()) &&
           !local(rhs.getMemref()) && accesses[lhs.getIndices()[0]].step &&
           accesses[rhs.getIndices()[0]].step;
  }

  void emitDot(CppEmitter &e, scf::ForOp loop, memref::LoadOp lhs,
               memref::LoadOp rhs, StringRef acc) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto &lhsAcc = accesses[lhs.getIndices()[0]];
    auto &rhsAcc = accesses[rhs.getIndices()[0]];
    auto emitSrcPtr = [&](memref::LoadOp read, const Access &a,
                          StringRef varName) {
      os << "auto *" << varName << " = " << name(read.getMemref());
      for (Value v : a.bias)
        os << " + " << name(v);
      os << ";\n";
    };
    Type lhsTy = lhs.getType(), rhsTy = rhs.getType();
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };

    os << "if (dotLane == 0) {\n";
    os.indent();
    os << "const size_t k = " << name(loop.getUpperBound()) << ";\n"
       << "const size_t total = (size_t)dotGroup * k;\n";
    emitSrcPtr(lhs, lhsAcc, "lhs_src");
    emitSrcPtr(rhs, rhsAcc, "rhs_src");

    // Pass 2B: General multi-plane hardware WRAM __bang_matmul when FUSE_Z
    // packs consecutive Z planes sharing the right operand (plane_stride_2 == 0).
    if (e.dotEpilogue && e.fuseZ) {
      os << "if (planesZ > 1 && planesZ <= 32 && plane_stride_2 == 0 &&\n"
         << "    k >= 64 && k <= 128 && (k & 63) == 0 &&\n"
         << "    dotGroup >= 16 && dotGroup <= 64 && batch_stride_0 == 1 &&\n"
         << "    plane_stride_0 > 0 && plane_stride_0 <= 0x1fffffff &&\n"
         << "    plane_stride_1 > 0 && plane_stride_1 <= 0x1fffffff &&\n"
         << "    " << name(lhsAcc.step) << " == 1 && " << name(rhsAcc.step)
         << " >= dotGroup && " << name(rhsAcc.step) << " <= 0x1fffffff) {\n";
      os.indent();
      os << "__nram__ float af[32 * 128], bf[128 * 64], bt[64 * 128];\n"
         << "__wram__ float wb[123392];\n";
      if (!lhsTy.isF32() || !rhsTy.isF32())
        os << "__nram__ " << nramElem(!lhsTy.isF32() ? lhsTy : rhsTy)
           << " mpk[128 * 64];\n";
      // Load A[planesZ, k]
      if (lhsTy.isF32()) {
        os << "if (plane_stride_1 == (int64_t)k) __memcpy(af, lhs_src, (uint32_t)(planesZ * k) * sizeof(float), GDRAM2NRAM);\n"
           << "else __memcpy(af, lhs_src, (uint32_t)k * sizeof(float), GDRAM2NRAM, (uint32_t)k * sizeof(float), (int32_t)(plane_stride_1 * (int64_t)sizeof(float)), (uint32_t)(planesZ - 1));\n";
      } else {
        os << "if (plane_stride_1 == (int64_t)k) __memcpy(mpk, lhs_src, (uint32_t)(planesZ * k) * sizeof(*lhs_src), GDRAM2NRAM);\n"
           << "else __memcpy(mpk, lhs_src, (uint32_t)k * sizeof(*lhs_src), GDRAM2NRAM, (uint32_t)k * sizeof(*lhs_src), (int32_t)(plane_stride_1 * (int64_t)sizeof(*lhs_src)), (uint32_t)(planesZ - 1));\n"
           << toF32Fn(lhsTy) << "(af, mpk, (uint32_t)(planesZ * k));\n";
      }
      // Load B[k, dotGroup] into [k, 64]
      os << "if (dotGroup < 64) __bang_write_value(bf, (uint32_t)(k * 64), 0.0f);\n";
      if (rhsTy.isF32()) {
        os << "if (dotGroup == 64 && " << name(rhsAcc.step) << " == 64) __memcpy(bf, rhs_src, (uint32_t)(k * 64) * sizeof(float), GDRAM2NRAM);\n"
           << "else __memcpy(bf, rhs_src, (uint32_t)dotGroup * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(" << name(rhsAcc.step) << " * (int64_t)sizeof(float)), (uint32_t)(k - 1));\n";
      } else {
        os << "if (dotGroup == 64 && " << name(rhsAcc.step) << " == 64) {\n"
           << "  __memcpy(mpk, rhs_src, (uint32_t)(k * 64) * sizeof(*rhs_src), GDRAM2NRAM);\n"
           << "  " << toF32Fn(rhsTy) << "(bf, mpk, (uint32_t)(k * 64));\n"
           << "} else {\n"
           << "  __bang_write_value((uint16_t*)mpk, (uint32_t)(k * 64), (uint16_t)0);\n"
           << "  __memcpy(mpk, rhs_src, (uint32_t)dotGroup * sizeof(*rhs_src), GDRAM2NRAM, 64 * sizeof(*rhs_src), (int32_t)(" << name(rhsAcc.step) << " * (int64_t)sizeof(*rhs_src)), (uint32_t)(k - 1));\n"
           << "  " << toF32Fn(rhsTy) << "(bf, mpk, (uint32_t)(k * 64));\n"
           << "}\n";
      }
      os << "__mlvm_stream_trans_b32(bt, bf, (uint32_t)k, 64);\n"
         << "__bang_reshape_filter(wb, bt, 64, 1, 1, (uint32_t)k, NRAM2WRAM);\n"
         << "__sync_move();\n"
         << "__bang_matmul(dotMatmulOut, af, wb, (uint32_t)planesZ, (uint32_t)k, 64);\n"
         << "dotMatmulDone = true;\n";
      os.unindent() << "} else ";
    }

    // Pass 2A: General double-buffered contiguous GEMV when total > 8192.
    // Shares NRAM buffers with the single-tile <=8192 path to stay under 320 KB.
    os << "{\n";
    os.indent();
    os << "__nram__ float x[4096], products[8192];\n";
    if (rhsTy.isF32()) {
      os << "__nram__ float wbuf[2][32768];\n"
         << "float *panel = wbuf[0];\n";
    } else {
      os << "__nram__ float panel[8192];\n"
         << "__nram__ " << nramElem(rhsTy) << " wbuf[2][32768];\n";
    }
    os << "if (total > 8192 && k <= 4096 && (k & 63) == 0 && dotGroup <= 256 && "
       << name(lhsAcc.step) << " == 1 && " << name(rhsAcc.step) << " == 1) {\n";
    os.indent();
    if (lhsTy.isF32()) {
      os << "__memcpy(x, lhs_src, (uint32_t)k * sizeof(float), GDRAM2NRAM);\n";
    } else {
      os << "__nram__ " << nramElem(lhsTy) << " xpk[4096];\n"
         << "__memcpy(xpk, lhs_src, (uint32_t)k * sizeof(*lhs_src), GDRAM2NRAM);\n"
         << toF32Fn(lhsTy) << "(x, xpk, (uint32_t)k);\n";
    }
    os << "size_t rpb = 32768 / k;\n"
       << "if (rpb > (size_t)dotGroup) rpb = (size_t)dotGroup;\n"
       << "size_t c0 = rpb < (size_t)dotGroup ? rpb : (size_t)dotGroup;\n"
       << "__memcpy_async(wbuf[0], rhs_src, (uint32_t)(c0 * k) * sizeof(*rhs_src), GDRAM2NRAM);\n"
       << "int sl = 0;\n"
       << "for (size_t r0 = 0; r0 < (size_t)dotGroup; r0 += rpb) {\n"
       << "  const size_t cnt = (r0 + rpb <= (size_t)dotGroup) ? rpb : ((size_t)dotGroup - r0);\n"
       << "  __sync_io();\n"
       << "  const size_t nr0 = r0 + rpb;\n"
       << "  if (nr0 < (size_t)dotGroup) {\n"
       << "    const size_t ncnt = (nr0 + rpb <= (size_t)dotGroup) ? rpb : ((size_t)dotGroup - nr0);\n"
       << "    __sync_compute();\n"
       << "    __memcpy_async(wbuf[sl ^ 1], rhs_src + nr0 * k, (uint32_t)(ncnt * k) * sizeof(*rhs_src), GDRAM2NRAM);\n"
       << "  }\n"
       << "  for (size_t r = 0; r < cnt; ++r) {\n";
    if (rhsTy.isF32()) {
      os << "    __bang_mul(products, wbuf[sl] + r * k, x, (uint32_t)k);\n";
    } else {
      os << "    " << toF32Fn(rhsTy) << "(products, wbuf[sl] + r * k, (uint32_t)k);\n"
         << "    __bang_mul(products, products, x, (uint32_t)k);\n";
    }
    os << "    dotResults[r0 + r] = __bang_sum(products, (uint32_t)k);\n"
       << "  }\n"
       << "  sl ^= 1;\n"
       << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    for (auto read : {lhs, rhs}) {
      auto &a = accesses[read.getIndices()[0]];
      bool matrix = read == rhs;
      StringRef dst = matrix ? "panel" : "x";
      StringRef count = matrix ? "total" : "k";
      StringRef srcPtr = matrix ? "rhs_src" : "lhs_src";
      Type t = read.getType();
      os << "{\n";
      os.indent();
      if (!t.isF32() && !matrix)
        os << "__nram__ " << nramElem(t) << " packed[4096];\n";
      auto data = t.isF32() ? dst : (matrix ? StringRef("wbuf[0]") : StringRef("packed"));
      if (matrix) {
        os << "if (" << name(a.step) << " != 1) {\n"
           << "  __nram__ " << nramElem(t) << " raw[8192];\n"
           << "  __memcpy(raw, " << srcPtr
           << ", dotGroup * sizeof(*" << srcPtr << "), GDRAM2NRAM, "
              "dotGroup * sizeof(*" << srcPtr << "), "
           << name(a.step) << " * sizeof(*" << srcPtr << "), k - 1);\n"
           << "  __bang_transpose(" << data << ", raw, k, dotGroup);\n"
           << "} else ";
      } else {
        os << "if (" << name(a.step) << " != 1) __memcpy(" << data
           << ", " << srcPtr << ", sizeof(*" << srcPtr
           << "), GDRAM2NRAM, sizeof(*" << srcPtr << "), " << name(a.step)
           << " * sizeof(*" << srcPtr << "), k - 1);\nelse ";
      }
      os << "__memcpy(" << data << ", " << srcPtr << ", " << count
         << " * sizeof(*" << srcPtr << "), GDRAM2NRAM);\n";
      if (!t.isF32())
        os << toF32Fn(t) << "(" << dst << ", " << data << ", " << count << ");\n";
      os.unindent() << "}\n";
    }
    os << "__bang_cycle_mul(products, panel, x, total, k);\n"
       << "#if __BANG_ARCH__ >= 613\n"
       << "__bang_sum(dotResults, products, dotGroup, k);\n"
       << "#else\nfor (int r = 0; r < dotGroup; ++r) "
          "dotResults[r] = __bang_sum(products + r * k, k);\n#endif\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n" << acc << " = dotResults[dotLane];\n";
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp loop) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto addr = [&](Value mem, Value idx) {
      os << name(mem) << " + start";
      if (affineMap) {
        auto &a = accesses[idx];
        if (a.step)
          os << " * " << name(a.step);
        for (Value term : a.bias)
          os << " + " << name(term);
      }
      if (origin)
        os << " + " << name(origin);
      if (auto off = offsets.lookup(idx))
        os << " + " << name(off);
    };
    StringRef acc;
    if (summand) {
      acc = name(loop.getResult(0));
      if (failed(e.emitType(loop.getLoc(), loop.getResult(0).getType())))
        return failure();
      os << " " << acc << " = " << name(loop.getInitArgs()[0]) << ";\n";
    }
    if (e.dotLoop == loop.getOperation()) {
      memref::LoadOp lhs, rhs;
      if (!dotOperands(loop, lhs, rhs))
        return failure();
      os << "if (dotGroup > 1) {\n";
      os.indent();
      emitDot(e, loop, lhs, rhs, acc);
      os.unindent() << "} else {\n";
      os.indent();
    }
    // General cross-loop single-tile NRAM read cache: if a reduction loop
    // loads a single contiguous buffer of <=4096 elements, keep its FP32 NRAM
    // tile alive so a subsequent map loop over the same (mem, offset, bound)
    // skips redundant GDRAM2NRAM DMA and type conversion.
    bool canCacheRead =
        !base && !affineMap && !fill && !select && !output && summand &&
        e.dotLoop != loop.getOperation();
    memref::LoadOp cacheLoad;
    std::string cacheBuf, cacheValid;
    if (canCacheRead) {
      unsigned loadCount = 0;
      for (Operation &op : body->without_terminator()) {
        if (auto r = dyn_cast<memref::LoadOp>(op)) {
          cacheLoad = r;
          ++loadCount;
        }
      }
      if (loadCount == 1 && !local(cacheLoad.getMemref())) {
        unsigned id = ++e.tileCacheId;
        cacheBuf = "_tile_cache_" + std::to_string(id);
        cacheValid = "_tile_valid_" + std::to_string(id);
        os << "__nram__ float " << cacheBuf << "[4096];\n"
           << "bool " << cacheValid << " = false;\n";
        e.tileReadCache.push_back(
            {cacheLoad.getMemref(), offsets.lookup(cacheLoad.getIndices()[0]),
             loop.getUpperBound(), cacheBuf, cacheValid});
      } else {
        cacheLoad = nullptr;
      }
    }
    CppEmitter::Scope scope(e);
    // Loop-invariant constant fill: populate NRAM tile once and bulk DMA out.
    if (constFill && !base && output) {
      e.tileReadCache.erase(
          std::remove_if(e.tileReadCache.begin(), e.tileReadCache.end(),
                         [&](const CppEmitter::CachedTileRead &c) {
                           return c.mem == output.getMemRef();
                         }),
          e.tileReadCache.end());
      os << "{\n";
      os.indent();
      os << "(void)" << name(loop.getStep()) << ";\n"
         << "(void)" << name(output.getValue()) << ";\n"
         << "__nram__ ";
      if (failed(e.emitType(loop.getLoc(), output.getValue().getType())))
        return failure();
      os << " _fill_tile[4096];\n"
         << "size_t _fill_ub = " << name(loop.getUpperBound()) << ";\n"
         << "size_t _fill_n = _fill_ub < 4096 ? _fill_ub : 4096;\n"
         << "if (_fill_n) {\n";
      os.indent();
      if (matchPattern(output.getValue(), m_PosZeroFloat())) {
        os << "size_t _fill_u16 = ((_fill_n + 63) & ~63UL) * (sizeof(*_fill_tile) / 2);\n"
           << "__bang_write_value((uint16_t*)_fill_tile, (uint32_t)_fill_u16, (uint16_t)0);\n";
      } else {
        os << "for (size_t _fi = 0; _fi < _fill_n; ++_fi) _fill_tile[_fi] = "
           << name(output.getValue()) << ";\n";
      }
      os.unindent() << "}\n"
         << "for (size_t start = " << name(loop.getLowerBound())
         << "; start < _fill_ub; start += 4096) {\n";
      os.indent();
      os << "size_t left = _fill_ub - start;\n"
         << "size_t count = left < 4096 ? left : 4096;\n"
         << "__memcpy(";
      addr(output.getMemRef(), output.getIndices()[0]);
      os << ", _fill_tile, count * sizeof(*_fill_tile), "
         << (local(output.getMemRef()) ? "NRAM2NRAM" : "NRAM2GDRAM") << ");\n";
      os.unindent() << "}\n";
      os.unindent() << "}\n";
      return success();
    }
    if (base) {
      os << "{\n";
      os.indent();
      for (Operation *op : setup)
        if (failed(e.emitOperation(*op, true)))
          return failure();
      os << "size_t start = "
         << (base.getType().isInteger(32) ? "(uint32_t)" : "") << name(base)
         << ";\nif (";
      for (auto pred : predicates)
        os << (pred.second ? "" : "!") << name(pred.first) << " && ";
      os << "start < (size_t)" << name(limit) << " && start <= "
         << (base.getType().isInteger(32) ? "0x100000000ULL" : "UINT64_MAX")
         << " - " << name(loop.getUpperBound()) << ") {\n";
      os.indent();
      os << "size_t left = (size_t)" << name(limit) << " - start;\n"
         << "size_t count = left < " << name(loop.getUpperBound())
         << " ? left : " << name(loop.getUpperBound()) << ";\n";
    } else {
      os << "(void)" << name(loop.getStep())
         << ";\nfor (size_t start = " << name(loop.getLowerBound())
         << "; start < " << name(loop.getUpperBound())
         << "; start += 4096) {\n";
      os.indent();
      os << "size_t left = " << name(loop.getUpperBound()) << " - start;\n"
         << "size_t count = left < 4096 ? left : 4096;\n";
    }
    // Preserve raw bits (including NaN payloads) on an identity map.
    if (!affineMap && !fill && !select && arrays.size() == 1 && output) {
      if (auto read = output.getValue().getDefiningOp<memref::LoadOp>()) {
        e.tileReadCache.erase(
            std::remove_if(e.tileReadCache.begin(), e.tileReadCache.end(),
                           [&](const CppEmitter::CachedTileRead &c) {
                             return c.mem == output.getMemRef();
                           }),
            e.tileReadCache.end());
        os << "__nram__ ";
        if (failed(e.emitType(loop.getLoc(), read.getType())))
          return failure();
        os << " tile[4096];\n__memcpy(tile, ";
        addr(read.getMemref(), read.getIndices()[0]);
        os << ", count * sizeof(*tile), "
           << (local(read.getMemref()) ? "NRAM2NRAM" : "GDRAM2NRAM")
           << ");\n__memcpy(";
        addr(output.getMemRef(), output.getIndices()[0]);
        os << ", tile, count * sizeof(*tile), "
           << (local(output.getMemRef()) ? "NRAM2NRAM" : "NRAM2GDRAM") << ");\n";
        if (base) {
          os.unindent() << "} else {\n";
          os.indent();
        } else {
          os.unindent() << "}\n";
        }
        return success();
      }
    }
    bool grouped = !e.rowPitches.empty();
    if (grouped)
      os << "size_t rowWidth = count;\ncount *= rowsY;\n";
    os << "size_t width = (count + 63) / 64 * 64;\n";
    if (exclusiveEnd)
      os << "size_t end = (size_t)" << name(exclusiveEnd) << ";\n"
         << "size_t active = end <= start ? 0 : "
            "(end - start < count ? end - start : count);\n";
    else if (fill)
      os << "int64_t end = (int64_t)(" << name(last) << " - start);\n"
         << "size_t active = end < 0 ? 0 : ((size_t)end < count ? end + 1 : "
            "count);\n";
    // Group independent row reads on the I/O engine. The first arithmetic
    // consumer needs both the DMA and any dependent conversions to finish.
    std::string pending;
    llvm::raw_string_ostream finish(pending);
    llvm::DenseSet<Value> cyclic;
    bool inflight = false;
    auto waitForRows = [&] {
      if (!inflight)
        return;
      os << "__sync_io();\n" << pending;
      pending.clear();
      inflight = false;
    };
    for (Operation &op : body->without_terminator()) {
      if (!isa<memref::LoadOp, arith::ExtFOp, arith::IndexCastOp, arith::AddIOp,
               arith::MulIOp>(op))
        waitForRows();
      if (skip.contains(&op))
        continue;
      if (auto read = dyn_cast<memref::LoadOp>(op);
          read || isa<emitc::VariableOp>(op)) {
        auto buf = name(op.getResult(0));
        Type t = op.getResult(0).getType();
        bool isCacheProducer = (read && read == cacheLoad);
        // Check if this load hits a cached single-tile FP32 buffer from an
        // earlier reduction loop in the same block.
        const CppEmitter::CachedTileRead *hit = nullptr;
        if (!isCacheProducer && read && !base && !affineMap && !fill && !local(read.getMemref())) {
          Value roff = offsets.lookup(read.getIndices()[0]);
          for (auto it = e.tileReadCache.rbegin(); it != e.tileReadCache.rend(); ++it) {
            if (it->mem == read.getMemref() && it->offset == roff &&
                it->upperBound == loop.getUpperBound()) {
              hit = &*it;
              break;
            }
          }
        }
        // Under FUSE_X, cache read-only zero-offset (e.g. shared weight) loads
        // across _rx iterations using a 1-entry pointer+count cache in NRAM.
        bool isFuseXShared =
            e.fuseX && !isCacheProducer && !hit && !base && !affineMap &&
            !fill && (!read || (!local(read.getMemref()) &&
                                !offsets.lookup(read.getIndices()[0])));
        if (isCacheProducer) {
          os << "float *" << buf << " = " << cacheBuf << ";\n";
        } else if (hit) {
          os << "__nram__ float _fb_" << buf << "[4096];\n"
             << "float *" << buf << " = (" << hit->validName
             << " && start == 0) ? " << hit->bufName << " : _fb_" << buf
             << ";\n"
             << "if (!(" << hit->validName << " && start == 0)) {\n";
          os.indent();
        } else if (isFuseXShared) {
          os << "__nram__ float " << buf << "[4096];\n"
             << "const void *_fx_p_" << buf << " = (const void*)(";
          if (read)
            addr(read.getMemref(), read.getIndices()[0]);
          else
            os << "(" << name(select->getOperand(0)) << " ? "
               << name(sources[0]) << " : " << name(sources[1]) << ") + start";
          os << ");\n"
             << "if (_fx_p_" << buf << " != _fx_last_ptr || count != _fx_last_cnt) {\n";
          os.indent();
          os << "_fx_last_ptr = _fx_p_" << buf << "; _fx_last_cnt = count;\n";
        } else {
          os << "__nram__ float " << buf << "[4096];\n";
        }
        if (!t.isF32()) {
          os << "__nram__ " << (t.isF16() ? "half" : "__bang_bfloat16")
             << " packed_" << buf << "[4096];\n";
        }
        if (fill)
          os << "if (active) ";
        Value step =
            affineMap && read ? accesses[read.getIndices()[0]].step : Value();
        auto transfer = [&](bool strided) {
          os << "__memcpy(" << (t.isF32() ? "" : "packed_") << buf << ", ";
          if (read)
            addr(read.getMemref(), read.getIndices()[0]);
          else
            os << "(" << name(select->getOperand(0)) << " ? "
               << name(sources[0]) << " : " << name(sources[1]) << ") + start";
          auto ptr = name(read ? read.getMemref() : sources[0]);
          if (strided)
            os << ", sizeof(*" << ptr << "), GDRAM2NRAM, sizeof(*" << ptr
               << "), sizeof(*" << ptr << ") * " << name(step)
               << ", count - 1);\n";
          else
            os << (fill ? ", active" : ", count") << " * sizeof(*" << ptr
               << (read && local(read.getMemref()) ? "), NRAM2NRAM);\n"
                                                      : "), GDRAM2NRAM);\n");
        };
        if (grouped && !step) {
          auto data = t.isF32() ? "" : "packed_";
          Value pitch = e.rowPitches.lookup(read.getIndices()[0]);
          inflight = true;
          os << "__memcpy_async(" << data << buf << ", ";
          addr(read.getMemref(), read.getIndices()[0]);
          os << ", rowWidth * sizeof(" << data << buf << "[0]), GDRAM2NRAM";
          if (pitch)
            os << ", rowWidth * sizeof(" << data << buf << "[0]), "
               << name(pitch) << " * sizeof(" << data << buf
               << "[0]), rowsY - 1";
          os << ");\n";
          if (!pitch) {
            // A whole aligned row can feed cycle_mul directly. Keep the
            // expanded layout when a different consumer needs the vector.
            Value value = read;
            if (!t.isF32() && value.hasOneUse() &&
                isa<arith::ExtFOp>(*value.getUsers().begin()))
              value = (*value.getUsers().begin())->getResult(0);
            if (value.getType().isF32() &&
                llvm::all_of(value.getUsers(), [&](Operation *user) {
                  return isa<emitc::MulOp>(user) &&
                         user->getOperand(1) == value &&
                         user->getOperand(0) != value &&
                         arrays.contains(user->getOperand(0));
                })) {
              cyclic.insert(value);
            }
            finish << "if (rowsY > 1"
                   << (cyclic.contains(value) ? " && rowWidth % 64" : "")
                   << ") __memcpy(" << data << buf << " + rowWidth, " << data
                   << buf << ", rowWidth * sizeof(" << data << buf
                   << "[0]), NRAM2NRAM, rowWidth * sizeof(" << data << buf
                   << "[0]), 0, rowsY - 2);\n";
          }
        } else if (step) {
          waitForRows();
          os << "if (" << name(step) << " == 1) ";
          transfer(false);
          os << "else if (" << name(step) << " > 0 && " << name(step)
             << " <= 0x1fffffff) ";
          transfer(true);
          os << "else for (size_t j = 0; j < count; ++j) "
             << (t.isF32() ? "" : "packed_") << buf
             << "[j] = " << (t.isF16() ? "(half)(float)" : "") << "*(";
          addr(read.getMemref(), read.getIndices()[0]);
          os << " + j * " << name(step) << ");\n";
        } else
          transfer(false);
        if (!t.isF32())
          (inflight ? static_cast<llvm::raw_ostream &>(finish)
                    : static_cast<llvm::raw_ostream &>(os))
              << (t.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
              << "(" << buf << ", packed_" << buf << ", width);\n";
        if (isCacheProducer)
          os << "if (start == 0 && count == " << name(loop.getUpperBound())
             << ") " << cacheValid << " = true;\n";
        if (hit || isFuseXShared)
          os.unindent() << "}\n";
      } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
        e.createValueName(op.getResult(0), name(op.getOperand(0)));
      } else if (fused.contains(&op)) {
        // The unit scalar may have no users left after sigmoid fusion.
        if (isa<func::CallOp>(op))
          for (Value operand : op.getOperands())
            if (matchPattern(operand, m_OneFloat()))
              os << "(void)" << name(operand) << ";\n";
        continue;
      } else if (isa<func::CallOp>(op)) {
        auto buf = name(op.getResult(0));
        os << "__nram__ float " << buf << "[4096];\n";
        if (auto x = sigmoid.lookup(&op))
          // The approximate activation instruction loses FP32 precision.
          // Preserve the explicit CUDA add and round-to-nearest reciprocal.
          os << "__nram__ float neg_" << buf << "[4096];\n"
             << "__bang_mul_scalar(neg_" << buf << ", " << name(x)
             << ", -1.0f, width);\n"
             << "__cn_vector_exp_f32(width, " << buf << ", neg_" << buf << ");\n"
             << "__bang_add_scalar(neg_" << buf << ", " << buf
             << ", 1.0f, width);\n"
             << "__cn_vector_rcp_f32_rn(width, " << buf << ", neg_" << buf
             << ");\n";
        else
          os << "__bang_mul(" << buf << ", " << name(op.getOperand(0))
             << ", " << name(op.getOperand(1)) << ", width);\n";
      } else if (isa<emitc::CallOp>(op)) {
        auto buf = name(op.getResult(0));
        os << "__nram__ float " << buf << "[4096];\n"
           << "__cn_vector_exp_f32(width, " << buf << ", " << name(op.getOperand(0))
           << ");\n";
      } else if (isa<emitc::AddOp, emitc::MulOp, emitc::SubOp, emitc::DivOp>(
                     op) &&
                 arrays.contains(op.getResult(0))) {
        Value lhs = op.getOperand(0), rhs = op.getOperand(1);
        if (!arrays.contains(lhs))
          std::swap(lhs, rhs);
        auto buf = name(op.getResult(0));
        os << "__nram__ float " << buf << "[4096];\n";
        if (isa<emitc::MulOp>(op) && cyclic.contains(rhs))
          os << "if (rowWidth % 64 == 0) __bang_cycle_mul(" << buf << ", "
             << name(lhs) << ", " << name(rhs) << ", width, rowWidth); else ";
        os << (isa<emitc::AddOp>(op)   ? "__bang_add"
               : isa<emitc::SubOp>(op) ? "__bang_sub"
                                       : "__bang_mul")
           << (arrays.contains(rhs) ? "" : "_scalar") << "(" << buf << ", "
           << name(lhs) << ", " << (isa<emitc::DivOp>(op) ? "1.0f / " : "")
           << name(rhs) << ", width);\n";
      }
    }
    waitForRows();
    if (output) {
      // Invalidate any cached single-tile read whose buffer is overwritten.
      for (auto st : stores) {
        e.tileReadCache.erase(
            std::remove_if(e.tileReadCache.begin(), e.tileReadCache.end(),
                           [&](const CppEmitter::CachedTileRead &c) {
                             return c.mem == st.getMemRef();
                           }),
            e.tileReadCache.end());
      }
      bool overlap = grouped && llvm::all_of(stores, [&](auto st) {
                       return !accesses[st.getIndices()[0]].step;
                     });
      if (overlap) {
        // Convert all outputs first, issue ONE __sync_compute(), then launch
        // all async stores back-to-back and wait with __sync_io().
        SmallVector<std::string, 2> slots;
        for (unsigned idx = 0; idx < stores.size(); ++idx) {
          auto st = stores[idx];
          Type ty = st.getValue().getType();
          auto slot = "packed_out_" + std::to_string(idx);
          slots.push_back(slot);
          if (!ty.isF32())
            os << "__nram__ " << (ty.isF16() ? "half" : "__bang_bfloat16")
               << " " << slot << "[4096];\n"
               << (ty.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
               << "(" << slot << ", " << name(st.getValue()) << ", width);\n";
        }
        os << "__sync_compute();\n";
        for (unsigned idx = 0; idx < stores.size(); ++idx) {
          auto st = stores[idx];
          Type ty = st.getValue().getType();
          auto ptr = name(st.getMemRef());
          auto data = ty.isF32() ? name(st.getValue()) : StringRef(slots[idx]);
          Value pitch = e.rowPitches.lookup(st.getIndices()[0]);
          os << "__memcpy_async(";
          addr(st.getMemRef(), st.getIndices()[0]);
          os << ", " << data << ", rowWidth * sizeof(*" << ptr
             << "), NRAM2GDRAM, " << name(pitch) << " * sizeof(*" << ptr
             << "), rowWidth * sizeof(*" << ptr << "), rowsY - 1);\n";
        }
        os << "__sync_io();\n";
      } else {
        for (auto output : stores) {
          os << "{\n";
          os.indent();
          Type ty = output.getValue().getType();
          if (fill)
            os << "if (active < count) __bang_write_value("
               << name(output.getValue()) << " + active, count - active, (float)"
               << name(fill.getValue()) << ");\n";
          if (!ty.isF32())
            os << "__nram__ " << (ty.isF16() ? "half" : "__bang_bfloat16")
               << " packed[4096];\n"
               << (ty.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
               << "(packed, " << name(output.getValue()) << ", width);\n";
          auto ptr = name(output.getMemRef());
          auto data = ty.isF32() ? name(output.getValue()) : StringRef("packed");
          Value stride = affineMap ? accesses[output.getIndices()[0]].step : Value();
          auto write = [&](bool stepped) {
            os << "__memcpy(";
            addr(output.getMemRef(), output.getIndices()[0]);
            os << ", " << data;
            if (stepped)
              os << ", sizeof(*" << ptr << "), NRAM2GDRAM, "
                 << (loop->hasAttr("cvmcc.descriptor_map") ? name(stride) : StringRef("2"))
                 << " * sizeof(*" << ptr
                 << "), sizeof(*" << ptr << "), count - 1);\n";
            else
              os << ", count * sizeof(*" << ptr
                 << (local(output.getMemRef()) ? "), NRAM2NRAM);\n"
                                                : "), NRAM2GDRAM);\n");
          };
          if (stride && loop->hasAttr("cvmcc.descriptor_map")) {
            os << "if (" << name(stride) << " == 1) ";
            write(false);
            os << "else if (" << name(stride) << " > 0 && " << name(stride)
               << " <= 0x1fffffff) ";
            write(true);
            os << "else for (size_t j = 0; j < count; ++j) __builtin_memcpy(";
            addr(output.getMemRef(), output.getIndices()[0]);
            os << " + j * " << name(stride) << ", " << data << " + j, sizeof(*" << ptr << "));\n";
          } else
            write(bool(stride));
          os.unindent() << "}\n";
        }
      }
    } else if (maximum) {
      os << "if (count < width) __bang_write_value(" << name(summand)
         << " + count, width - count, (float)" << acc << ");\n"
         << "__nram__ float peak[64];\n__bang_argmax(peak, " << name(summand)
         << ", width);\nif (peak[0] > (float)" << acc << ") " << acc
         << " = peak[0];\n";
    } else {
      os << "for (size_t j=count; j<width; ++j) " << name(summand)
         << "[j]=0.0f;\n"
         << acc << " += __bang_sum(" << name(summand) << ", width);\n";
    }
    os.unindent() << (base ? "} else {\n" : "}\n");
    if (e.dotLoop == loop.getOperation()) {
      os.unindent() << "}\n";
      if (e.dotXEpilogue.valid) {
        auto &ep = e.dotXEpilogue;
        Type outTy = cast<MemRefType>(ep.outMem.getType()).getElementType();
        os << "if (dotGroup > 1 && dotGroup <= 256 && "
           << (ep.outStep ? (name(ep.outStep) + " == 1").str() : std::string("true"));
        if (ep.biasMem) {
          os << " && (" << name(ep.biasMem) << " == nullptr || "
             << (ep.biasStep ? (name(ep.biasStep) + " == 1").str() : std::string("true"))
             << ")";
        }
        os << ") {\n";
        os.indent();
        os << "const uint32_t _ep_pad = (uint32_t)((dotGroup + 63) & ~63);\n"
           << "(void)_ep_pad;\n";
        if (ep.biasMem) {
          Type bTy = cast<MemRefType>(ep.biasMem.getType()).getElementType();
          os << "if (" << name(ep.biasMem) << " != nullptr) {\n";
          os.indent();
          os << "__nram__ float _ep_bf[256];\n";
          if (bTy.isF32()) {
            os << "__memcpy(_ep_bf, " << name(ep.biasMem) << " + " << name(ep.biasIdx)
               << ", (uint32_t)dotGroup * sizeof(float), GDRAM2NRAM);\n";
          } else {
            os << "__nram__ " << (bTy.isF16() ? "half" : "__bang_bfloat16")
               << " _ep_bpk[256];\n"
               << "__memcpy(_ep_bpk, " << name(ep.biasMem) << " + " << name(ep.biasIdx)
               << ", (uint32_t)dotGroup * sizeof(*" << name(ep.biasMem) << "), GDRAM2NRAM);\n"
               << (bTy.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
               << "(_ep_bf, _ep_bpk, _ep_pad);\n";
          }
          os << "__bang_add(dotResults, dotResults, _ep_bf, _ep_pad);\n";
          os.unindent() << "}\n";
        }
        if (outTy.isF32()) {
          os << "__memcpy(" << name(ep.outMem) << " + " << name(ep.outIdx)
             << ", dotResults, (uint32_t)dotGroup * sizeof(float), NRAM2GDRAM);\n";
        } else {
          os << "__nram__ " << (outTy.isF16() ? "half" : "__bang_bfloat16")
             << " _ep_opk[256];\n"
             << (outTy.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
             << "(_ep_opk, dotResults, _ep_pad);\n"
             << "__memcpy(" << name(ep.outMem) << " + " << name(ep.outIdx)
             << ", _ep_opk, (uint32_t)dotGroup * sizeof(*" << name(ep.outMem)
             << "), NRAM2GDRAM);\n";
        }
        os << "break;\n";
        os.unindent() << "}\n";
      }
    }
    if (base)
      os.indent();
    return success();
  }
};

// General loop-interchange + strip-mining pass for 2-level gather-weighted-sum:
//   for h in [0, H):
//     acc = 0.0f
//     for k in [0, K):
//       if (h-invariant pred) acc += (float)src[rowBase(k) + h] * weight(k)
//     dst[dstBase + h] = (T)acc
// Hoists all h-invariant k computations (collecting active (rowBase, weight)
// into NRAM) and vectorizes the h dimension in 2048-element NRAM tiles.
struct GatherWeightedSum {
  scf::ForOp inner;
  emitc::IfOp guard;
  memref::LoadOp srcLoad;
  memref::StoreOp dstStore;
  Value rowBase, weight, dstBase;
  SmallVector<Operation *> preGuardOps, activePrepOps;

  static Value stripIvCasts(Value v) {
    while (Operation *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
               arith::ExtUIOp>(op) ||
          !op->getOperand(0).getType().isIntOrIndex())
        break;
      v = op->getOperand(0);
    }
    return v;
  }

  static bool decomposeAddIv(Value idx, Value iv,
                             llvm::function_ref<bool(Value)> isInv,
                             Value &baseOut) {
    Value p = idx;
    if (auto ic = p.getDefiningOp<arith::IndexCastOp>())
      if (ic.getIn().getType().isInteger(64))
        p = ic.getIn();
    if (stripIvCasts(p) == iv) {
      baseOut = Value();
      return true;
    }
    auto add = p.getDefiningOp<arith::AddIOp>();
    if (!add)
      return false;
    Value lhs = add.getLhs(), rhs = add.getRhs();
    if (stripIvCasts(lhs) == iv && isInv(rhs)) {
      baseOut = rhs;
      return true;
    }
    if (stripIvCasts(rhs) == iv && isInv(lhs)) {
      baseOut = lhs;
      return true;
    }
    return false;
  }

  static bool isFloatMemref(Value mem) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity())
      return false;
    Type t = mr.getElementType();
    return t.isF32() || t.isF16() || t.isBF16();
  }

  bool match(scf::ForOp outer) {
    if (outer.getNumResults() != 0 ||
        !outer.getInductionVar().getType().isIndex() ||
        !matchPattern(outer.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(outer.getStep()))
      return false;
    Value ivH = outer.getInductionVar();
    llvm::DenseSet<Value> ivHDeps;
    ivHDeps.insert(ivH);
    auto dependsOnH = [&](Value v) { return ivHDeps.contains(v); };

    for (Operation &op : outer.getBody()->without_terminator()) {
      if (auto sub = dyn_cast<scf::ForOp>(op)) {
        if (inner || dstStore)
          return false;
        inner = sub;
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (!inner || dstStore || st.getIndices().size() != 1 ||
            !outer.isDefinedOutsideOfLoop(st.getMemRef()) ||
            !isFloatMemref(st.getMemRef()))
          return false;
        Value stored = st.getValue();
        if (auto tr = stored.getDefiningOp<arith::TruncFOp>())
          stored = tr.getIn();
        if (stored != inner.getResult(0))
          return false;
        if (!decomposeAddIv(
                st.getIndices()[0], ivH,
                [&](Value v) { return outer.isDefinedOutsideOfLoop(v); },
                dstBase))
          return false;
        dstStore = st;
      } else if (isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                     arith::ExtUIOp, arith::AddIOp, arith::TruncFOp>(op)) {
        if (llvm::any_of(op.getOperands(), dependsOnH))
          for (Value r : op.getResults())
            ivHDeps.insert(r);
      } else {
        return false;
      }
    }
    if (!inner || !dstStore)
      return false;

    if (inner.getNumResults() != 1 || !inner.getResult(0).getType().isF32() ||
        !inner.getInductionVar().getType().isIndex() ||
        !matchPattern(inner.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(inner.getStep()) ||
        !matchPattern(inner.getInitArgs()[0], m_PosZeroFloat()))
      return false;

    Value acc = inner.getRegionIterArgs()[0];
    Value yielded = inner.getBody()->getTerminator()->getOperand(0);
    Block *activeBlock = nullptr;
    Value nextAcc;
    emitc::AssignOp thenAssign;
    if (auto var = yielded.getDefiningOp<emitc::VariableOp>()) {
      guard = dyn_cast_if_present<emitc::IfOp>(var->getNextNode());
      if (!guard || guard.getElseRegion().empty() ||
          !llvm::hasSingleElement(guard.getThenRegion()) ||
          !llvm::hasSingleElement(guard.getElseRegion()))
        return false;
      auto &elseBlk = guard.getElseRegion().front();
      if (elseBlk.getOperations().size() != 2)
        return false;
      auto elseAssign = dyn_cast<emitc::AssignOp>(elseBlk.front());
      if (!elseAssign || elseAssign.getVar() != var.getResult() ||
          elseAssign.getValue() != acc)
        return false;
      auto &thenBlk = guard.getThenRegion().front();
      if (thenBlk.getOperations().size() < 2)
        return false;
      thenAssign =
          dyn_cast<emitc::AssignOp>(*thenBlk.getTerminator()->getPrevNode());
      if (!thenAssign || thenAssign.getVar() != var.getResult())
        return false;
      nextAcc = thenAssign.getValue();
      activeBlock = &thenBlk;
      for (Operation &op : inner.getBody()->without_terminator()) {
        if (&op == var.getOperation() || &op == guard.getOperation())
          continue;
        if (op.getNumRegions() || isa<memref::StoreOp, memref::AtomicRMWOp,
                                      LLVM::StoreOp, func::CallOp>(op))
          return false;
        if (llvm::any_of(op.getOperands(),
                         [&](Value v) { return dependsOnH(v) || v == acc; }))
          return false;
        preGuardOps.push_back(&op);
      }
      if (dependsOnH(guard->getOperand(0)) || guard->getOperand(0) == acc)
        return false;
    } else {
      activeBlock = inner.getBody();
      nextAcc = yielded;
    }

    auto addOp = nextAcc.getDefiningOp<emitc::AddOp>();
    if (!addOp || addOp->getBlock() != activeBlock)
      return false;
    Value prod;
    if (addOp->getOperand(0) == acc)
      prod = addOp->getOperand(1);
    else if (addOp->getOperand(1) == acc)
      prod = addOp->getOperand(0);
    else
      return false;
    auto mulOp = prod.getDefiningOp<emitc::MulOp>();
    if (!mulOp || mulOp->getBlock() != activeBlock)
      return false;

    auto extractLoad = [&](Value v, memref::LoadOp &ldOut,
                           Operation *&extOut) -> bool {
      extOut = nullptr;
      if (auto ext = v.getDefiningOp<arith::ExtFOp>()) {
        if (ext->getBlock() != activeBlock)
          return false;
        extOut = ext;
        v = ext.getIn();
      }
      auto ld = v.getDefiningOp<memref::LoadOp>();
      if (!ld || ld->getBlock() != activeBlock || ld.getIndices().size() != 1 ||
          !outer.isDefinedOutsideOfLoop(ld.getMemref()) ||
          !isFloatMemref(ld.getMemref()))
        return false;
      Value base;
      if (!decomposeAddIv(
              ld.getIndices()[0], ivH,
              [&](Value x) { return !dependsOnH(x) && x != acc; }, base))
        return false;
      if (!base)
        return false;
      ldOut = ld;
      rowBase = base;
      return true;
    };

    Operation *extOp = nullptr;
    if (extractLoad(mulOp->getOperand(0), srcLoad, extOp)) {
      weight = mulOp->getOperand(1);
    } else if (extractLoad(mulOp->getOperand(1), srcLoad, extOp)) {
      weight = mulOp->getOperand(0);
    } else {
      return false;
    }
    if (!weight.getType().isF32() || dependsOnH(weight) || weight == acc ||
        srcLoad.getMemref() == dstStore.getMemRef())
      return false;

    llvm::DenseSet<Operation *> computeOps;
    computeOps.insert(addOp);
    computeOps.insert(mulOp);
    computeOps.insert(srcLoad);
    if (extOp)
      computeOps.insert(extOp);
    if (thenAssign)
      computeOps.insert(thenAssign);
    // Mark index ops feeding srcLoad that depend on h.
    Value idx = srcLoad.getIndices()[0];
    while (Operation *def = idx.getDefiningOp()) {
      if (def->getBlock() != activeBlock)
        break;
      computeOps.insert(def);
      if (auto add = dyn_cast<arith::AddIOp>(def)) {
        idx = (add.getLhs() == rowBase) ? add.getRhs() : add.getLhs();
      } else if (def->getNumOperands() == 1) {
        idx = def->getOperand(0);
      } else {
        break;
      }
    }

    for (Operation &op : activeBlock->without_terminator()) {
      if (computeOps.contains(&op))
        continue;
      if (op.getNumRegions() || isa<memref::StoreOp, memref::AtomicRMWOp,
                                    LLVM::StoreOp, func::CallOp>(op))
        return false;
      if (llvm::any_of(op.getOperands(), [&](Value v) {
            if (dependsOnH(v) || v == acc)
              return true;
            if (Operation *d = v.getDefiningOp())
              return computeOps.contains(d);
            return false;
          }))
        return false;
      if (auto ld = dyn_cast<memref::LoadOp>(op))
        if (ld.getMemref() == dstStore.getMemRef())
          return false;
      activePrepOps.push_back(&op);
    }
    for (Operation *op : preGuardOps)
      if (auto ld = dyn_cast<memref::LoadOp>(op))
        if (ld.getMemref() == dstStore.getMemRef())
          return false;
    return true;
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp outer) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    Type srcTy = srcLoad.getType();
    Type dstTy = cast<MemRefType>(dstStore.getMemRef().getType()).getElementType();
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };

    os << "if ((size_t)" << name(outer.getUpperBound()) << " > 0 && (size_t)"
       << name(inner.getUpperBound()) << " > 0 && (size_t)"
       << name(inner.getUpperBound()) << " <= 32) {\n";
    os.indent();
    {
      CppEmitter::Scope scope(e);
      auto ivK = name(inner.getInductionVar());
      os << "__nram__ int64_t _g_base[32];\n"
         << "__nram__ float _g_w[32];\n"
         << "__nram__ int8_t _g_valid[32];\n"
         << "const size_t _g_H = (size_t)" << name(outer.getUpperBound()) << ";\n"
         << "const size_t _g_K = (size_t)" << name(inner.getUpperBound()) << ";\n"
         << "for (size_t " << ivK << " = 0; " << ivK << " < _g_K; ++" << ivK
         << ") {\n";
      os.indent();
      for (Operation *op : preGuardOps)
        if (failed(e.emitOperation(*op, true)))
          return failure();
      os << "_g_valid[" << ivK << "] = 0;\n";
      if (guard) {
        os << "if (" << name(guard->getOperand(0)) << ") {\n";
        os.indent();
      }
      for (Operation *op : activePrepOps)
        if (failed(e.emitOperation(*op, true)))
          return failure();
      os << "_g_base[" << ivK << "] = (int64_t)" << name(rowBase) << ";\n"
         << "_g_w[" << ivK << "] = (float)" << name(weight) << ";\n"
         << "_g_valid[" << ivK << "] = 1;\n";
      if (guard)
        os.unindent() << "}\n";
      os.unindent() << "}\n";

      os << "__nram__ float _g_acc[2048], _g_tmp[2048];\n";
      if (!srcTy.isF32())
        os << "__nram__ " << nramElem(srcTy) << " _g_spk[2048];\n";
      if (!dstTy.isF32())
        os << "__nram__ " << nramElem(dstTy) << " _g_dpk[2048];\n";
      os << "for (size_t _g_off = 0; _g_off < _g_H; _g_off += 2048) {\n";
      os.indent();
      os << "size_t _g_n = _g_H - _g_off; if (_g_n > 2048) _g_n = 2048;\n"
         << "const uint32_t _g_wpad = (uint32_t)((_g_n + 63) & ~63UL);\n"
         << "__bang_write_value(_g_acc, _g_wpad, 0.0f);\n"
         << "for (size_t _g_k = 0; _g_k < _g_K; ++_g_k) {\n";
      os.indent();
      os << "if (_g_valid[_g_k]) {\n";
      os.indent();
      if (srcTy.isF32()) {
        os << "__memcpy(_g_tmp, " << name(srcLoad.getMemref())
           << " + _g_base[_g_k] + _g_off, (uint32_t)_g_n * sizeof(float), GDRAM2NRAM);\n";
      } else {
        os << "__memcpy(_g_spk, " << name(srcLoad.getMemref())
           << " + _g_base[_g_k] + _g_off, (uint32_t)_g_n * sizeof(*"
           << name(srcLoad.getMemref()) << "), GDRAM2NRAM);\n"
           << toF32Fn(srcTy) << "(_g_tmp, _g_spk, _g_wpad);\n";
      }
      os << "__bang_mul_scalar(_g_tmp, _g_tmp, _g_w[_g_k], _g_wpad);\n"
         << "__bang_add(_g_acc, _g_acc, _g_tmp, _g_wpad);\n";
      os.unindent() << "}\n";
      os.unindent() << "}\n";
      if (dstTy.isF32()) {
        os << "__memcpy(" << name(dstStore.getMemRef());
        if (dstBase)
          os << " + " << name(dstBase);
        os << " + _g_off, _g_acc, (uint32_t)_g_n * sizeof(float), NRAM2GDRAM);\n";
      } else {
        os << fromF32Fn(dstTy) << "(_g_dpk, _g_acc, _g_wpad);\n"
           << "__memcpy(" << name(dstStore.getMemRef());
        if (dstBase)
          os << " + " << name(dstBase);
        os << " + _g_off, _g_dpk, (uint32_t)_g_n * sizeof(*"
           << name(dstStore.getMemRef()) << "), NRAM2GDRAM);\n";
      }
      os.unindent() << "}\n";
    }
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// General contiguous-slice elementwise vectorizer for persistent-X kernels.
// Replaces per-element strided `for (logicalX = taskIdX; ...; += taskDimX)`
// loops with contiguous per-task slices tiled in 2048-element NRAM chunks,
// supporting invariant scalar loads, linear `x + bias` accesses, and 2-D
// row-strided `rowBase(x / M) + (x % M) + bias` accesses.
struct PersistentXMap {
  struct AffineIdx {
    int xCoeff = 0;
    int rowMCoeff = 0;
    SmallVector<Value, 2> rowTerms;
    SmallVector<Value, 2> invTerms;
  };

  emitc::IfOp guard;
  Value bidX, loVal, hiVal, rowVal, rowDiv;
  bool loExclusive = false;
  bool hasRowStride = false;
  bool hasExp = false;
  SmallVector<Operation *> invOps, rowDepOps;
  llvm::DenseMap<Value, AffineIdx> idxMap;
  llvm::DenseSet<Value> invVals, vecVals, scalarBodyVals;
  SmallVector<memref::LoadOp> invLoads;
  SmallVector<memref::StoreOp> stores;
  SmallVector<Value> scalarDivisors;

  static bool isFloatMemref(Value mem) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity())
      return false;
    Type t = mr.getElementType();
    return t.isF32() || t.isF16() || t.isBF16();
  }

  static bool isIntCast(Operation &op) {
    return isa<UnrealizedConversionCastOp, arith::IndexCastOp, emitc::CastOp,
               arith::ExtSIOp, arith::ExtUIOp>(op) &&
           op.getNumOperands() == 1 && op.getNumResults() == 1 &&
           op.getOperand(0).getType().isIntOrIndex() &&
           op.getResult(0).getType().isIntOrIndex();
  }

  bool match(gpu::GPUFuncOp fn) {
    if (!llvm::hasSingleElement(fn.getBlocks()))
      return false;
    Block &blk = fn.getBlocks().front();
    if (!isa<gpu::ReturnOp>(blk.getTerminator()) || blk.getOperations().size() < 2)
      return false;
    guard = dyn_cast<emitc::IfOp>(*blk.getTerminator()->getPrevNode());
    if (!guard || !guard.getElseRegion().empty() ||
        !llvm::hasSingleElement(guard.getThenRegion()))
      return false;
    if (fn.walk([](Operation *op) {
            if (isa<scf::ForOp, scf::WhileOp, memref::AtomicRMWOp,
                    LLVM::StoreOp>(op))
              return WalkResult::interrupt();
            return WalkResult::advance();
          }).wasInterrupted())
      return false;

    for (BlockArgument arg : fn.getArguments())
      invVals.insert(arg);

    llvm::DenseSet<Value> xVals, rowVals, rowMulVals, rowDepVals;
    llvm::DenseMap<Value, std::pair<Value, bool>> loCmps;
    llvm::DenseMap<Value, Value> hiCmps;

    for (Operation &op : blk.without_terminator()) {
      if (&op == guard.getOperation())
        break;
      if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
        if (bid.getDimension() != "X" || bidX)
          return false;
        bidX = bid;
        xVals.insert(bid);
        idxMap[bid] = {1, 0, {}, {}};
        continue;
      }
      if (op.getNumRegions() ||
          isa<memref::LoadOp, memref::StoreOp, func::CallOp, emitc::CallOp>(op))
        return false;
      bool allInv = llvm::all_of(op.getOperands(),
                                 [&](Value v) { return invVals.contains(v); });
      if (allInv) {
        invOps.push_back(&op);
        for (Value r : op.getResults()) {
          invVals.insert(r);
          if (r.getType().isIntOrIndex())
            idxMap[r] = {0, 0, {}, {r}};
        }
        continue;
      }
      if (isIntCast(op)) {
        Value src = op.getOperand(0), dst = op.getResult(0);
        if (xVals.contains(src)) {
          xVals.insert(dst);
          idxMap[dst] = {1, 0, {}, {}};
        } else if (rowVals.contains(src)) {
          rowVals.insert(dst);
          rowDepVals.insert(dst);
          rowDepOps.push_back(&op);
          idxMap[dst] = {0, 0, {dst}, {}};
        } else if (rowMulVals.contains(src)) {
          rowMulVals.insert(dst);
          idxMap[dst] = {0, 1, {}, {}};
        } else if (rowDepVals.contains(src)) {
          rowDepVals.insert(dst);
          rowDepOps.push_back(&op);
          idxMap[dst] = {0, 0, {dst}, {}};
        } else {
          return false;
        }
        continue;
      }
      if (auto div = dyn_cast<arith::DivSIOp>(op)) {
        if (rowVal || !xVals.contains(div.getLhs()) ||
            !invVals.contains(div.getRhs()))
          return false;
        rowVal = div;
        rowDiv = div.getRhs();
        rowVals.insert(div);
        idxMap[div] = {0, 0, {div}, {}};
        continue;
      }
      if (auto div = dyn_cast<arith::DivUIOp>(op)) {
        if (rowVal || !xVals.contains(div.getLhs()) ||
            !invVals.contains(div.getRhs()))
          return false;
        rowVal = div;
        rowDiv = div.getRhs();
        rowVals.insert(div);
        idxMap[div] = {0, 0, {div}, {}};
        continue;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(op)) {
        Value a = mul.getLhs(), b = mul.getRhs();
        if ((rowVals.contains(a) && b == rowDiv) ||
            (rowVals.contains(b) && a == rowDiv)) {
          rowMulVals.insert(mul);
          idxMap[mul] = {0, 1, {}, {}};
          continue;
        }
        if ((rowVals.contains(a) || rowDepVals.contains(a) ||
             invVals.contains(a)) &&
            (rowVals.contains(b) || rowDepVals.contains(b) ||
             invVals.contains(b)) &&
            !xVals.contains(a) && !xVals.contains(b)) {
          rowDepVals.insert(mul);
          rowDepOps.push_back(&op);
          idxMap[mul] = {0, 0, {mul}, {}};
          continue;
        }
        return false;
      }
      if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
        if (xVals.contains(cmp.getLhs()) && invVals.contains(cmp.getRhs())) {
          auto p = cmp.getPredicate();
          if (p == arith::CmpIPredicate::slt || p == arith::CmpIPredicate::ult)
            hiCmps[cmp] = cmp.getRhs();
          else if (p == arith::CmpIPredicate::sgt ||
                   p == arith::CmpIPredicate::ugt)
            loCmps[cmp] = {cmp.getRhs(), true};
          else if (p == arith::CmpIPredicate::sge ||
                   p == arith::CmpIPredicate::uge)
            loCmps[cmp] = {cmp.getRhs(), false};
          else
            return false;
          continue;
        }
        return false;
      }
      if (isa<arith::AndIOp>(op))
        continue;
      return false;
    }

    if (!bidX)
      return false;
    Value cond = guard->getOperand(0);
    if (auto it = hiCmps.find(cond); it != hiCmps.end()) {
      hiVal = it->second;
    } else if (auto band = cond.getDefiningOp<arith::AndIOp>()) {
      Value a = band.getLhs(), b = band.getRhs();
      if (loCmps.count(a) && hiCmps.count(b)) {
        loVal = loCmps[a].first;
        loExclusive = loCmps[a].second;
        hiVal = hiCmps[b];
      } else if (loCmps.count(b) && hiCmps.count(a)) {
        loVal = loCmps[b].first;
        loExclusive = loCmps[b].second;
        hiVal = hiCmps[a];
      } else {
        return false;
      }
    } else {
      return false;
    }

    auto classifyIdx = [&](Value idx, int &kind) -> bool {
      auto it = idxMap.find(idx);
      if (it == idxMap.end())
        return false;
      const AffineIdx &a = it->second;
      if (a.xCoeff == 0 && a.rowMCoeff == 0 && a.rowTerms.empty()) {
        kind = 0; // invariant
        return true;
      }
      if (a.xCoeff == 1 && a.rowMCoeff == 0 && a.rowTerms.empty()) {
        kind = 1; // linear
        return true;
      }
      if (a.xCoeff == 1 && a.rowMCoeff == -1) {
        kind = 2; // row-strided
        hasRowStride = true;
        return true;
      }
      return false;
    };

    unsigned vecBufs = 0;
    Block &body = guard.getThenRegion().front();
    for (Operation &op : body.without_terminator()) {
      if (op.getNumRegions())
        return false;
      if (isIntCast(op)) {
        auto it = idxMap.find(op.getOperand(0));
        if (it == idxMap.end())
          return false;
        idxMap[op.getResult(0)] = it->second;
        if (rowDepVals.contains(op.getOperand(0)) ||
            rowVals.contains(op.getOperand(0))) {
          rowDepVals.insert(op.getResult(0));
          rowDepOps.push_back(&op);
          idxMap[op.getResult(0)] = {0, 0, {op.getResult(0)}, {}};
        }
        continue;
      }
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        auto ia = idxMap.find(add.getLhs()), ib = idxMap.find(add.getRhs());
        if (ia == idxMap.end() || ib == idxMap.end())
          return false;
        AffineIdx res;
        res.xCoeff = ia->second.xCoeff + ib->second.xCoeff;
        res.rowMCoeff = ia->second.rowMCoeff + ib->second.rowMCoeff;
        res.rowTerms.append(ia->second.rowTerms.begin(),
                            ia->second.rowTerms.end());
        res.rowTerms.append(ib->second.rowTerms.begin(),
                            ib->second.rowTerms.end());
        res.invTerms.append(ia->second.invTerms.begin(),
                            ia->second.invTerms.end());
        res.invTerms.append(ib->second.invTerms.begin(),
                            ib->second.invTerms.end());
        idxMap[add] = res;
        continue;
      }
      if (auto sub = dyn_cast<arith::SubIOp>(op)) {
        auto ia = idxMap.find(sub.getLhs()), ib = idxMap.find(sub.getRhs());
        if (ia == idxMap.end() || ib == idxMap.end() ||
            !ib->second.rowTerms.empty() || !ib->second.invTerms.empty())
          return false;
        AffineIdx res = ia->second;
        res.xCoeff -= ib->second.xCoeff;
        res.rowMCoeff -= ib->second.rowMCoeff;
        idxMap[sub] = res;
        continue;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(op)) {
        Value a = mul.getLhs(), b = mul.getRhs();
        if ((rowVals.contains(a) || rowDepVals.contains(a) ||
             invVals.contains(a)) &&
            (rowVals.contains(b) || rowDepVals.contains(b) ||
             invVals.contains(b))) {
          rowDepVals.insert(mul);
          rowDepOps.push_back(&op);
          idxMap[mul] = {0, 0, {mul}, {}};
          continue;
        }
        return false;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (!stores.empty() || ld.getIndices().size() != 1 ||
            !invVals.contains(ld.getMemref()) || !isFloatMemref(ld.getMemref()))
          return false;
        int kind = -1;
        if (!classifyIdx(ld.getIndices()[0], kind))
          return false;
        if (kind == 0) {
          invLoads.push_back(ld);
          scalarBodyVals.insert(ld);
        } else {
          vecVals.insert(ld);
          ++vecBufs;
        }
        continue;
      }
      if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
        if (!ext.getType().isF32())
          return false;
        if (vecVals.contains(ext.getIn())) {
          vecVals.insert(ext);
          continue;
        }
        if (scalarBodyVals.contains(ext.getIn())) {
          scalarBodyVals.insert(ext);
          continue;
        }
        return false;
      }
      if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
        if (!vecVals.contains(tr.getIn()) || !tr.getIn().getType().isF32())
          return false;
        vecVals.insert(tr);
        continue;
      }
      if (auto call = dyn_cast<emitc::CallOp>(op)) {
        if (call->getNumOperands() != 1 || call->getNumResults() != 1 ||
            !call.getResult(0).getType().isF32() ||
            !vecVals.contains(call->getOperand(0)))
          return false;
        if (call.getCallee() == "-") {
          vecVals.insert(call.getResult(0));
          ++vecBufs;
          continue;
        }
        if (call.getCallee() == "__cn_scalar_exp_f32") {
          hasExp = true;
          vecVals.insert(call.getResult(0));
          ++vecBufs;
          continue;
        }
        return false;
      }
      if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(op)) {
        if (!op.getResult(0).getType().isF32())
          return false;
        Value l = op.getOperand(0), r = op.getOperand(1);
        auto isScalar = [&](Value v) {
          return invVals.contains(v) || scalarBodyVals.contains(v);
        };
        bool lVec = vecVals.contains(l), rVec = vecVals.contains(r);
        if (!lVec && !rVec)
          return false;
        if ((!lVec && !isScalar(l)) || (!rVec && !isScalar(r)))
          return false;
        if (isa<emitc::DivOp>(op) && !rVec)
          scalarDivisors.push_back(r);
        vecVals.insert(op.getResult(0));
        ++vecBufs;
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (st.getIndices().size() != 1 || !invVals.contains(st.getMemRef()) ||
            !isFloatMemref(st.getMemRef()) || !vecVals.contains(st.getValue()))
          return false;
        int kind = -1;
        if (!classifyIdx(st.getIndices()[0], kind) || kind == 0)
          return false;
        stores.push_back(st);
        continue;
      }
      return false;
    }

    if (stores.empty() || stores.size() > 2 || vecBufs > 8)
      return false;
    if (hasRowStride && !rowDiv)
      return false;
    // Check alias safety for invariant loads against stores.
    for (auto ld : invLoads) {
      for (auto st : stores) {
        if (ld.getMemref() != st.getMemRef())
          continue;
        const AffineIdx &sa = idxMap[st.getIndices()[0]];
        if (sa.xCoeff != 1 || sa.rowMCoeff != 0 || !sa.invTerms.empty())
          return false;
      }
    }
    return true;
  }

  LogicalResult emit(CppEmitter &e, gpu::GPUFuncOp fn) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };

    os << "{\n";
    os.indent();
    CppEmitter::Scope scope(e);
    for (Operation *op : invOps) {
      if (failed(e.emitOperation(*op, true)))
        return failure();
      for (Value r : op->getResults())
        os << "(void)" << name(r) << ";\n";
    }
    if (loVal)
      os << "const int64_t _px_lo = (int64_t)" << name(loVal)
         << (loExclusive ? " + 1" : "") << ";\n";
    else
      os << "const int64_t _px_lo = 0;\n";
    os << "int64_t _px_hi = (int64_t)" << name(hiVal) << ";\n"
       << "if (_px_hi > blocksX) _px_hi = blocksX;\n"
       << "if (_px_lo >= 0 && _px_hi > _px_lo";
    if (hasRowStride)
      os << " && (int64_t)" << name(rowDiv) << " > 0";
    for (Value d : scalarDivisors)
      os << " && (float)" << name(d) << " != 0.0f";
    for (auto ld : invLoads) {
      bool aliased = llvm::any_of(stores, [&](memref::StoreOp st) {
        return st.getMemRef() == ld.getMemref();
      });
      if (aliased) {
        const AffineIdx &la = idxMap[ld.getIndices()[0]];
        os << " && ((";
        if (la.invTerms.empty())
          os << "0LL";
        else {
          for (size_t i = 0; i < la.invTerms.size(); ++i)
            os << (i ? " + " : "") << "(int64_t)" << name(la.invTerms[i]);
        }
        os << ") < _px_lo || (";
        if (la.invTerms.empty())
          os << "0LL";
        else {
          for (size_t i = 0; i < la.invTerms.size(); ++i)
            os << (i ? " + " : "") << "(int64_t)" << name(la.invTerms[i]);
        }
        os << ") >= _px_hi)";
      }
    }
    os << ") {\n";
    os.indent();

    // Emit hoisted invariant loads and any invariant ExtFOp.
    Block &body = guard.getThenRegion().front();
    for (auto ld : invLoads) {
      auto nm = name(ld);
      const AffineIdx &la = idxMap[ld.getIndices()[0]];
      os << "const float " << nm << " = (float)" << name(ld.getMemref()) << "[";
      if (la.invTerms.empty())
        os << "0";
      else {
        for (size_t i = 0; i < la.invTerms.size(); ++i)
          os << (i ? " + " : "") << name(la.invTerms[i]);
      }
      os << "];\n";
    }
    for (Operation &op : body.without_terminator()) {
      if (auto ext = dyn_cast<arith::ExtFOp>(op))
        if (scalarBodyVals.contains(ext))
          e.createValueName(ext, name(ext.getIn()));
    }

    if (hasRowStride) {
      os << "const int64_t _px_M = (int64_t)" << name(rowDiv) << ";\n"
         << "int64_t _px_s, _px_e;\n"
         << "if (_px_lo == 0 && (_px_hi % _px_M) == 0) {\n"
         << "  const int64_t _px_rows = _px_hi / _px_M;\n"
         << "  const int64_t _px_rper = (_px_rows + (int64_t)taskDimX - 1) / (int64_t)taskDimX;\n"
         << "  _px_s = (int64_t)taskIdX * _px_rper * _px_M;\n"
         << "  _px_e = _px_s + _px_rper * _px_M;\n"
         << "  if (_px_e > _px_hi) _px_e = _px_hi;\n"
         << "} else {\n"
         << "  const int64_t _px_rem = _px_hi - _px_lo;\n"
         << "  const int64_t _px_per = (_px_rem + (int64_t)taskDimX - 1) / (int64_t)taskDimX;\n"
         << "  _px_s = _px_lo + (int64_t)taskIdX * _px_per;\n"
         << "  _px_e = _px_s + _px_per;\n"
         << "  if (_px_e > _px_hi) _px_e = _px_hi;\n"
         << "}\n";
    } else {
      os << "const int64_t _px_rem = _px_hi - _px_lo;\n"
         << "const int64_t _px_per = (_px_rem + (int64_t)taskDimX - 1) / (int64_t)taskDimX;\n"
         << "const int64_t _px_s = _px_lo + (int64_t)taskIdX * _px_per;\n"
         << "int64_t _px_e = _px_s + _px_per;\n"
         << "if (_px_e > _px_hi) _px_e = _px_hi;\n";
    }
    os << "if (_px_s >= _px_e) return;\n";

    // Allocate NRAM buffers once before the chunk loop.
    bool needF16 = false, needBF16 = false;
    for (Operation &op : body.without_terminator()) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (!vecVals.contains(ld))
          continue;
        os << "__nram__ float " << name(ld) << "[2048];\n";
        needF16 |= ld.getType().isF16();
        needBF16 |= ld.getType().isBF16();
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        Type t = cast<MemRefType>(st.getMemRef().getType()).getElementType();
        needF16 |= t.isF16();
        needBF16 |= t.isBF16();
      } else if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
        if (vecVals.contains(op.getResult(0)))
          e.createValueName(op.getResult(0), name(op.getOperand(0)));
      } else if (op.getNumResults() == 1 && vecVals.contains(op.getResult(0))) {
        os << "__nram__ float " << name(op.getResult(0)) << "[2048];\n";
      }
    }
    if (needF16)
      os << "__nram__ half _px_pk16[2048];\n";
    if (needBF16)
      os << "__nram__ __bang_bfloat16 _px_pkbf[2048];\n";
    if (hasExp)
      os << "__nram__ float _px_t0[2048], _px_t1[2048], _px_t2[2048];\n"
         << "__nram__ int32_t _px_ki[2048];\n";
    else
      os << "__nram__ float _px_t0[2048];\n"
         << "(void)_px_t0;\n";

    os << "for (int64_t _p = _px_s; _p < _px_e;) {\n";
    os.indent();
    os << "int64_t _cnt = _px_e - _p;\n"
       << "if (_cnt > 2048) _cnt = 2048;\n";
    if (hasRowStride) {
      os << "const int64_t _row = _p / _px_M;\n"
         << "const int64_t _col = _p - _row * _px_M;\n"
         << "if (_cnt > _px_M - _col) _cnt = _px_M - _col;\n";
    }
    os << "const uint32_t _w = (uint32_t)((_cnt + 63) & ~63LL);\n";
    {
      CppEmitter::Scope chunkScope(e);
      if (hasRowStride) {
        os << "const ";
        if (failed(e.emitType(rowVal.getLoc(), rowVal.getType())))
          return failure();
        os << " " << name(rowVal) << " = (";
        if (failed(e.emitType(rowVal.getLoc(), rowVal.getType())))
          return failure();
        os << ")_row;\n(void)" << name(rowVal) << ";\n";
        for (Operation *op : rowDepOps) {
          if (failed(e.emitOperation(*op, true)))
            return failure();
          for (Value r : op->getResults())
            os << "(void)" << name(r) << ";\n";
        }
      }
      auto emitAddr = [&](Value mem, Value idx) {
        const AffineIdx &a = idxMap[idx];
        os << name(mem);
        if (a.rowMCoeff == -1) {
          os << " + _col";
          for (Value t : a.rowTerms)
            os << " + (int64_t)" << name(t);
        } else {
          os << " + _p";
        }
        for (Value t : a.invTerms)
          os << " + (int64_t)" << name(t);
      };
      for (Operation &op : body.without_terminator()) {
        if (auto ld = dyn_cast<memref::LoadOp>(op)) {
          if (!vecVals.contains(ld))
            continue;
          Type t = ld.getType();
          auto buf = name(ld);
          if (t.isF32()) {
            os << "__memcpy(" << buf << ", ";
            emitAddr(ld.getMemref(), ld.getIndices()[0]);
            os << ", (uint32_t)_cnt * sizeof(float), GDRAM2NRAM);\n";
          } else {
            StringRef pk = t.isF16() ? "_px_pk16" : "_px_pkbf";
            os << "__memcpy(" << pk << ", ";
            emitAddr(ld.getMemref(), ld.getIndices()[0]);
            os << ", (uint32_t)_cnt * sizeof(" << nramElem(t)
               << "), GDRAM2NRAM);\n"
               << toF32Fn(t) << "(" << buf << ", " << pk << ", _w);\n";
          }
        } else if (auto call = dyn_cast<emitc::CallOp>(op)) {
          auto dst = name(call.getResult(0));
          auto src = name(call->getOperand(0));
          if (call.getCallee() == "-") {
            os << "__bang_mul_scalar(" << dst << ", " << src
               << ", -1.0f, _w);\n";
          } else if (call.getCallee() == "__cn_scalar_exp_f32") {
            emitBangVecExpF32(os, dst, src, "_px_t0", "_px_t1", "_px_t2",
                              "_px_ki", "_w");
          }
        } else if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(
                       op) &&
                   vecVals.contains(op.getResult(0))) {
          auto dst = name(op.getResult(0));
          Value l = op.getOperand(0), r = op.getOperand(1);
          bool lVec = vecVals.contains(l), rVec = vecVals.contains(r);
          if (lVec && rVec) {
            StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add"
                               : isa<emitc::SubOp>(op) ? "__bang_sub"
                               : isa<emitc::MulOp>(op) ? "__bang_mul"
                                                       : "__bang_div";
            os << fnName << "(" << dst << ", " << name(l) << ", " << name(r)
               << ", _w);\n";
          } else if (lVec && !rVec) {
            if (isa<emitc::DivOp>(op))
              os << "__bang_mul_scalar(" << dst << ", " << name(l)
                 << ", 1.0f / (float)" << name(r) << ", _w);\n";
            else {
              StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add_scalar"
                                 : isa<emitc::SubOp>(op) ? "__bang_sub_scalar"
                                                         : "__bang_mul_scalar";
              os << fnName << "(" << dst << ", " << name(l) << ", (float)"
                 << name(r) << ", _w);\n";
            }
          } else {
            if (isa<emitc::AddOp, emitc::MulOp>(op)) {
              os << (isa<emitc::AddOp>(op) ? "__bang_add_scalar("
                                           : "__bang_mul_scalar(")
                 << dst << ", " << name(r) << ", (float)" << name(l)
                 << ", _w);\n";
            } else if (isa<emitc::SubOp>(op)) {
              os << "__bang_sub_scalar(" << dst << ", (float)" << name(l)
                 << ", " << name(r) << ", _w);\n";
            } else {
              os << "__bang_write_value(_px_t0, _w, (float)" << name(l)
                 << ");\n"
                 << "__bang_div(" << dst << ", _px_t0, " << name(r)
                 << ", _w);\n";
            }
          }
        } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
          Type t = cast<MemRefType>(st.getMemRef().getType()).getElementType();
          auto src = name(st.getValue());
          if (t.isF32()) {
            os << "__memcpy(";
            emitAddr(st.getMemRef(), st.getIndices()[0]);
            os << ", " << src << ", (uint32_t)_cnt * sizeof(float), NRAM2GDRAM);\n";
          } else {
            StringRef pk = t.isF16() ? "_px_pk16" : "_px_pkbf";
            os << fromF32Fn(t) << "(" << pk << ", " << src << ", _w);\n"
               << "__memcpy(";
            emitAddr(st.getMemRef(), st.getIndices()[0]);
            os << ", " << pk << ", (uint32_t)_cnt * sizeof(" << nramElem(t)
               << "), NRAM2GDRAM);\n";
          }
        }
      }
    }
    os << "_p += _cnt;\n";
    os.unindent() << "}\n";
    os << "return;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
    return success();
  }
};

// General tail-guarded CUDA lane-loop vectorizer with:
//   - read-only local struct field hoisting (LLVM GEP + Load)
//   - N-D coordinate decomposition + stride-table contiguity specialization
//   - periodic modulo-H loads with Period-Invariant Code Motion (PICM)
//   - general SIMD if-conversion (2-arm pure FP32 emitc.if) + vector math
//     (overflow-safe log1p(exp(x)) = max(x, 0) + log1p(exp(-|x|)))
// Falls back cleanly to the original scalar loop whenever any runtime
// contiguity, alignment, or divisor precondition is not satisfied.
struct StridedLaneMap {
  Value base, limit, linearVal;
  Value dimH, dimS, coordH, coordS, coordB;
  Value initMem, initPtr;
  Value offsetsMem, strideTableBase;
  scf::ForOp strideLoop;
  int64_t blockSize = 0;
  emitc::IfOp guard;

  SmallVector<Operation *> setupOps;
  llvm::DenseSet<Operation *> skipOps;
  llvm::DenseSet<Value> invVals, linearIdxs, periodicVals, vecVals, maskVals;
  SmallVector<Operation *> periodicOps;
  SmallVector<Value> periodicUsedInChunk;
  llvm::DenseSet<Value> periodicUsedSet;
  llvm::DenseSet<int64_t> contigSlots;
  SmallVector<Value> unitStrides, nonzeroDivisors;
  SmallVector<memref::StoreOp> stores;
  llvm::DenseMap<Operation *, Value> fusedSoftplus;
  llvm::DenseSet<Operation *> fusedInnerExp;
  llvm::DenseMap<Value, emitc::IfOp> branchDefs;
  bool hasExp = false;
  bool hasLog1p = false;

  static Value stripCasts(Value v) {
    while (Operation *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, emitc::CastOp, UnrealizedConversionCastOp,
               arith::ExtUIOp, arith::ExtSIOp>(op) ||
          op->getNumOperands() != 1)
        break;
      v = op->getOperand(0);
    }
    return v;
  }

  bool isDerivedFromInit(Value ptr) const {
    if (!initMem)
      return false;
    while (ptr != initMem) {
      Operation *def = ptr.getDefiningOp();
      if (!def)
        return false;
      if (auto gep = dyn_cast<LLVM::GEPOp>(def))
        ptr = gep.getBase();
      else if (auto uc = dyn_cast<UnrealizedConversionCastOp>(def))
        ptr = uc->getOperand(0);
      else
        return false;
    }
    return true;
  }

  static bool isFloatMemref(Value mem) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity())
      return false;
    Type t = mr.getElementType();
    return t.isF32() || t.isF16() || t.isBF16();
  }

  bool matchStrideLoop(scf::ForOp sl) {
    APInt ub;
    if (sl.getNumResults() != 0 || !matchPattern(sl.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(sl.getStep()) ||
        !matchPattern(sl.getUpperBound(), m_ConstantInt(&ub)) ||
        ub.getSExtValue() < 1 || ub.getSExtValue() > 16)
      return false;
    Value iv = sl.getInductionVar();
    memref::StoreOp st;
    for (Operation &op : sl.getBody()->without_terminator()) {
      if (auto s = dyn_cast<memref::StoreOp>(op)) {
        if (st || s.getIndices().size() != 1 || s.getIndices()[0] != iv ||
            !s.getValue().getType().isInteger(64))
          return false;
        auto mr = dyn_cast<MemRefType>(s.getMemRef().getType());
        if (!mr || mr.getRank() != 1 || mr.getMemorySpaceAsInt() != 5 ||
            !mr.getElementType().isInteger(64))
          return false;
        st = s;
      } else if (op.getNumRegions() || isa<memref::LoadOp, func::CallOp>(op)) {
        return false;
      }
    }
    if (!st)
      return false;
    // Expect sum of 3 products: b * s[iv*3+0] + s * s[iv*3+1] + h * s[iv*3+2]
    SmallVector<Value, 4> terms;
    std::function<void(Value)> collectSum = [&](Value v) {
      if (auto add = v.getDefiningOp<arith::AddIOp>()) {
        collectSum(add.getLhs());
        collectSum(add.getRhs());
      } else {
        terms.push_back(v);
      }
    };
    collectSum(st.getValue());
    if (terms.size() != 3)
      return false;
    Value foundBase;
    bool gotB = false, gotS = false, gotH = false;
    for (Value t : terms) {
      auto mul = t.getDefiningOp<arith::MulIOp>();
      if (!mul)
        return false;
      Value coord, ldVal;
      if (mul.getLhs() == coordB || mul.getLhs() == coordS ||
          mul.getLhs() == coordH) {
        coord = mul.getLhs();
        ldVal = mul.getRhs();
      } else if (mul.getRhs() == coordB || mul.getRhs() == coordS ||
                 mul.getRhs() == coordH) {
        coord = mul.getRhs();
        ldVal = mul.getLhs();
      } else {
        return false;
      }
      auto ld = ldVal.getDefiningOp<LLVM::LoadOp>();
      if (!ld || !ld.getType().isInteger(64))
        return false;
      auto gep = ld.getAddr().getDefiningOp<LLVM::GEPOp>();
      if (!gep || !isDerivedFromInit(gep.getBase()) ||
          gep.getDynamicIndices().size() != 1)
        return false;
      if (!foundBase)
        foundBase = gep.getBase();
      else if (foundBase != gep.getBase())
        return false;
      Value idx = gep.getDynamicIndices()[0];
      int64_t expectedOff = (coord == coordB) ? 0 : ((coord == coordS) ? 1 : 2);
      if (expectedOff == 0) {
        auto m3 = idx.getDefiningOp<arith::MulIOp>();
        APInt c3;
        if (!m3 || stripCasts(m3.getLhs()) != iv ||
            !matchPattern(m3.getRhs(), m_ConstantInt(&c3)) ||
            c3.getSExtValue() != 3)
          return false;
        gotB = true;
      } else {
        auto addOff = idx.getDefiningOp<arith::AddIOp>();
        APInt offC;
        if (!addOff || !matchPattern(addOff.getRhs(), m_ConstantInt(&offC)) ||
            offC.getSExtValue() != expectedOff)
          return false;
        auto m3 = addOff.getLhs().getDefiningOp<arith::MulIOp>();
        APInt c3;
        if (!m3 || stripCasts(m3.getLhs()) != iv ||
            !matchPattern(m3.getRhs(), m_ConstantInt(&c3)) ||
            c3.getSExtValue() != 3)
          return false;
        if (expectedOff == 1)
          gotS = true;
        else
          gotH = true;
      }
    }
    if (!gotB || !gotS || !gotH || !foundBase)
      return false;
    offsetsMem = st.getMemRef();
    strideTableBase = foundBase;
    strideLoop = sl;
    return true;
  }

  bool match(scf::ForOp loop) {
    APInt ub;
    if (loop.getNumResults() != 0 ||
        !loop.getInductionVar().getType().isIndex() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(loop.getStep()) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) ||
        (blockSize = ub.getSExtValue()) < 64 || blockSize > 4096)
      return false;
    auto outside = [&](Value v) { return loop.isDefinedOutsideOfLoop(v); };

    memref::StoreOp initStore;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (guard)
        return false;
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        guard = br;
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (initStore || !outside(st.getValue()) || !outside(st.getMemRef()) ||
            st.getIndices().size() != 1 ||
            !matchPattern(st.getIndices()[0], m_Zero()) ||
            !isa<LLVM::LLVMStructType>(st.getValue().getType()))
          return false;
        initStore = st;
        initMem = st.getMemRef();
        setupOps.push_back(&op);
      } else if (auto ld = dyn_cast<LLVM::LoadOp>(op)) {
        if (!initStore || !isDerivedFromInit(ld.getAddr()) || ld.getVolatile_())
          return false;
        setupOps.push_back(&op);
        invVals.insert(ld.getResult());
      } else if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
        if (!initStore || !isDerivedFromInit(gep.getBase()) ||
            !gep.getDynamicIndices().empty())
          return false;
        setupOps.push_back(&op);
        invVals.insert(gep.getResult());
      } else if (!isa<arith::IndexCastOp, emitc::CastOp, arith::AddIOp,
                      arith::CmpIOp>(op)) {
        return false;
      }
    }
    if (!guard || !guard.getElseRegion().empty() ||
        !llvm::hasSingleElement(guard.getThenRegion()) || !initStore)
      return false;
    // Verify initMem is never stored to again inside loop.
    if (guard.walk([&](Operation *op) {
            if (auto st = dyn_cast<memref::StoreOp>(op))
              if (st.getMemRef() == initMem)
                return WalkResult::interrupt();
            if (auto st = dyn_cast<LLVM::StoreOp>(op))
              if (isDerivedFromInit(st.getAddr()))
                return WalkResult::interrupt();
            return WalkResult::advance();
          }).wasInterrupted())
      return false;

    auto cmp = guard->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        !cmp.getLhs().getType().isInteger(64) ||
        !(outside(cmp.getRhs()) || invVals.contains(cmp.getRhs())))
      return false;
    limit = cmp.getRhs();
    linearVal = cmp.getLhs();
    auto add = linearVal.getDefiningOp<arith::AddIOp>();
    if (!add || !outside(add.getLhs()) ||
        stripCasts(add.getRhs()) != loop.getInductionVar())
      return false;
    base = add.getLhs();

    auto isInv = [&](Value v) { return outside(v) || invVals.contains(v); };

    Block &body = guard.getThenRegion().front();
    Value div1;
    llvm::DenseMap<Value, Value> periodicIdxs; // idx -> strideVal (or null if unit)
    llvm::DenseSet<Operation *> matchedIfs;

    auto checkArm = [&](Block &armBlk, Value varRes,
                        llvm::DenseSet<Value> &armVals) -> bool {
      if (armBlk.getOperations().size() < 2)
        return false;
      auto assign =
          dyn_cast<emitc::AssignOp>(*armBlk.getTerminator()->getPrevNode());
      if (!assign || assign.getVar() != varRes)
        return false;
      unsigned armVecOps = 0;
      for (Operation &op : armBlk.without_terminator()) {
        if (&op == assign.getOperation())
          continue;
        if (op.getNumRegions())
          return false;
        if (auto ld = dyn_cast<LLVM::LoadOp>(op)) {
          if (!isDerivedFromInit(ld.getAddr()) || ld.getVolatile_())
            return false;
          setupOps.push_back(&op);
          invVals.insert(ld.getResult());
          continue;
        }
        auto isAvailVec = [&](Value v) {
          return vecVals.contains(v) || armVals.contains(v);
        };
        if (auto call = dyn_cast<emitc::CallOp>(op)) {
          if (call->getNumOperands() != 1 || call->getNumResults() != 1 ||
              !call.getResult(0).getType().isF32() ||
              !isAvailVec(call->getOperand(0)))
            return false;
          if (call.getCallee() == "-") {
            armVals.insert(call.getResult(0));
            ++armVecOps;
            continue;
          }
          if (call.getCallee() == "__cn_scalar_exp_f32") {
            hasExp = true;
            armVals.insert(call.getResult(0));
            ++armVecOps;
            continue;
          }
          return false;
        }
        if (auto call = dyn_cast<func::CallOp>(op)) {
          if (call.getCallee() == "__nv_log1pf" && call.getNumOperands() == 1 &&
              call.getNumResults() == 1 &&
              call.getResult(0).getType().isF32()) {
            auto expOp =
                call.getOperand(0).getDefiningOp<emitc::CallOp>();
            if (expOp && expOp.getCallee() == "__cn_scalar_exp_f32" &&
                expOp->getBlock() == &armBlk &&
                expOp.getResult(0).hasOneUse() &&
                isAvailVec(expOp->getOperand(0))) {
              fusedSoftplus[call] = expOp->getOperand(0);
              fusedInnerExp.insert(expOp);
              hasExp = true;
              hasLog1p = true;
              armVals.insert(call.getResult(0));
              ++armVecOps;
              continue;
            }
          }
          return false;
        }
        if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(op)) {
          if (!op.getResult(0).getType().isF32())
            return false;
          Value l = op.getOperand(0), r = op.getOperand(1);
          bool lV = isAvailVec(l), rV = isAvailVec(r);
          if (!lV && !rV)
            return false;
          if ((!lV && !isInv(l)) || (!rV && !isInv(r)))
            return false;
          if (isa<emitc::DivOp>(op) && !rV)
            nonzeroDivisors.push_back(r);
          armVals.insert(op.getResult(0));
          ++armVecOps;
          continue;
        }
        return false;
      }
      if (armVecOps > 4)
        return false;
      Value av = assign.getValue();
      return vecVals.contains(av) || armVals.contains(av) || isInv(av);
    };

    for (Operation &op : body.without_terminator()) {
      if (matchedIfs.contains(&op))
        continue;
      if (auto gep = dyn_cast<LLVM::GEPOp>(op)) {
        if (!isDerivedFromInit(gep.getBase()) ||
            !gep.getDynamicIndices().empty())
          return false;
        setupOps.push_back(&op);
        invVals.insert(gep.getResult());
        skipOps.insert(&op);
        continue;
      }
      if (auto ld = dyn_cast<LLVM::LoadOp>(op)) {
        if (!isDerivedFromInit(ld.getAddr()) || ld.getVolatile_())
          return false;
        setupOps.push_back(&op);
        invVals.insert(ld.getResult());
        skipOps.insert(&op);
        continue;
      }
      if (auto rem = dyn_cast<arith::RemUIOp>(op)) {
        if (!coordH && rem.getLhs() == linearVal && isInv(rem.getRhs())) {
          coordH = rem;
          dimH = rem.getRhs();
          skipOps.insert(&op);
          continue;
        }
        if (div1 && !coordS && rem.getLhs() == div1 && isInv(rem.getRhs())) {
          coordS = rem;
          dimS = rem.getRhs();
          skipOps.insert(&op);
          continue;
        }
        return false;
      }
      if (auto div = dyn_cast<arith::DivUIOp>(op)) {
        if (!div1 && div.getLhs() == linearVal && div.getRhs() == dimH) {
          div1 = div;
          skipOps.insert(&op);
          continue;
        }
        if (div1 && !coordB && div.getLhs() == div1 && div.getRhs() == dimS) {
          coordB = div;
          skipOps.insert(&op);
          continue;
        }
        return false;
      }
      if (auto sl = dyn_cast<scf::ForOp>(op)) {
        if (strideLoop || !coordH || !coordS || !coordB ||
            !matchStrideLoop(sl))
          return false;
        skipOps.insert(&op);
        continue;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(op)) {
        Value a = mul.getLhs(), b = mul.getRhs();
        if (coordH && ((a == coordH && isInv(b)) || (b == coordH && isInv(a)))) {
          periodicIdxs[mul] = (a == coordH) ? b : a;
          skipOps.insert(&op);
          continue;
        }
        return false;
      }
      if (auto ic = dyn_cast<arith::IndexCastOp>(op)) {
        Value src = ic.getIn();
        if (linearIdxs.contains(src)) {
          linearIdxs.insert(ic);
          skipOps.insert(&op);
          continue;
        }
        if (periodicIdxs.count(src)) {
          periodicIdxs[ic] = periodicIdxs[src];
          skipOps.insert(&op);
          continue;
        }
        if (src == coordH) {
          periodicIdxs[ic] = Value();
          skipOps.insert(&op);
          continue;
        }
        return false;
      }
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (ld.getIndices().size() != 1)
          return false;
        if (offsetsMem && ld.getMemref() == offsetsMem) {
          APInt slot;
          if (!matchPattern(ld.getIndices()[0], m_ConstantInt(&slot)))
            return false;
          contigSlots.insert(slot.getSExtValue());
          linearIdxs.insert(ld);
          skipOps.insert(&op);
          continue;
        }
        if (!outside(ld.getMemref()) || !isFloatMemref(ld.getMemref()))
          return false;
        Value idx = ld.getIndices()[0];
        if (linearIdxs.contains(idx)) {
          vecVals.insert(ld);
          continue;
        }
        if (auto it = periodicIdxs.find(idx); it != periodicIdxs.end()) {
          if (it->second)
            unitStrides.push_back(it->second);
          periodicVals.insert(ld);
          periodicOps.push_back(&op);
          continue;
        }
        return false;
      }
      if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
        if (!ext.getType().isF32())
          return false;
        if (vecVals.contains(ext.getIn())) {
          vecVals.insert(ext);
          continue;
        }
        if (periodicVals.contains(ext.getIn())) {
          periodicVals.insert(ext);
          periodicOps.push_back(&op);
          continue;
        }
        return false;
      }
      if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
        if (!tr.getIn().getType().isF32() || !vecVals.contains(tr.getIn()))
          return false;
        vecVals.insert(tr);
        continue;
      }
      if (auto call = dyn_cast<emitc::CallOp>(op)) {
        if (call->getNumOperands() != 1 || call->getNumResults() != 1 ||
            !call.getResult(0).getType().isF32())
          return false;
        Value src = call->getOperand(0);
        if (call.getCallee() != "-" &&
            call.getCallee() != "__cn_scalar_exp_f32")
          return false;
        if (periodicVals.contains(src)) {
          periodicVals.insert(call.getResult(0));
          periodicOps.push_back(&op);
          continue;
        }
        if (vecVals.contains(src)) {
          if (call.getCallee() == "__cn_scalar_exp_f32")
            hasExp = true;
          vecVals.insert(call.getResult(0));
          continue;
        }
        return false;
      }
      if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(op)) {
        if (!op.getResult(0).getType().isF32())
          return false;
        Value l = op.getOperand(0), r = op.getOperand(1);
        bool lP = periodicVals.contains(l), rP = periodicVals.contains(r);
        bool lV = vecVals.contains(l), rV = vecVals.contains(r);
        if ((lP || isInv(l)) && (rP || isInv(r)) && (lP || rP)) {
          if (isa<emitc::DivOp>(op) && !rP)
            nonzeroDivisors.push_back(r);
          periodicVals.insert(op.getResult(0));
          periodicOps.push_back(&op);
          continue;
        }
        if ((lV || lP || isInv(l)) && (rV || rP || isInv(r)) && (lV || rV)) {
          if (lP && periodicUsedSet.insert(l).second)
            periodicUsedInChunk.push_back(l);
          if (rP && periodicUsedSet.insert(r).second)
            periodicUsedInChunk.push_back(r);
          if (isa<emitc::DivOp>(op) && !rV && !rP)
            nonzeroDivisors.push_back(r);
          vecVals.insert(op.getResult(0));
          continue;
        }
        return false;
      }
      if (auto cmpf = dyn_cast<arith::CmpFOp>(op)) {
        auto pred = cmpf.getPredicate();
        if (pred != arith::CmpFPredicate::OLE &&
            pred != arith::CmpFPredicate::OLT &&
            pred != arith::CmpFPredicate::OGE &&
            pred != arith::CmpFPredicate::OGT)
          return false;
        if (!vecVals.contains(cmpf.getLhs()) ||
            !(isInv(cmpf.getRhs()) || vecVals.contains(cmpf.getRhs())))
          return false;
        maskVals.insert(cmpf);
        continue;
      }
      if (auto var = dyn_cast<emitc::VariableOp>(op)) {
        auto br = dyn_cast_if_present<emitc::IfOp>(op.getNextNode());
        if (!br || !var.getType().isF32() || br.getElseRegion().empty() ||
            !llvm::hasSingleElement(br.getThenRegion()) ||
            !llvm::hasSingleElement(br.getElseRegion()) ||
            !maskVals.contains(br->getOperand(0)))
          return false;
        llvm::DenseSet<Value> tArm, fArm;
        if (!checkArm(br.getThenRegion().front(), var.getResult(), tArm) ||
            !checkArm(br.getElseRegion().front(), var.getResult(), fArm))
          return false;
        matchedIfs.insert(br);
        branchDefs[var.getResult()] = br;
        vecVals.insert(var.getResult());
        continue;
      }
      if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (st.getIndices().size() != 1 || !outside(st.getMemRef()) ||
            !isFloatMemref(st.getMemRef()) ||
            !linearIdxs.contains(st.getIndices()[0]) ||
            !vecVals.contains(st.getValue()))
          return false;
        stores.push_back(st);
        continue;
      }
      return false;
    }

    if (stores.empty() || stores.size() > 4 || contigSlots.empty())
      return false;
    // Reject if any store aliases any loaded memref (conservative).
    for (Operation &op : body.without_terminator()) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (ld.getMemref() == offsetsMem)
          continue;
        for (auto st : stores)
          if (st.getMemRef() == ld.getMemref())
            return false;
      }
    }
    return true;
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp loop) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };

    os << "{\n";
    os.indent();
    CppEmitter::Scope scope(e);
    for (Operation *op : setupOps) {
      if (failed(e.emitOperation(*op, true)))
        return failure();
      for (Value r : op->getResults())
        os << "(void)" << name(r) << ";\n";
    }
    os << "const size_t _sl_start = (size_t)" << name(base) << ";\n"
       << "const size_t _sl_limit = (size_t)" << name(limit) << ";\n"
       << "const size_t _sl_H = (size_t)" << name(dimH) << ";\n"
       << "const size_t _sl_S = (size_t)" << name(dimS) << ";\n"
       << "const int64_t _sl_SH = (int64_t)(_sl_S * _sl_H);\n"
       << "const int64_t *_sl_st = (const int64_t *)" << name(strideTableBase)
       << ";\n"
       << "(void)_sl_SH; (void)_sl_st;\n"
       << "const bool _sl_fast = (_sl_H > 0 && _sl_H <= 256 && _sl_start <= UINT64_MAX - "
       << blockSize << "UL";
    for (Value sv : unitStrides)
      os << " && (int64_t)" << name(sv) << " == 1";
    for (Value dv : nonzeroDivisors)
      os << " && (float)" << name(dv) << " != 0.0f";
    SmallVector<int64_t> sortedSlots(contigSlots.begin(), contigSlots.end());
    llvm::sort(sortedSlots);
    for (int64_t slot : sortedSlots) {
      os << " && _sl_st[" << (slot * 3 + 2) << "] == 1 && _sl_st["
         << (slot * 3 + 1) << "] == (int64_t)_sl_H && _sl_st[" << (slot * 3)
         << "] == _sl_SH";
    }
    os << ");\n"
       << "if (_sl_fast) {\n";
    os.indent();
    os << "if (_sl_start < _sl_limit) {\n";
    os.indent();
    os << "size_t _sl_cnt = _sl_limit - _sl_start;\n"
       << "if (_sl_cnt > " << blockSize << "UL) _sl_cnt = " << blockSize
       << "UL;\n";

    // Allocate periodic NRAM buffers and compute period-invariant expressions
    // ONCE over 0..H-1 before the 2048-element chunk loop.
    Block &body = guard.getThenRegion().front();
    bool needF16 = false, needBF16 = false;
    for (Operation *op : periodicOps) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        needF16 |= ld.getType().isF16();
        needBF16 |= ld.getType().isBF16();
      }
    }
    for (Operation &op : body.without_terminator()) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (vecVals.contains(ld)) {
          needF16 |= ld.getType().isF16();
          needBF16 |= ld.getType().isBF16();
        }
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        Type t = cast<MemRefType>(st.getMemRef().getType()).getElementType();
        needF16 |= t.isF16();
        needBF16 |= t.isBF16();
      }
    }
    if (needF16)
      os << "__nram__ half _sl_pk16[2048];\n";
    if (needBF16)
      os << "__nram__ __bang_bfloat16 _sl_pkbf[2048];\n";

    if (!periodicOps.empty()) {
      os << "const uint32_t _sl_hw = (uint32_t)((_sl_H + 63) & ~63UL);\n"
         << "(void)_sl_hw;\n";
      for (Operation *op : periodicOps) {
        if (auto ext = dyn_cast<arith::ExtFOp>(op)) {
          e.createValueName(ext, name(ext.getIn()));
          continue;
        }
        auto buf = name(op->getResult(0));
        os << "__nram__ float " << buf << "[256];\n";
        if (auto ld = dyn_cast<memref::LoadOp>(op)) {
          Type t = ld.getType();
          if (t.isF32()) {
            os << "__memcpy(" << buf << ", " << name(ld.getMemref())
               << ", (uint32_t)_sl_H * sizeof(float), GDRAM2NRAM);\n";
          } else {
            StringRef pk = t.isF16() ? "_sl_pk16" : "_sl_pkbf";
            os << "__memcpy(" << pk << ", " << name(ld.getMemref())
               << ", (uint32_t)_sl_H * sizeof(" << nramElem(t)
               << "), GDRAM2NRAM);\n"
               << toF32Fn(t) << "(" << buf << ", " << pk << ", _sl_hw);\n";
          }
        } else if (auto call = dyn_cast<emitc::CallOp>(op)) {
          auto src = name(call->getOperand(0));
          if (call.getCallee() == "-") {
            os << "for (size_t _h = 0; _h < _sl_H; ++_h) " << buf << "[_h] = -"
               << src << "[_h];\n";
          } else {
            os << "for (size_t _h = 0; _h < _sl_H; ++_h) " << buf
               << "[_h] = __cn_scalar_exp_f32(" << src << "[_h]);\n";
          }
        } else if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(
                       op)) {
          Value l = op->getOperand(0), r = op->getOperand(1);
          bool lP = periodicVals.contains(l), rP = periodicVals.contains(r);
          StringRef opStr = isa<emitc::AddOp>(op)   ? " + "
                            : isa<emitc::SubOp>(op) ? " - "
                            : isa<emitc::MulOp>(op) ? " * "
                                                    : " / ";
          os << "for (size_t _h = 0; _h < _sl_H; ++_h) " << buf << "[_h] = "
             << (lP ? (name(l) + "[_h]").str() : ("(float)" + name(l)).str())
             << opStr
             << (rP ? (name(r) + "[_h]").str() : ("(float)" + name(r)).str())
             << ";\n";
        }
      }
    }

    if (!periodicUsedInChunk.empty()) {
      os << "size_t _sl_rep = _sl_H;\n"
         << "while ((_sl_rep & 63) != 0 && _sl_rep * 2 <= 256) _sl_rep *= 2;\n"
         << "const bool _sl_use_cycle = ((_sl_rep & 63) == 0 && _sl_rep <= 256);\n";
      for (Value pv : periodicUsedInChunk)
        os << "__nram__ float _pat_" << name(pv) << "[2048];\n";
      os << "if (_sl_use_cycle) {\n"
         << "  for (size_t _p = 0; _p < _sl_rep; _p += _sl_H) {\n"
         << "    for (size_t _h = 0; _h < _sl_H; ++_h) {\n";
      for (Value pv : periodicUsedInChunk)
        os << "      _pat_" << name(pv) << "[_p + _h] = " << name(pv)
           << "[_h];\n";
      os << "    }\n  }\n}\n";
    }

    // Allocate chunk vector & mask NRAM buffers.
    for (Operation &op : body.without_terminator()) {
      if (skipOps.contains(&op))
        continue;
      if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
        if (vecVals.contains(op.getResult(0)))
          e.createValueName(op.getResult(0), name(op.getOperand(0)));
        continue;
      }
      if (op.getNumResults() == 1 &&
          (vecVals.contains(op.getResult(0)) ||
           maskVals.contains(op.getResult(0))))
        os << "__nram__ float " << name(op.getResult(0)) << "[2048];\n";
    }
    os << "__nram__ float _sl_t0[2048], _sl_t1[2048], _sl_t2[2048];\n"
       << "__nram__ float _sl_arm[4][2048];\n"
       << "(void)_sl_t0; (void)_sl_t1; (void)_sl_t2; (void)_sl_arm;\n";
    if (hasExp)
      os << "__nram__ int32_t _sl_ki[2048];\n";

    os << "for (size_t _off = 0; _off < _sl_cnt; _off += 2048) {\n";
    os.indent();
    os << "size_t _n = _sl_cnt - _off; if (_n > 2048) _n = 2048;\n"
       << "const uint32_t _w = (uint32_t)((_n + 63) & ~63UL);\n";

    if (!periodicUsedInChunk.empty()) {
      os << "const bool _sl_cyc_ok = (_sl_use_cycle && (((_sl_start + _off) % _sl_H) == 0));\n"
         << "if (!_sl_cyc_ok) {\n"
         << "  size_t _h0 = (_sl_start + _off) % _sl_H;\n"
         << "  for (size_t _i = 0; _i < _n; ++_i) {\n";
      for (Value pv : periodicUsedInChunk)
        os << "    _pat_" << name(pv) << "[_i] = " << name(pv) << "[_h0];\n";
      os << "    if (++_h0 == _sl_H) _h0 = 0;\n"
         << "  }\n}\n";
    }

    auto emitBinVec = [&](Operation &op, StringRef dst,
                          llvm::function_ref<std::string(Value)> valName,
                          llvm::function_ref<bool(Value)> isVecLike) {
      Value l = op.getOperand(0), r = op.getOperand(1);
      bool lV = isVecLike(l), rV = isVecLike(r);
      bool lP = periodicVals.contains(l), rP = periodicVals.contains(r);
      if (lP || rP) {
        Value vecOp = lP ? r : l;
        Value perOp = lP ? l : r;
        std::string pPat = ("_pat_" + name(perOp)).str();
        if (isa<emitc::AddOp, emitc::MulOp>(op)) {
          StringRef cyc = isa<emitc::AddOp>(op) ? "__bang_cycle_add"
                                                : "__bang_cycle_mul";
          StringRef norm = isa<emitc::AddOp>(op) ? "__bang_add" : "__bang_mul";
          os << "if (_sl_cyc_ok) " << cyc << "(" << dst << ", "
             << valName(vecOp) << ", " << pPat << ", _w, (uint32_t)_sl_rep);\n"
             << "else " << norm << "(" << dst << ", " << valName(vecOp) << ", "
             << pPat << ", _w);\n";
        } else {
          StringRef norm = isa<emitc::SubOp>(op) ? "__bang_sub" : "__bang_div";
          os << norm << "(" << dst << ", "
             << (lP ? pPat : valName(l)) << ", "
             << (rP ? pPat : valName(r)) << ", _w);\n";
        }
        return;
      }
      if (lV && rV) {
        StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add"
                           : isa<emitc::SubOp>(op) ? "__bang_sub"
                           : isa<emitc::MulOp>(op) ? "__bang_mul"
                                                   : "__bang_div";
        os << fnName << "(" << dst << ", " << valName(l) << ", " << valName(r)
           << ", _w);\n";
      } else if (lV && !rV) {
        if (isa<emitc::DivOp>(op))
          os << "__bang_mul_scalar(" << dst << ", " << valName(l)
             << ", 1.0f / (float)" << name(r) << ", _w);\n";
        else {
          StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add_scalar"
                             : isa<emitc::SubOp>(op) ? "__bang_sub_scalar"
                                                     : "__bang_mul_scalar";
          os << fnName << "(" << dst << ", " << valName(l) << ", (float)"
             << name(r) << ", _w);\n";
        }
      } else {
        if (isa<emitc::AddOp, emitc::MulOp>(op)) {
          os << (isa<emitc::AddOp>(op) ? "__bang_add_scalar("
                                       : "__bang_mul_scalar(")
             << dst << ", " << valName(r) << ", (float)" << name(l)
             << ", _w);\n";
        } else if (isa<emitc::SubOp>(op)) {
          os << "__bang_sub_scalar(" << dst << ", (float)" << name(l) << ", "
             << valName(r) << ", _w);\n";
        } else {
          os << "__bang_write_value(_sl_t0, _w, (float)" << name(l) << ");\n"
             << "__bang_div(" << dst << ", _sl_t0, " << valName(r)
             << ", _w);\n";
        }
      }
    };

    auto emitArm = [&](Block &armBlk, unsigned slotBase,
                       std::string &outExpr) {
      llvm::DenseMap<Value, std::string> armBuf;
      unsigned slot = slotBase;
      auto getBuf = [&](Value v) -> std::string {
        if (auto it = armBuf.find(v); it != armBuf.end())
          return it->second;
        return name(v).str();
      };
      auto isVecLike = [&](Value v) {
        return vecVals.contains(v) || armBuf.count(v);
      };
      for (Operation &op : armBlk.without_terminator()) {
        if (isa<LLVM::LoadOp>(op) || fusedInnerExp.contains(&op))
          continue;
        if (auto assign = dyn_cast<emitc::AssignOp>(op)) {
          Value av = assign.getValue();
          if (isVecLike(av)) {
            outExpr = getBuf(av);
          } else {
            outExpr = "_sl_arm[" + std::to_string(slot++) + "]";
            os << "__bang_write_value(" << outExpr << ", _w, (float)"
               << name(av) << ");\n";
          }
          continue;
        }
        std::string dst = "_sl_arm[" + std::to_string(slot++) + "]";
        armBuf[op.getResult(0)] = dst;
        if (auto it = fusedSoftplus.find(&op); it != fusedSoftplus.end()) {
          std::string xBuf = getBuf(it->second);
          // Overflow-safe exact log1p(exp(x)) = max(x, 0) + log1p(exp(-|x|))
          os << "__bang_active_abs(_sl_t0, " << xBuf << ", _w);\n"
             << "__bang_mul_scalar(_sl_t0, _sl_t0, -1.0f, _w);\n";
          emitBangVecExpF32(os, dst, "_sl_t0", "_sl_t0", "_sl_t1", "_sl_t2",
                            "_sl_ki", "_w");
          emitBangVecLog1p01F32(os, dst, dst, "_sl_t0", "_sl_t1", "_sl_t2",
                                "_w");
          os << "__bang_maximum_scalar(_sl_t0, " << xBuf << ", 0.0f, _w);\n"
             << "__bang_add(" << dst << ", " << dst << ", _sl_t0, _w);\n";
        } else if (auto call = dyn_cast<emitc::CallOp>(op)) {
          std::string src = getBuf(call->getOperand(0));
          if (call.getCallee() == "-") {
            os << "__bang_mul_scalar(" << dst << ", " << src
               << ", -1.0f, _w);\n";
          } else {
            emitBangVecExpF32(os, dst, src, "_sl_t0", "_sl_t1", "_sl_t2",
                              "_sl_ki", "_w");
          }
        } else if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(
                       op)) {
          emitBinVec(op, dst, getBuf, isVecLike);
        }
      }
    };

    for (Operation &op : body.without_terminator()) {
      if (skipOps.contains(&op) || isa<emitc::IfOp>(op) ||
          isa<arith::ExtFOp, arith::TruncFOp>(op))
        continue;
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (!vecVals.contains(ld))
          continue;
        Type t = ld.getType();
        auto buf = name(ld);
        if (t.isF32()) {
          os << "__memcpy(" << buf << ", " << name(ld.getMemref())
             << " + _sl_start + _off, (uint32_t)_n * sizeof(float), GDRAM2NRAM);\n";
        } else {
          StringRef pk = t.isF16() ? "_sl_pk16" : "_sl_pkbf";
          os << "__memcpy(" << pk << ", " << name(ld.getMemref())
             << " + _sl_start + _off, (uint32_t)_n * sizeof(" << nramElem(t)
             << "), GDRAM2NRAM);\n"
             << toF32Fn(t) << "(" << buf << ", " << pk << ", _w);\n";
        }
      } else if (auto call = dyn_cast<emitc::CallOp>(op)) {
        if (!vecVals.contains(call.getResult(0)))
          continue;
        auto dst = name(call.getResult(0));
        auto src = name(call->getOperand(0));
        if (call.getCallee() == "-")
          os << "__bang_mul_scalar(" << dst << ", " << src << ", -1.0f, _w);\n";
        else
          emitBangVecExpF32(os, dst, src, "_sl_t0", "_sl_t1", "_sl_t2",
                            "_sl_ki", "_w");
      } else if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(
                     op)) {
        if (!vecVals.contains(op.getResult(0)))
          continue;
        emitBinVec(op, name(op.getResult(0)),
                   [&](Value v) { return name(v).str(); },
                   [&](Value v) { return vecVals.contains(v); });
      } else if (auto cmpf = dyn_cast<arith::CmpFOp>(op)) {
        auto dst = name(cmpf);
        auto lhs = name(cmpf.getLhs());
        bool rVec = vecVals.contains(cmpf.getRhs());
        StringRef fnName;
        switch (cmpf.getPredicate()) {
        case arith::CmpFPredicate::OLE:
          fnName = rVec ? "__bang_le" : "__bang_le_scalar";
          break;
        case arith::CmpFPredicate::OLT:
          fnName = rVec ? "__bang_lt" : "__bang_lt_scalar";
          break;
        case arith::CmpFPredicate::OGE:
          fnName = rVec ? "__bang_ge" : "__bang_ge_scalar";
          break;
        default:
          fnName = rVec ? "__bang_gt" : "__bang_gt_scalar";
          break;
        }
        os << fnName << "(" << dst << ", " << lhs << ", "
           << (rVec ? name(cmpf.getRhs()).str()
                    : ("(float)" + name(cmpf.getRhs())).str())
           << ", _w);\n";
      } else if (auto var = dyn_cast<emitc::VariableOp>(op)) {
        emitc::IfOp br = branchDefs[var.getResult()];
        std::string tExpr, fExpr;
        emitArm(br.getThenRegion().front(), 0, tExpr);
        emitArm(br.getElseRegion().front(), 2, fExpr);
        auto dst = name(var.getResult());
        auto mask = name(br->getOperand(0));
        os << "__bang_mul(_sl_t0, " << tExpr << ", " << mask << ", _w);\n"
           << "__bang_sub_scalar(_sl_t1, 1.0f, " << mask << ", _w);\n"
           << "__bang_mul(_sl_t1, _sl_t1, " << fExpr << ", _w);\n"
           << "__bang_add(" << dst << ", _sl_t0, _sl_t1, _w);\n";
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        Type t = cast<MemRefType>(st.getMemRef().getType()).getElementType();
        auto src = name(st.getValue());
        if (t.isF32()) {
          os << "__memcpy(" << name(st.getMemRef())
             << " + _sl_start + _off, " << src
             << ", (uint32_t)_n * sizeof(float), NRAM2GDRAM);\n";
        } else {
          StringRef pk = t.isF16() ? "_sl_pk16" : "_sl_pkbf";
          os << fromF32Fn(t) << "(" << pk << ", " << src << ", _w);\n"
             << "__memcpy(" << name(st.getMemRef())
             << " + _sl_start + _off, " << pk << ", (uint32_t)_n * sizeof("
             << nramElem(t) << "), NRAM2GDRAM);\n";
        }
      }
    }

    os.unindent() << "}\n";
    os.unindent() << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// General 2-D separable plane-coalesced gather-interpolate pass.
// Recognizes a 4-D grid-stride loop decomposing linear output index into
// (n, c, h, w) via div/sub, computing separable 1-D coordinate maps
// h -> (h0, h1, fh) and w -> (w0, w1, fw), loading the 4 corners of input
// plane (n, c) at n*s0 + c*s1 + {h0,h1}*s2 + {w0,w1}*s3, and storing their
// bilinear blend to out[idx].
// Program-slices the original MLIR w-DAG and h-DAG verbatim (zero hardcoded
// coordinate formula or struct byte offsets), stages each small 2-D plane
// once in NRAM, and vectorizes vertical blending when ih, oh, ow <= 64.
struct SeparablePlane2DMap {
  scf::ForOp innerLoop;
  memref::StoreOp initStore;
  bool emitInitInFast = false;
  Value initMem;
  Value totalCount;
  Value dimW, dimH, dimC, dimIW, dimIH;
  Value coordW, coordH, coordC, coordN;
  Value h0Val, h1Val, w0Val, w1Val, fhVal, fwVal;
  Value s0Val, s1Val, s2Val, s3Val;
  Value inMem, outMem;
  Type inElemTy, outElemTy;
  SmallVector<Operation *> setupLoads;
  llvm::DenseSet<Operation *> wSliceOps, hSliceOps;

  bool isDerivedFromInit(Value ptr) const {
    if (!initMem)
      return false;
    while (ptr != initMem) {
      Operation *def = ptr.getDefiningOp();
      if (!def)
        return false;
      if (auto gep = dyn_cast<LLVM::GEPOp>(def))
        ptr = gep.getBase();
      else if (auto uc = dyn_cast<UnrealizedConversionCastOp>(def))
        ptr = uc->getOperand(0);
      else
        return false;
    }
    return true;
  }

  static bool isFloatMemref(Value mem) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity())
      return false;
    Type t = mr.getElementType();
    return t.isF32() || t.isF16() || t.isBF16();
  }

  bool match(scf::ForOp outer) {
    if (outer.getNumResults() != 0 ||
        !matchPattern(outer.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(outer.getStep()))
      return false;
    // Support BOTH 2-level nested loops (BLOCK_SIZE > 1) and single-level
    // grid-stride loops (BLOCK_SIZE == 1, where initStore precedes outer).
    for (Operation &op : outer.getBody()->without_terminator()) {
      if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (!initStore && outer.isDefinedOutsideOfLoop(st.getValue()) &&
            outer.isDefinedOutsideOfLoop(st.getMemRef()) &&
            isa<LLVM::LLVMStructType>(st.getValue().getType())) {
          initStore = st;
          initMem = st.getMemRef();
          emitInitInFast = true;
        }
      } else if (auto sub = dyn_cast<scf::ForOp>(op)) {
        if (innerLoop || sub.getNumResults() != 0)
          return false;
        innerLoop = sub;
      }
    }
    if (!innerLoop) {
      innerLoop = outer;
      emitInitInFast = false;
      for (Operation &op : *outer->getBlock()) {
        if (&op == outer.getOperation())
          break;
        if (auto st = dyn_cast<memref::StoreOp>(op)) {
          if (isa<LLVM::LLVMStructType>(st.getValue().getType())) {
            initStore = st;
            initMem = st.getMemRef();
          }
        }
      }
    }
    if (!initStore || !innerLoop)
      return false;
    // Extract totalCount from innerLoop upper bound: (gridStride - 1 + (total - start)) / gridStride
    auto divUb = innerLoop.getUpperBound().getDefiningOp<arith::DivUIOp>();
    if (!divUb)
      return false;
    auto addUb = divUb.getLhs().getDefiningOp<arith::AddIOp>();
    if (!addUb)
      return false;
    auto subTotal = addUb.getRhs().getDefiningOp<arith::SubIOp>();
    if (!subTotal || !outer.isDefinedOutsideOfLoop(subTotal.getLhs()))
      return false;
    totalCount = subTotal.getLhs();

    Block &body = *innerLoop.getBody();
    // Find the single output store and 4 input loads.
    SmallVector<memref::LoadOp, 4> inLoads;
    memref::StoreOp outStore;
    for (Operation &op : body.without_terminator()) {
      if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (!outer.isDefinedOutsideOfLoop(ld.getMemref()) ||
            !isFloatMemref(ld.getMemref()) || ld.getIndices().size() != 1)
          return false;
        inLoads.push_back(ld);
      } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
        if (outStore || !outer.isDefinedOutsideOfLoop(st.getMemRef()) ||
            !isFloatMemref(st.getMemRef()) || st.getIndices().size() != 1)
          return false;
        outStore = st;
      } else if (isa<scf::ForOp, scf::WhileOp, memref::AtomicRMWOp>(op)) {
        return false;
      }
    }
    if (inLoads.size() != 4 || !outStore)
      return false;
    inMem = inLoads[0].getMemref();
    outMem = outStore.getMemRef();
    if (inMem == outMem)
      return false;
    for (auto ld : inLoads)
      if (ld.getMemref() != inMem)
        return false;
    inElemTy = cast<MemRefType>(inMem.getType()).getElementType();
    outElemTy = cast<MemRefType>(outMem.getType()).getElementType();

    // Verify 3 chained divui/muli/subi coordinate decompositions from linear idx.
    // Match: q = divui(x, d), rem = subi(x, muli(q, d))
    auto matchDivRem = [&](Value x, Value &qOut, Value &remOut,
                           Value &dOut) -> bool {
      for (Operation *u : x.getUsers()) {
        auto div = dyn_cast<arith::DivUIOp>(u);
        if (!div || div->getBlock() != &body || div.getLhs() != x)
          continue;
        Value d = div.getRhs();
        auto dLd = d.getDefiningOp<LLVM::LoadOp>();
        if (!dLd || !isDerivedFromInit(dLd.getAddr()))
          continue;
        for (Operation *mu : div.getResult().getUsers()) {
          auto mul = dyn_cast<arith::MulIOp>(mu);
          if (!mul || mul->getBlock() != &body)
            continue;
          if (!((mul.getLhs() == div && mul.getRhs() == d) ||
                (mul.getRhs() == div && mul.getLhs() == d)))
            continue;
          for (Operation *su : mul.getResult().getUsers()) {
            auto sub = dyn_cast<arith::SubIOp>(su);
            if (!sub || sub->getBlock() != &body)
              continue;
            if (sub.getLhs() == x && sub.getRhs() == mul) {
              qOut = div;
              remOut = sub;
              dOut = d;
              return true;
            }
          }
        }
      }
      return false;
    };

    // Find linear i64 index = index_cast(start + iv * gridStride)
    Value linearIdx;
    for (Operation &op : body.without_terminator()) {
      if (auto ic = dyn_cast<arith::IndexCastOp>(op)) {
        if (ic.getType().isInteger(64) && ic.getIn().getType().isIndex()) {
          if (auto add = ic.getIn().getDefiningOp<arith::AddIOp>()) {
            if (add.getRhs().getDefiningOp<arith::MulIOp>() ||
                add.getLhs().getDefiningOp<arith::MulIOp>()) {
              linearIdx = ic;
              break;
            }
          }
        }
      }
    }
    if (!linearIdx)
      return false;
    Value t1, t2;
    if (!matchDivRem(linearIdx, t1, coordW, dimW))
      return false;
    if (!matchDivRem(t1, t2, coordH, dimH))
      return false;
    if (!matchDivRem(t2, coordN, coordC, dimC))
      return false;

    // Verify bilinear blend tree feeding outStore:
    //   out = (1 - fh) * ((1 - fw) * v00 + fw * v01) + fh * ((1 - fw) * v10 + fw * v11)
    auto stripExt = [](Value v) -> Value {
      if (auto ext = v.getDefiningOp<arith::ExtFOp>())
        return ext.getIn();
      return v;
    };
    Value outVal = outStore.getValue();
    if (auto tr = outVal.getDefiningOp<arith::TruncFOp>())
      outVal = tr.getIn();
    auto matchLerp = [](Value v, Value &aOut, Value &bOut,
                        Value &tOut) -> bool {
      auto add = v.getDefiningOp<emitc::AddOp>();
      if (!add)
        return false;
      auto m0 = add->getOperand(0).getDefiningOp<emitc::MulOp>();
      auto m1 = add->getOperand(1).getDefiningOp<emitc::MulOp>();
      if (!m0 || !m1)
        return false;
      auto checkOrder = [&](emitc::MulOp ma, emitc::MulOp mb) -> bool {
        for (int ia = 0; ia < 2; ++ia) {
          auto sub = ma->getOperand(ia).getDefiningOp<emitc::SubOp>();
          if (!sub || !matchPattern(sub->getOperand(0), m_OneFloat()))
            continue;
          Value t = sub->getOperand(1);
          for (int ib = 0; ib < 2; ++ib) {
            if (mb->getOperand(ib) == t) {
              aOut = ma->getOperand(1 - ia);
              bOut = mb->getOperand(1 - ib);
              tOut = t;
              return true;
            }
          }
        }
        return false;
      };
      return checkOrder(m0, m1) || checkOrder(m1, m0);
    };
    Value topVal, botVal;
    if (!matchLerp(outVal, topVal, botVal, fhVal))
      return false;
    Value v00, v01, v10, v11, fw1, fw2;
    if (!matchLerp(topVal, v00, v01, fw1) ||
        !matchLerp(botVal, v10, v11, fw2) || fw1 != fw2)
      return false;
    fwVal = fw1;
    auto ld00 = stripExt(v00).getDefiningOp<memref::LoadOp>();
    auto ld01 = stripExt(v01).getDefiningOp<memref::LoadOp>();
    auto ld10 = stripExt(v10).getDefiningOp<memref::LoadOp>();
    auto ld11 = stripExt(v11).getDefiningOp<memref::LoadOp>();
    if (!ld00 || !ld01 || !ld10 || !ld11)
      return false;

    // Decompose each load index as sum of 4 products: n*s0 + c*s1 + hi*s2 + wj*s3
    auto parseLoadIdx = [&](memref::LoadOp ld, Value &hiOut, Value &wjOut,
                            Value &s0O, Value &s1O, Value &s2O,
                            Value &s3O) -> bool {
      auto ic = ld.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
      if (!ic)
        return false;
      SmallVector<Value, 4> terms;
      std::function<void(Value)> collect = [&](Value v) {
        if (auto add = v.getDefiningOp<arith::AddIOp>()) {
          collect(add.getLhs());
          collect(add.getRhs());
        } else {
          terms.push_back(v);
        }
      };
      collect(ic.getIn());
      if (terms.size() != 4)
        return false;
      SmallVector<std::pair<Value, Value>, 4> other;
      for (Value t : terms) {
        auto mul = t.getDefiningOp<arith::MulIOp>();
        if (!mul)
          return false;
        Value a = mul.getLhs(), b = mul.getRhs();
        if (a == coordN)
          s0O = b;
        else if (b == coordN)
          s0O = a;
        else if (a == coordC)
          s1O = b;
        else if (b == coordC)
          s1O = a;
        else {
          auto aLd = a.getDefiningOp<LLVM::LoadOp>();
          auto bLd = b.getDefiningOp<LLVM::LoadOp>();
          if (bLd && isDerivedFromInit(bLd.getAddr()))
            other.emplace_back(a, b);
          else if (aLd && isDerivedFromInit(aLd.getAddr()))
            other.emplace_back(b, a);
          else
            return false;
        }
      }
      if (!s0O || !s1O || other.size() != 2)
        return false;
      hiOut = other[0].first;
      s2O = other[0].second;
      wjOut = other[1].first;
      s3O = other[1].second;
      return true;
    };
    Value h0a, w0a, s0a, s1a, s2a, s3a;
    Value h0b, w1b, s0b, s1b, s2b, s3b;
    Value h1c, w0c, s0c, s1c, s2c, s3c;
    Value h1d, w1d, s0d, s1d, s2d, s3d;
    if (!parseLoadIdx(ld00, h0a, w0a, s0a, s1a, s2a, s3a) ||
        !parseLoadIdx(ld01, h0b, w1b, s0b, s1b, s2b, s3b) ||
        !parseLoadIdx(ld10, h1c, w0c, s0c, s1c, s2c, s3c) ||
        !parseLoadIdx(ld11, h1d, w1d, s0d, s1d, s2d, s3d))
      return false;
    if (s0a != s0b || s0a != s0c || s0a != s0d || s1a != s1b || s1a != s1c ||
        s1a != s1d)
      return false;
    // Align (h, w) order in case other[0]/other[1] swapped.
    if (h0a != h0b) {
      std::swap(h0a, w0a);
      std::swap(s2a, s3a);
    }
    if (h0a != h0b) {
      std::swap(h0b, w1b);
      std::swap(s2b, s3b);
    }
    if (w0a != w0c) {
      std::swap(h1c, w0c);
      std::swap(s2c, s3c);
    }
    if (h1c != h1d) {
      std::swap(h1d, w1d);
      std::swap(s2d, s3d);
    }
    if (h0a != h0b || h1c != h1d || w0a != w0c || w1b != w1d || s2a != s2b ||
        s2a != s2c || s2a != s2d || s3a != s3b || s3a != s3c || s3a != s3d)
      return false;
    h0Val = h0a;
    h1Val = h1c;
    w0Val = w0a;
    w1Val = w1b;
    s0Val = s0a;
    s1Val = s1a;
    s2Val = s2a;
    s3Val = s3a;

    // Build map from emitc.variable -> its defining emitc.if in body.
    llvm::DenseMap<Value, emitc::IfOp> varToIf;
    for (Operation &op : body.without_terminator()) {
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        for (Region &r : br->getRegions()) {
          if (r.empty())
            continue;
          for (Operation &sub : r.front().without_terminator())
            if (auto asg = dyn_cast<emitc::AssignOp>(sub))
              varToIf[asg.getVar()] = br;
        }
      }
    }

    // Backward program slice inside `body`, stopping at `coord` and outside/setup vals.
    auto buildSlice = [&](ArrayRef<Value> roots, Value allowedCoord,
                          Value forbiddenCoord,
                          llvm::DenseSet<Operation *> &slice,
                          Value &dimInOut) -> bool {
      SmallVector<Value> work(roots.begin(), roots.end());
      llvm::DenseSet<Value> seen;
      while (!work.empty()) {
        Value v = work.pop_back_val();
        if (!v || !seen.insert(v).second)
          continue;
        if (v == forbiddenCoord || v == coordN || v == coordC || v == linearIdx)
          return false;
        if (v == allowedCoord || outer.isDefinedOutsideOfLoop(v))
          continue;
        Operation *def = v.getDefiningOp();
        if (!def)
          return false;
        if (def->getBlock() == &body) {
          slice.insert(def);
          if (auto var = dyn_cast<emitc::VariableOp>(def)) {
            auto it = varToIf.find(v);
            if (it == varToIf.end())
              return false;
            emitc::IfOp br = it->second;
            slice.insert(br);
            work.push_back(br->getOperand(0));
            for (Region &r : br->getRegions()) {
              if (r.empty())
                continue;
              for (Operation &sub : r.front().without_terminator()) {
                if (auto asg = dyn_cast<emitc::AssignOp>(sub)) {
                  if (asg.getVar() == v) {
                    slice.insert(&sub);
                    work.push_back(asg.getValue());
                  }
                }
              }
            }
          } else {
            for (Value opnd : def->getOperands())
              work.push_back(opnd);
          }
        } else if (def->getParentOp() &&
                   def->getParentOp()->getBlock() == &body &&
                   isa<emitc::IfOp>(def->getParentOp())) {
          slice.insert(def);
          for (Value opnd : def->getOperands())
            work.push_back(opnd);
        } else {
          return false;
        }
      }
      // Extract input dimension (dimIH / dimIW) from `add(ld, -1)` used in clamp.
      for (Operation *op : slice) {
        if (auto add = dyn_cast<arith::AddIOp>(op)) {
          APInt c;
          if (matchPattern(add.getRhs(), m_ConstantInt(&c)) &&
              c.getSExtValue() == -1) {
            if (auto ld = add.getLhs().getDefiningOp<LLVM::LoadOp>()) {
              if (isDerivedFromInit(ld.getAddr()))
                dimInOut = ld;
            }
          }
        }
      }
      return bool(dimInOut);
    };

    if (!buildSlice({w0Val, w1Val, fwVal}, coordW, coordH, wSliceOps, dimIW))
      return false;
    if (!buildSlice({h0Val, h1Val, fhVal}, coordH, coordW, hSliceOps, dimIH))
      return false;

    // Collect top-level struct LLVM::LoadOps needed in setup.
    llvm::DenseSet<Operation *> setupSet;
    for (Value v : {dimW, dimH, dimC, dimIW, dimIH, s0Val, s1Val, s2Val, s3Val}) {
      if (auto ld = v.getDefiningOp<LLVM::LoadOp>())
        setupSet.insert(ld);
    }
    for (Operation &op : body.without_terminator()) {
      if (auto ld = dyn_cast<LLVM::LoadOp>(op))
        if (isDerivedFromInit(ld.getAddr()))
          setupSet.insert(&op);
    }
    for (Operation &op : body.without_terminator())
      if (setupSet.contains(&op))
        setupLoads.push_back(&op);
    return true;
  }

  LogicalResult emitSlicedBody(CppEmitter &e,
                               const llvm::DenseSet<Operation *> &slice) {
    auto &os = e.ostream();
    Block &body = *innerLoop.getBody();
    for (Operation &op : body.without_terminator()) {
      if (!slice.contains(&op))
        continue;
      if (isa<LLVM::LoadOp>(op))
        continue; // already emitted in setupLoads
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        os << "if (" << e.getOrCreateName(br->getOperand(0)) << ") {\n";
        os.indent();
        {
          CppEmitter::Scope thenScope(e);
          for (Operation &sub : br.getThenRegion().front().without_terminator())
            if (slice.contains(&sub))
              if (failed(e.emitOperation(sub, true)))
                return failure();
        }
        os.unindent() << "}";
        if (!br.getElseRegion().empty()) {
          os << " else {\n";
          os.indent();
          {
            CppEmitter::Scope elseScope(e);
            for (Operation &sub :
                 br.getElseRegion().front().without_terminator())
              if (slice.contains(&sub))
                if (failed(e.emitOperation(sub, true)))
                  return failure();
          }
          os.unindent() << "}";
        }
        os << "\n";
        continue;
      }
      if (failed(e.emitOperation(op, true)))
        return failure();
    }
    return success();
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp outer) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };

    os << "{\n";
    os.indent();
    CppEmitter::Scope scope(e);
    if (emitInitInFast && failed(e.emitOperation(*initStore.getOperation(), true)))
      return failure();
    for (Operation *ld : setupLoads) {
      if (failed(e.emitOperation(*ld, true)))
        return failure();
      os << "(void)" << name(ld->getResult(0)) << ";\n";
    }
    os << "const size_t _sp_C = (size_t)" << name(dimC) << ";\n"
       << "const size_t _sp_ih = (size_t)" << name(dimIH) << ";\n"
       << "const size_t _sp_iw = (size_t)" << name(dimIW) << ";\n"
       << "const size_t _sp_oh = (size_t)" << name(dimH) << ";\n"
       << "const size_t _sp_ow = (size_t)" << name(dimW) << ";\n"
       << "const size_t _sp_s0 = (size_t)" << name(s0Val) << ";\n"
       << "const size_t _sp_s1 = (size_t)" << name(s1Val) << ";\n"
       << "const size_t _sp_s2 = (size_t)" << name(s2Val) << ";\n"
       << "const size_t _sp_s3 = (size_t)" << name(s3Val) << ";\n"
       << "const size_t _sp_tot = (size_t)" << name(totalCount) << ";\n"
       << "const size_t _sp_iplane = _sp_ih * _sp_iw;\n"
       << "const size_t _sp_oplane = _sp_oh * _sp_ow;\n"
       << "const bool _sp_fast = (_sp_C > 0 && _sp_iplane > 0 && _sp_iplane <= 4096) &&\n"
       << "    (_sp_oplane > 0 && _sp_oplane <= 4096 && _sp_ow <= 128) &&\n"
       << "    (_sp_s3 == 1 && _sp_s2 == _sp_iw) &&\n"
       << "    ((_sp_tot % _sp_oplane) == 0);\n"
       << "if (_sp_fast) {\n";
    os.indent();
    os << "const size_t _sp_nplanes = _sp_tot / _sp_oplane;\n"
       << "if ((size_t)taskIdX >= _sp_nplanes) return;\n"
       << "__nram__ float _sp_in[4096], _sp_out[4096], _sp_hrow[4096], _sp_vt0[64], _sp_vt1[64];\n";
    if (!inElemTy.isF32() || !outElemTy.isF32())
      os << "__nram__ " << nramElem(!inElemTy.isF32() ? inElemTy : outElemTy)
         << " _sp_pk[4096];\n";
    os << "__nram__ size_t _sp_w0[128], _sp_w1[128];\n"
       << "__nram__ float _sp_fw[128];\n"
       << "for (size_t _w = 0; _w < _sp_ow; ++_w) {\n";
    os.indent();
    {
      CppEmitter::Scope wScope(e);
      os << "const int64_t " << name(coordW) << " = (int64_t)_w;\n";
      if (failed(emitSlicedBody(e, wSliceOps)))
        return failure();
      os << "_sp_w0[_w] = (size_t)" << name(w0Val) << ";\n"
         << "_sp_w1[_w] = (size_t)" << name(w1Val) << ";\n"
         << "_sp_fw[_w] = (float)" << name(fwVal) << ";\n";
    }
    os.unindent() << "}\n"
       << "const uint32_t _sp_iw_pad = (uint32_t)((_sp_iplane + 63) & ~63UL);\n"
       << "const uint32_t _sp_ow_pad = (uint32_t)((_sp_oplane + 63) & ~63UL);\n"
       << "(void)_sp_iw_pad; (void)_sp_ow_pad;\n"
       << "const bool _sp_sep = (_sp_ih <= 64 && _sp_oh <= 64 && _sp_ow <= 64);\n"
       << "for (size_t _pl = (size_t)taskIdX; _pl < _sp_nplanes; _pl += (size_t)taskDimX) {\n";
    os.indent();
    os << "const size_t _n = _pl / _sp_C;\n"
       << "const size_t _c = _pl % _sp_C;\n"
       << "const size_t _ibase = _n * _sp_s0 + _c * _sp_s1;\n";
    if (inElemTy.isF32()) {
      os << "__memcpy(_sp_in, " << name(inMem)
         << " + _ibase, (uint32_t)_sp_iplane * sizeof(float), GDRAM2NRAM);\n";
    } else {
      os << "__memcpy(_sp_pk, " << name(inMem)
         << " + _ibase, (uint32_t)_sp_iplane * sizeof(*" << name(inMem)
         << "), GDRAM2NRAM);\n"
         << toF32Fn(inElemTy) << "(_sp_in, _sp_pk, _sp_iw_pad);\n";
    }
    os << "if (_sp_sep) {\n";
    os.indent();
    os << "for (size_t _w = 0; _w < _sp_ow; ++_w) {\n"
       << "  const float _fw = _sp_fw[_w];\n"
       << "  const float _omw = 1.0f - _fw;\n"
       << "  const size_t _x0 = _sp_w0[_w], _x1 = _sp_w1[_w];\n"
       << "  for (size_t _ih = 0; _ih < _sp_ih; ++_ih) {\n"
       << "    const float *_ri = _sp_in + _ih * _sp_iw;\n"
       << "    _sp_hrow[_ih * 64 + _w] = _omw * _ri[_x0] + _fw * _ri[_x1];\n"
       << "  }\n"
       << "}\n"
       << "for (size_t _h = 0; _h < _sp_oh; ++_h) {\n";
    os.indent();
    {
      CppEmitter::Scope hScope(e);
      os << "const int64_t " << name(coordH) << " = (int64_t)_h;\n";
      if (failed(emitSlicedBody(e, hSliceOps)))
        return failure();
      os << "const float _fh = (float)" << name(fhVal) << ";\n"
         << "__bang_mul_scalar(_sp_vt0, _sp_hrow + (size_t)" << name(h0Val)
         << " * 64, 1.0f - _fh, 64);\n"
         << "__bang_mul_scalar(_sp_vt1, _sp_hrow + (size_t)" << name(h1Val)
         << " * 64, _fh, 64);\n"
         << "__bang_add(_sp_out + _h * 64, _sp_vt0, _sp_vt1, 64);\n";
    }
    os.unindent() << "}\n";
    if (outElemTy.isF32()) {
      os << "if (_sp_oh == 1) __memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_out, (uint32_t)(_sp_ow * sizeof(float)), NRAM2GDRAM);\n"
         << "else __memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_out, (uint32_t)(_sp_ow * sizeof(float)), NRAM2GDRAM, (uint32_t)(_sp_ow * sizeof(float)), 64 * sizeof(float), (uint32_t)(_sp_oh - 1));\n";
    } else {
      os << fromF32Fn(outElemTy) << "(_sp_pk, _sp_out, (uint32_t)(_sp_oh * 64));\n"
         << "if (_sp_oh == 1) __memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_pk, (uint32_t)(_sp_ow * sizeof(*"
         << name(outMem) << ")), NRAM2GDRAM);\n"
         << "else __memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_pk, (uint32_t)(_sp_ow * sizeof(*"
         << name(outMem) << ")), NRAM2GDRAM, (uint32_t)(_sp_ow * sizeof(*"
         << name(outMem) << ")), 64 * sizeof(*" << name(outMem)
         << "), (uint32_t)(_sp_oh - 1));\n";
    }
    os.unindent() << "} else {\n";
    os.indent();
    os << "for (size_t _h = 0; _h < _sp_oh; ++_h) {\n";
    os.indent();
    {
      CppEmitter::Scope hScope2(e);
      os << "const int64_t " << name(coordH) << " = (int64_t)_h;\n";
      if (failed(emitSlicedBody(e, hSliceOps)))
        return failure();
      os << "const float _fh = (float)" << name(fhVal) << ";\n"
         << "const float _omh = 1.0f - _fh;\n"
         << "const float *_r0 = _sp_in + (size_t)" << name(h0Val)
         << " * _sp_iw;\n"
         << "const float *_r1 = _sp_in + (size_t)" << name(h1Val)
         << " * _sp_iw;\n"
         << "float *_or = _sp_out + _h * _sp_ow;\n"
         << "for (size_t _w = 0; _w < _sp_ow; ++_w) {\n"
         << "  const float _fw = _sp_fw[_w];\n"
         << "  const float _omw = 1.0f - _fw;\n"
         << "  const size_t _x0 = _sp_w0[_w], _x1 = _sp_w1[_w];\n"
         << "  const float _top = _omw * _r0[_x0] + _fw * _r0[_x1];\n"
         << "  const float _bot = _omw * _r1[_x0] + _fw * _r1[_x1];\n"
         << "  _or[_w] = _omh * _top + _fh * _bot;\n"
         << "}\n";
    }
    os.unindent() << "}\n";
    if (outElemTy.isF32()) {
      os << "__memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_out, (uint32_t)_sp_oplane * sizeof(float), NRAM2GDRAM);\n";
    } else {
      os << fromF32Fn(outElemTy) << "(_sp_pk, _sp_out, _sp_ow_pad);\n"
         << "__memcpy(" << name(outMem)
         << " + _pl * _sp_oplane, _sp_pk, (uint32_t)_sp_oplane * sizeof(*"
         << name(outMem) << "), NRAM2GDRAM);\n";
    }
    os.unindent() << "}\n";
    os.unindent() << "}\n"
       << "return;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
    return success();
  }
};

// General 64-lane SIMT-to-SIMD whole-region vectorizer with LICM and
// 4-entry FIFO vector load cache. Vectorizes any 64-lane region whose control
// flow (emitc.if conditions, scf.for bounds) is uniform across all 64 lanes
// and whose lane-varying memory accesses are affine `base + lane * stride`.
// Supports both:
//   - Mode A: explicit `scf.for lane = 0..64` (e.g. blockDim.x == 64 kernels)
//   - Mode B: `CUDA2BANG_FUSE_Y=1` with `rowsY == 64` (channel-coalesced Y)
struct UniformLaneVectorize {
  bool isFuseAxis = false;
  StringRef fuseAxis;
  Value coordVal, baseVal, limitVal;
  bool unsignedGuard = false;
  emitc::IfOp outerGuard;
  Block *vecBody = nullptr;
  SmallVector<Operation *> preGuardOps;

  llvm::DenseSet<Value> uniformVals, affineVals, vecVals;
  llvm::DenseMap<Value, int64_t> promotedAllocas; // memref -> static size K
  bool hasExp = false;

  static bool isFloatMemref(Value mem) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity())
      return false;
    Type t = mr.getElementType();
    return t.isF32() || t.isF16() || t.isBF16();
  }

  static bool isLocalF32Memref(Value mem, int64_t &numElems) {
    auto mr = dyn_cast<MemRefType>(mem.getType());
    if (!mr || mr.getRank() != 1 || mr.getMemorySpaceAsInt() != 5 ||
        !mr.getElementType().isF32() || !mr.hasStaticShape())
      return false;
    numElems = mr.getShape()[0];
    return numElems > 0 && numElems <= 64;
  }

  static bool isIntCast(Operation &op) {
    return isa<UnrealizedConversionCastOp, arith::IndexCastOp, emitc::CastOp,
               arith::ExtSIOp, arith::ExtUIOp>(op) &&
           op.getNumOperands() == 1 && op.getNumResults() == 1 &&
           op.getOperand(0).getType().isIntOrIndex() &&
           op.getResult(0).getType().isIntOrIndex();
  }

  bool analyzeRegion(Block *blk,
                     llvm::function_ref<bool(Value)> isOutsideUniform) {
    // Seed uniform values & coordVal.
    affineVals.insert(coordVal);

    auto isUnif = [&](Value v) {
      return isOutsideUniform(v) || uniformVals.contains(v);
    };
    auto isAff = [&](Value v) { return affineVals.contains(v); };
    auto isVec = [&](Value v) { return vecVals.contains(v); };

    // Collect all ops inside blk (pre-order) and iterate to fixed point.
    bool ok = true;
    unsigned vecStores = 0;
    for (int iter = 0; iter < 4; ++iter) {
      bool changed = false;
      ok = true;
      vecStores = 0;
      std::function<bool(Block &)> walkBlk = [&](Block &b) -> bool {
        for (Operation &op : b.without_terminator()) {
          if (auto br = dyn_cast<emitc::IfOp>(op)) {
            if (!isUnif(br->getOperand(0)))
              return false;
            if (!br.getThenRegion().empty()) {
              if (!llvm::hasSingleElement(br.getThenRegion()) ||
                  !walkBlk(br.getThenRegion().front()))
                return false;
            }
            if (!br.getElseRegion().empty()) {
              if (!llvm::hasSingleElement(br.getElseRegion()) ||
                  !walkBlk(br.getElseRegion().front()))
                return false;
            }
            continue;
          }
          if (auto loop = dyn_cast<scf::ForOp>(op)) {
            if (!isUnif(loop.getLowerBound()) ||
                !isUnif(loop.getUpperBound()) || !isUnif(loop.getStep()))
              return false;
            if (uniformVals.insert(loop.getInductionVar()).second)
              changed = true;
            for (auto [ia, init, res] :
                 llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs(),
                           loop.getResults())) {
              if (isVec(init) || isVec(ia) || isVec(res)) {
                if (!ia.getType().isF32())
                  return false;
                if (vecVals.insert(ia).second) changed = true;
                if (vecVals.insert(res).second) changed = true;
              } else if (isUnif(init)) {
                if (uniformVals.insert(ia).second) changed = true;
                if (uniformVals.insert(res).second) changed = true;
              }
            }
            if (!walkBlk(*loop.getBody()))
              return false;
            auto yld = cast<scf::YieldOp>(loop.getBody()->getTerminator());
            for (auto [ia, yv, res] :
                 llvm::zip(loop.getRegionIterArgs(), yld.getOperands(),
                           loop.getResults())) {
              if (isVec(yv)) {
                if (!ia.getType().isF32())
                  return false;
                uniformVals.erase(ia);
                uniformVals.erase(res);
                if (vecVals.insert(ia).second) changed = true;
                if (vecVals.insert(res).second) changed = true;
              } else if (!isUnif(yv)) {
                return false;
              }
            }
            continue;
          }
          if (op.getNumRegions() || isa<memref::AtomicRMWOp, LLVM::StoreOp>(op))
            return false;
          if (auto var = dyn_cast<emitc::VariableOp>(op)) {
            if (!isVec(var.getResult())) {
              if (uniformVals.insert(var.getResult()).second)
                changed = true;
            }
            continue;
          }
          if (auto asg = dyn_cast<emitc::AssignOp>(op)) {
            Value v = asg.getValue(), dst = asg.getVar();
            if (isVec(v)) {
              if (!dst.getType().isF32())
                return false;
              uniformVals.erase(dst);
              if (vecVals.insert(dst).second)
                changed = true;
            } else if (!isUnif(v)) {
              return false;
            }
            continue;
          }
          if (auto ld = dyn_cast<memref::LoadOp>(op)) {
            if (ld.getIndices().size() != 1)
              return false;
            Value mem = ld.getMemref(), idx = ld.getIndices()[0];
            int64_t locK = 0;
            if (isLocalF32Memref(mem, locK)) {
              if (!isUnif(idx))
                return false;
              if (promotedAllocas.count(mem) || isVec(ld)) {
                promotedAllocas[mem] = locK;
                uniformVals.erase(ld);
                if (vecVals.insert(ld).second) changed = true;
              } else {
                if (uniformVals.insert(ld).second) changed = true;
              }
              continue;
            }
            if (isUnif(mem) && isUnif(idx)) {
              if (uniformVals.insert(ld).second) changed = true;
              continue;
            }
            if (isUnif(mem) && isAff(idx) && isFloatMemref(mem)) {
              if (vecVals.insert(ld).second) changed = true;
              continue;
            }
            return false;
          }
          if (auto st = dyn_cast<memref::StoreOp>(op)) {
            if (st.getIndices().size() != 1)
              return false;
            Value mem = st.getMemRef(), idx = st.getIndices()[0],
                  val = st.getValue();
            int64_t locK = 0;
            if (isLocalF32Memref(mem, locK)) {
              if (!isUnif(idx))
                return false;
              if (isVec(val) || promotedAllocas.count(mem)) {
                if (!promotedAllocas.count(mem)) {
                  promotedAllocas[mem] = locK;
                  changed = true;
                }
              } else if (!isUnif(val)) {
                return false;
              }
              continue;
            }
            if (isUnif(mem) && isAff(idx) && isFloatMemref(mem) &&
                (isVec(val) || isUnif(val))) {
              ++vecStores;
              continue;
            }
            return false;
          }
          if (isIntCast(op)) {
            Value s = op.getOperand(0), d = op.getResult(0);
            if (isAff(s)) {
              if (affineVals.insert(d).second) changed = true;
            } else if (isUnif(s)) {
              if (uniformVals.insert(d).second) changed = true;
            } else {
              return false;
            }
            continue;
          }
          if (isa<arith::AddIOp, arith::SubIOp>(op)) {
            Value a = op.getOperand(0), b = op.getOperand(1),
                  d = op.getResult(0);
            if ((isAff(a) || isUnif(a)) && (isAff(b) || isUnif(b))) {
              if (isAff(a) || isAff(b)) {
                if (affineVals.insert(d).second) changed = true;
              } else {
                if (uniformVals.insert(d).second) changed = true;
              }
              continue;
            }
            return false;
          }
          if (auto mul = dyn_cast<arith::MulIOp>(op)) {
            Value a = mul.getLhs(), b = mul.getRhs(), d = mul.getResult();
            if (isUnif(a) && isUnif(b)) {
              if (uniformVals.insert(d).second) changed = true;
              continue;
            }
            if ((isAff(a) && isUnif(b)) || (isUnif(a) && isAff(b))) {
              if (affineVals.insert(d).second) changed = true;
              continue;
            }
            return false;
          }
          if (isa<arith::ExtFOp, arith::TruncFOp>(op)) {
            Value s = op.getOperand(0), d = op.getResult(0);
            if (isVec(s)) {
              if (vecVals.insert(d).second) changed = true;
            } else if (isUnif(s)) {
              if (uniformVals.insert(d).second) changed = true;
            } else {
              return false;
            }
            continue;
          }
          if (auto sel = dyn_cast<arith::SelectOp>(op)) {
            if (!isUnif(sel.getCondition()))
              return false;
            Value t = sel.getTrueValue(), f = sel.getFalseValue(),
                  d = sel.getResult();
            if (isVec(t) || isVec(f)) {
              if (!d.getType().isF32() || (!isVec(t) && !isUnif(t)) ||
                  (!isVec(f) && !isUnif(f)))
                return false;
              uniformVals.erase(d);
              if (vecVals.insert(d).second) changed = true;
            } else if (isUnif(t) && isUnif(f)) {
              if (uniformVals.insert(d).second) changed = true;
            } else {
              return false;
            }
            continue;
          }
          if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(op)) {
            Value a = op.getOperand(0), b = op.getOperand(1),
                  d = op.getResult(0);
            if (isVec(a) || isVec(b)) {
              if (!d.getType().isF32() || (!isVec(a) && !isUnif(a)) ||
                  (!isVec(b) && !isUnif(b)))
                return false;
              uniformVals.erase(d);
              if (vecVals.insert(d).second) changed = true;
            } else if (isUnif(a) && isUnif(b)) {
              if (uniformVals.insert(d).second) changed = true;
            } else {
              return false;
            }
            continue;
          }
          if (auto call = dyn_cast<emitc::CallOp>(op)) {
            if (call->getNumOperands() == 1 && call->getNumResults() == 1 &&
                isVec(call->getOperand(0))) {
              if (!call.getResult(0).getType().isF32())
                return false;
              if (call.getCallee() == "-") {
                if (vecVals.insert(call.getResult(0)).second) changed = true;
                continue;
              }
              if (call.getCallee() == "__cn_scalar_exp_f32") {
                hasExp = true;
                if (vecVals.insert(call.getResult(0)).second) changed = true;
                continue;
              }
              return false;
            }
            if (llvm::all_of(call->getOperands(), isUnif)) {
              for (Value r : call->getResults())
                if (uniformVals.insert(r).second) changed = true;
              continue;
            }
            return false;
          }
          // Any other pure uniform op (LLVM::GEPOp, LLVM::LoadOp, arith cmp/bit, etc.)
          if (llvm::all_of(op.getOperands(), isUnif)) {
            for (Value r : op.getResults())
              if (uniformVals.insert(r).second) changed = true;
            continue;
          }
          return false;
        }
        return true;
      };
      ok = walkBlk(*blk);
      if (!ok)
        return false;
      if (!changed)
        break;
    }
    return ok && vecStores > 0;
  }

  bool matchLoop(scf::ForOp loop) {
    APInt ub;
    if (loop.getNumResults() != 0 ||
        !loop.getInductionVar().getType().isIndex() ||
        !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !FloatTile::isUnit(loop.getStep()) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) ||
        ub.getSExtValue() != 64)
      return false;
    isFuseAxis = false;
    Value iv = loop.getInductionVar();
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (outerGuard)
        return false;
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        outerGuard = br;
      } else {
        preGuardOps.push_back(&op);
      }
    }
    if (!outerGuard || !outerGuard.getElseRegion().empty() ||
        !llvm::hasSingleElement(outerGuard.getThenRegion()))
      return false;
    auto cmp = outerGuard->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || !loop.isDefinedOutsideOfLoop(cmp.getRhs()))
      return false;
    auto pred = cmp.getPredicate();
    if (pred != arith::CmpIPredicate::slt && pred != arith::CmpIPredicate::ult)
      return false;
    unsignedGuard = (pred == arith::CmpIPredicate::ult);
    limitVal = cmp.getRhs();
    coordVal = cmp.getLhs();
    auto add = coordVal.getDefiningOp<arith::AddIOp>();
    if (!add || !loop.isDefinedOutsideOfLoop(add.getLhs()) ||
        StridedLaneMap::stripCasts(add.getRhs()) != iv)
      return false;
    baseVal = add.getLhs();

    // Verify all preGuardOps only compute coordVal, affine multiples of coordVal, and cmp.
    affineVals.insert(coordVal);
    for (Operation *op : preGuardOps) {
      if (op == cmp.getOperation() || op == add.getOperation())
        continue;
      if (isIntCast(*op)) {
        Value s = op->getOperand(0);
        if (StridedLaneMap::stripCasts(s) == iv)
          continue;
        if (affineVals.contains(s)) {
          affineVals.insert(op->getResult(0));
          continue;
        }
        return false;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(op)) {
        if ((affineVals.contains(mul.getLhs()) &&
             loop.isDefinedOutsideOfLoop(mul.getRhs())) ||
            (affineVals.contains(mul.getRhs()) &&
             loop.isDefinedOutsideOfLoop(mul.getLhs()))) {
          affineVals.insert(mul.getResult());
          continue;
        }
        return false;
      }
      return false;
    }
    vecBody = &outerGuard.getThenRegion().front();
    return analyzeRegion(vecBody, [&](Value v) {
      return loop.isDefinedOutsideOfLoop(v) && !affineVals.contains(v);
    });
  }

  bool matchFuseAxis(gpu::GPUFuncOp fn, StringRef axis) {
    if (!llvm::hasSingleElement(fn.getBlocks()))
      return false;
    Block &blk = fn.getBlocks().front();
    if (!isa<gpu::ReturnOp>(blk.getTerminator()) || blk.getOperations().size() < 2)
      return false;
    outerGuard = dyn_cast<emitc::IfOp>(*blk.getTerminator()->getPrevNode());
    if (!outerGuard || !outerGuard.getElseRegion().empty() ||
        !llvm::hasSingleElement(outerGuard.getThenRegion()))
      return false;
    isFuseAxis = true;
    fuseAxis = axis;
    for (BlockArgument arg : fn.getArguments())
      uniformVals.insert(arg);
    Value bidAxis;
    for (Operation &op : blk.without_terminator()) {
      if (&op == outerGuard.getOperation())
        break;
      if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
        if (bid.getDimension() == axis) {
          if (bidAxis)
            return false;
          bidAxis = bid;
          affineVals.insert(bid);
        } else {
          preGuardOps.push_back(&op);
          uniformVals.insert(bid);
        }
        continue;
      }
      if (isIntCast(op) && affineVals.contains(op.getOperand(0))) {
        affineVals.insert(op.getResult(0));
        preGuardOps.push_back(&op);
        continue;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(op)) {
        if ((affineVals.contains(mul.getLhs()) &&
             uniformVals.contains(mul.getRhs())) ||
            (affineVals.contains(mul.getRhs()) &&
             uniformVals.contains(mul.getLhs()))) {
          affineVals.insert(mul.getResult());
          preGuardOps.push_back(&op);
          continue;
        }
      }
      if (op.getNumResults() == 1 &&
          op.getResult(0) == outerGuard->getOperand(0))
        continue;
      if (llvm::any_of(op.getOperands(),
                       [&](Value v) { return affineVals.contains(v); }))
        return false;
      preGuardOps.push_back(&op);
      for (Value r : op.getResults())
        uniformVals.insert(r);
    }
    if (!bidAxis)
      return false;
    auto cmp = outerGuard->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || !affineVals.contains(cmp.getLhs()) ||
        !uniformVals.contains(cmp.getRhs()))
      return false;
    auto pred = cmp.getPredicate();
    if (pred != arith::CmpIPredicate::slt && pred != arith::CmpIPredicate::ult)
      return false;
    unsignedGuard = (pred == arith::CmpIPredicate::ult);
    coordVal = cmp.getLhs();
    limitVal = cmp.getRhs();
    baseVal = bidAxis;
    vecBody = &outerGuard.getThenRegion().front();
    return analyzeRegion(vecBody, [&](Value v) {
      return uniformVals.contains(v);
    });
  }

  LogicalResult emitBody(CppEmitter &e, Operation *ownerOp) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };

    llvm::DenseMap<Value, std::pair<std::string, std::string>> aff;
    unsigned affId = 0;
    auto bindAff = [&](Value v, const std::string &bExpr,
                       const std::string &sExpr) {
      std::string bn = "_ab_" + std::to_string(++affId);
      std::string sn = "_as_" + std::to_string(affId);
      os << "const int64_t " << bn << " = " << bExpr << ";\n"
         << "const int64_t " << sn << " = " << sExpr << ";\n"
         << "(void)" << bn << "; (void)" << sn << ";\n";
      aff[v] = {bn, sn};
    };

    os << "__nram__ float _uv_t0[64], _uv_t1[64], _uv_t2[64];\n"
       << "__nram__ float _lc_val[4][64];\n"
       << "const void *_lc_ptr[4] = {nullptr, nullptr, nullptr, nullptr};\n"
       << "int64_t _lc_stride[4] = {0, 0, 0, 0};\n"
       << "int _lc_next = 0;\n"
       << "__nram__ half _uv_pk16[64];\n"
       << "__nram__ __bang_bfloat16 _uv_pkbf[64];\n"
       << "(void)_uv_t0; (void)_uv_t1; (void)_uv_t2; (void)_lc_val; (void)_lc_ptr; (void)_lc_stride; (void)_lc_next;\n"
       << "(void)_uv_pk16; (void)_uv_pkbf;\n";
    if (hasExp)
      os << "__nram__ int32_t _uv_ki[64];\n";

    // Declare promoted local allocas as [K][64].
    llvm::DenseMap<Value, std::string> locNames;
    unsigned locId = 0;
    for (auto &kv : promotedAllocas) {
      std::string ln = "_uv_loc_" + std::to_string(++locId);
      os << "__nram__ float " << ln << "[" << kv.second << "][64];\n";
      locNames[kv.first] = ln;
    }

    // Bind coordVal and any preGuardOps affine multiples.
    if (isFuseAxis) {
      std::string baseExpr =
          fuseAxis == "X" ? "(int64_t)taskIdX * 64LL" : "(int64_t)taskIdY * 64LL";
      bindAff(baseVal, baseExpr, "1LL");
      for (Operation *op : preGuardOps) {
        if (op->getNumResults() != 1)
          continue;
        Value r = op->getResult(0);
        if (!affineVals.contains(r) || aff.count(r))
          continue;
        if (isIntCast(*op) && aff.count(op->getOperand(0))) {
          aff[r] = aff[op->getOperand(0)];
        } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
          Value a = mul.getLhs(), b = mul.getRhs();
          if (aff.count(a))
            bindAff(r, aff[a].first + " * (int64_t)" + name(b).str(),
                    aff[a].second + " * (int64_t)" + name(b).str());
          else if (aff.count(b))
            bindAff(r, aff[b].first + " * (int64_t)" + name(a).str(),
                    aff[b].second + " * (int64_t)" + name(a).str());
        }
      }
    } else {
      bindAff(coordVal, "(int64_t)" + name(baseVal).str(), "1LL");
      for (Operation *op : preGuardOps) {
        if (op->getNumResults() != 1)
          continue;
        Value r = op->getResult(0);
        if (!affineVals.contains(r) || aff.count(r))
          continue;
        if (isIntCast(*op) && aff.count(op->getOperand(0))) {
          aff[r] = aff[op->getOperand(0)];
        } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
          Value a = mul.getLhs(), b = mul.getRhs();
          if (aff.count(a))
            bindAff(r, aff[a].first + " * (int64_t)" + name(b).str(),
                    aff[a].second + " * (int64_t)" + name(b).str());
          else if (aff.count(b))
            bindAff(r, aff[b].first + " * (int64_t)" + name(a).str(),
                    aff[b].second + " * (int64_t)" + name(a).str());
        }
      }
    }

    auto emitVecLoad = [&](memref::LoadOp ld, StringRef dstBuf,
                           const std::string &bExpr, const std::string &sExpr,
                           bool useFifoCache, StringRef noAliasVar) {
      Type t = ld.getType();
      auto ptr = name(ld.getMemref());
      auto emitRawLoad = [&]() {
        if (t.isF32()) {
          os << "if (" << sExpr << " == 1) __memcpy(" << dstBuf << ", " << ptr
             << " + " << bExpr << ", 64 * sizeof(float), GDRAM2NRAM);\n"
             << "else if (" << sExpr << " > 0 && " << sExpr
             << " <= 0x1fffffff) __memcpy(" << dstBuf << ", " << ptr << " + "
             << bExpr << ", sizeof(float), GDRAM2NRAM, sizeof(float), (int32_t)("
             << sExpr << " * (int64_t)sizeof(float)), 63);\n"
             << "else for (int _l = 0; _l < 64; ++_l) " << dstBuf
             << "[_l] = " << ptr << "[" << bExpr << " + _l * " << sExpr << "];\n";
        } else {
          StringRef pk = t.isF16() ? "_uv_pk16" : "_uv_pkbf";
          os << "if (" << sExpr << " == 1) {\n"
             << "  __memcpy(" << pk << ", " << ptr << " + " << bExpr
             << ", 64 * sizeof(" << nramElem(t) << "), GDRAM2NRAM);\n"
             << "  " << toF32Fn(t) << "(" << dstBuf << ", " << pk << ", 64);\n"
             << "} else if (" << sExpr << " > 0 && " << sExpr
             << " <= 0x1fffffff) {\n"
             << "  __memcpy(" << pk << ", " << ptr << " + " << bExpr
             << ", sizeof(" << nramElem(t) << "), GDRAM2NRAM, sizeof("
             << nramElem(t) << "), (int32_t)(" << sExpr
             << " * (int64_t)sizeof(" << nramElem(t) << ")), 63);\n"
             << "  " << toF32Fn(t) << "(" << dstBuf << ", " << pk << ", 64);\n"
             << "} else for (int _l = 0; _l < 64; ++_l) " << dstBuf
             << "[_l] = (float)" << ptr << "[" << bExpr << " + _l * " << sExpr
             << "];\n";
        }
      };
      if (useFifoCache) {
        os << "{\n";
        os.indent();
        os << "const void *_lp = (const void *)(" << ptr << " + " << bExpr
           << ");\n"
           << "const int64_t _ls = (int64_t)(" << sExpr << ");\n"
           << "int _lh = -1;\n"
           << "if (" << noAliasVar << " && _ls > 0) {\n"
           << "  for (int _li = 0; _li < 4; ++_li) if (_lc_ptr[_li] == _lp && _lc_stride[_li] == _ls) { _lh = _li; break; }\n"
           << "}\n"
           << "if (_lh >= 0) {\n"
           << "  __memcpy(" << dstBuf << ", _lc_val[_lh], 64 * sizeof(float), NRAM2NRAM);\n"
           << "} else {\n";
        os.indent();
        emitRawLoad();
        os << "if (" << noAliasVar << " && _ls > 0) {\n"
           << "  __memcpy(_lc_val[_lc_next], " << dstBuf
           << ", 64 * sizeof(float), NRAM2NRAM);\n"
           << "  _lc_ptr[_lc_next] = _lp;\n"
           << "  _lc_stride[_lc_next] = _ls;\n"
           << "  _lc_next = (_lc_next + 1) & 3;\n"
           << "}\n";
        os.unindent() << "}\n";
        os.unindent() << "}\n";
      } else {
        emitRawLoad();
      }
    };

    llvm::DenseSet<Operation *> hoistedLoads;
    bool inCachedLoop = false;
    llvm::DenseSet<Value> cachedLoopReadOnlyMems;
    std::string cachedLoopNoAlias;
    // Active 2-D strip-mined stream buffer state (for BT=64 time/row loops).
    bool inStreamLoop = false;
    memref::StoreOp streamDstStore;
    llvm::DenseMap<Operation *, int64_t> streamSrcLoadTap;

    // Helper: check if `val` is invariant to `loop` (allowing read-only
    // LLVM::LoadOps from struct allocas defined outside `loop`).
    std::function<bool(Value, scf::ForOp)> isInvToLoop =
        [&](Value v, scf::ForOp loop) -> bool {
      if (loop.isDefinedOutsideOfLoop(v))
        return true;
      Operation *def = v.getDefiningOp();
      if (!def || def->getNumRegions() > 0)
        return false;
      if (auto ld = dyn_cast<LLVM::LoadOp>(def))
        return loop.isDefinedOutsideOfLoop(ld.getAddr()) && !ld.getVolatile_();
      if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::IndexCastOp,
              emitc::CastOp, arith::ExtSIOp, arith::ExtUIOp>(def))
        return llvm::all_of(def->getOperands(),
                            [&](Value opnd) { return isInvToLoop(opnd, loop); });
      return false;
    };

    // Helper: decompose an index expression inside `loop` into
    //   constBaseTerms + (rowOff + iv + tapConst) * rowStep + laneTerm
    // Returns true if `iv` enters linearly through a single MulIOp(_, rowStep).
    struct StreamIdxInfo {
      Value rowOff;       // loop-invariant offset added to iv (may be null)
      Value rowStep;      // loop-invariant row stride (may be LLVM::LoadOp inside loop)
      int64_t tapConst = 0;
      SmallVector<Value, 3> constTerms; // loop-invariant additive terms (non-affine)
      Value laneTerm;     // affine lane term (c * laneStride)
    };
    auto parseStreamIdx = [&](Value idx, scf::ForOp loop,
                              StreamIdxInfo &out) -> bool {
      Value p = idx;
      if (auto ic = p.getDefiningOp<arith::IndexCastOp>())
        p = ic.getIn();
      SmallVector<Value, 4> terms;
      std::function<void(Value)> collectSum = [&](Value v) {
        if (auto add = v.getDefiningOp<arith::AddIOp>()) {
          collectSum(add.getLhs());
          collectSum(add.getRhs());
        } else {
          terms.push_back(v);
        }
      };
      collectSum(p);
      Value iv = loop.getInductionVar();
      auto parseIvLinear = [&](Value v, Value &offOut,
                               int64_t &constOut) -> bool {
        SmallVector<Value, 4> pts;
        std::function<void(Value)> col = [&](Value x) {
          if (auto a = x.getDefiningOp<arith::AddIOp>()) {
            col(a.getLhs());
            col(a.getRhs());
          } else {
            pts.push_back(x);
          }
        };
        col(v);
        bool sawIv = false;
        offOut = Value();
        constOut = 0;
        for (Value pt : pts) {
          if (StridedLaneMap::stripCasts(pt) == iv) {
            if (sawIv) return false;
            sawIv = true;
          } else {
            APInt c;
            if (matchPattern(pt, m_ConstantInt(&c))) {
              constOut += c.getSExtValue();
            } else if (isInvToLoop(pt, loop)) {
              if (offOut) return false;
              offOut = pt;
            } else {
              return false;
            }
          }
        }
        return sawIv;
      };
      for (Value t : terms) {
        if (affineVals.contains(t)) {
          if (out.laneTerm) return false;
          out.laneTerm = t;
          continue;
        }
        if (isInvToLoop(t, loop)) {
          out.constTerms.push_back(t);
          continue;
        }
        if (auto mul = t.getDefiningOp<arith::MulIOp>()) {
          if (out.rowStep) return false;
          Value a = mul.getLhs(), b = mul.getRhs();
          if (isInvToLoop(b, loop) &&
              parseIvLinear(a, out.rowOff, out.tapConst)) {
            out.rowStep = b;
            continue;
          }
          if (isInvToLoop(a, loop) &&
              parseIvLinear(b, out.rowOff, out.tapConst)) {
            out.rowStep = a;
            continue;
          }
        }
        return false;
      }
      return out.rowStep && out.laneTerm;
    };

    // Emit any loop-invariant value (emitting its inside-loop LLVM::LoadOp/MulIOp
    // into a fresh scoped temp expression).
    std::function<std::string(Value, scf::ForOp)> emitInvExpr =
        [&](Value v, scf::ForOp loop) -> std::string {
      if (loop.isDefinedOutsideOfLoop(v))
        return "(int64_t)" + name(v).str();
      Operation *def = v.getDefiningOp();
      if (auto ld = dyn_cast<LLVM::LoadOp>(def)) {
        std::string tmp = "_ivl_" + std::to_string(++affId);
        os << "const int64_t " << tmp << " = *(const int64_t*)"
           << name(ld.getAddr()) << ";\n";
        return tmp;
      }
      if (auto mul = dyn_cast<arith::MulIOp>(def))
        return "(" + emitInvExpr(mul.getLhs(), loop) + " * " +
               emitInvExpr(mul.getRhs(), loop) + ")";
      if (auto add = dyn_cast<arith::AddIOp>(def))
        return "(" + emitInvExpr(add.getLhs(), loop) + " + " +
               emitInvExpr(add.getRhs(), loop) + ")";
      if (auto sub = dyn_cast<arith::SubIOp>(def))
        return "(" + emitInvExpr(sub.getLhs(), loop) + " - " +
               emitInvExpr(sub.getRhs(), loop) + ")";
      return emitInvExpr(def->getOperand(0), loop);
    };

    // Emit an affine lane term `laneTerm` (e.g. `c * s2`) defined inside `loop`
    // into `(baseExpr, strideExpr)` before `loop`.
    std::function<std::pair<std::string, std::string>(Value, scf::ForOp)>
        emitInvAff = [&](Value v, scf::ForOp loop)
        -> std::pair<std::string, std::string> {
      if (aff.count(v))
        return aff[v];
      Operation *def = v.getDefiningOp();
      if (auto mul = dyn_cast<arith::MulIOp>(def)) {
        Value a = mul.getLhs(), b = mul.getRhs();
        if (affineVals.contains(a)) {
          auto pa = emitInvAff(a, loop);
          std::string eb = emitInvExpr(b, loop);
          return {"(" + pa.first + " * " + eb + ")",
                  "(" + pa.second + " * " + eb + ")"};
        } else {
          auto pb = emitInvAff(b, loop);
          std::string ea = emitInvExpr(a, loop);
          return {"(" + pb.first + " * " + ea + ")",
                  "(" + pb.second + " * " + ea + ")"};
        }
      }
      if (isIntCast(*def))
        return emitInvAff(def->getOperand(0), loop);
      return {"0LL", "0LL"};
    };

    std::function<LogicalResult(Block &)> emitBlk =
        [&](Block &b) -> LogicalResult {
      // Detect groups of 2..8 top-level affine GDRAM stores to the same memref
      // (with no loop between them) for coalesced [64, K] NRAM2GDRAM writes.
      struct StoreGroup {
        unsigned id = 0;
        Value mem;
        SmallVector<memref::StoreOp, 8> stores;
        SmallVector<Value, 4> readMems;
      };
      SmallVector<StoreGroup, 4> storeGroups;
      llvm::DenseMap<Operation *, std::pair<unsigned, unsigned>> storeToGroup;
      if (!inStreamLoop) {
        SmallVector<Operation *> topOps;
        for (Operation &op : b.without_terminator())
          topOps.push_back(&op);
        llvm::DenseSet<Operation *> grouped;
        for (size_t i = 0; i < topOps.size(); ++i) {
          auto st0 = dyn_cast<memref::StoreOp>(topOps[i]);
          if (!st0 || grouped.contains(st0) ||
              promotedAllocas.count(st0.getMemRef()) ||
              !affineVals.contains(st0.getIndices()[0]))
            continue;
          Value mem = st0.getMemRef();
          SmallVector<memref::StoreOp, 8> grp = {st0};
          llvm::DenseSet<Value> readsBetween;
          bool conflict = false;
          for (size_t j = i + 1; j < topOps.size() && grp.size() < 8; ++j) {
            Operation *cur = topOps[j];
            bool hasLoopOrCall = false;
            cur->walk([&](Operation *sub) {
              if (isa<scf::ForOp, scf::WhileOp, func::CallOp>(sub))
                hasLoopOrCall = true;
            });
            if (hasLoopOrCall)
              break;
            if (auto stk = dyn_cast<memref::StoreOp>(cur)) {
              if (stk.getMemRef() == mem &&
                  affineVals.contains(stk.getIndices()[0])) {
                grp.push_back(stk);
                continue;
              }
              break;
            }
            cur->walk([&](memref::LoadOp ld) {
              if (!promotedAllocas.count(ld.getMemref())) {
                if (ld.getMemref() == mem)
                  conflict = true;
                else
                  readsBetween.insert(ld.getMemref());
              }
            });
            if (conflict)
              break;
          }
          if (grp.size() >= 2 && !conflict) {
            StoreGroup sg;
            sg.id = ++affId;
            sg.mem = mem;
            sg.stores = grp;
            for (Value rm : readsBetween)
              sg.readMems.push_back(rm);
            unsigned gIdx = storeGroups.size();
            for (unsigned k = 0; k < grp.size(); ++k) {
              grouped.insert(grp[k]);
              storeToGroup[grp[k]] = {gIdx, k};
            }
            storeGroups.push_back(std::move(sg));
          }
        }
      }

      for (Operation &op : b.without_terminator()) {
        if (hoistedLoads.contains(&op))
          continue;
        if (auto br = dyn_cast<emitc::IfOp>(op)) {
          os << "if (" << name(br->getOperand(0)) << ") {\n";
          os.indent();
          if (!br.getThenRegion().empty()) {
            CppEmitter::Scope s(e);
            if (failed(emitBlk(br.getThenRegion().front())))
              return failure();
          }
          os.unindent() << "}";
          if (!br.getElseRegion().empty()) {
            os << " else {\n";
            os.indent();
            {
              CppEmitter::Scope s(e);
              if (failed(emitBlk(br.getElseRegion().front())))
                return failure();
            }
            os.unindent() << "}";
          }
          os << "\n";
          continue;
        }
        if (auto loop = dyn_cast<scf::ForOp>(op)) {
          // Collect stored GDRAM memrefs in this loop for LICM & stream/FIFO cache.
          llvm::DenseSet<Value> storedMems;
          SmallVector<memref::LoadOp> directHoist;
          SmallVector<std::pair<emitc::IfOp, memref::LoadOp>> condHoist;
          bool hasNonHoistedGdramLoad = false;
          loop.walk([&](memref::StoreOp st) {
            if (!promotedAllocas.count(st.getMemRef()))
              storedMems.insert(st.getMemRef());
          });
          for (Operation &sub : loop.getBody()->without_terminator()) {
            if (auto ld = dyn_cast<memref::LoadOp>(sub)) {
              if (vecVals.contains(ld) && !promotedAllocas.count(ld.getMemref()) &&
                  !storedMems.contains(ld.getMemref()) &&
                  aff.count(ld.getIndices()[0])) {
                directHoist.push_back(ld);
                hoistedLoads.insert(ld);
              }
            } else if (auto br = dyn_cast<emitc::IfOp>(sub)) {
              if (loop.isDefinedOutsideOfLoop(br->getOperand(0)) &&
                  !br.getThenRegion().empty()) {
                for (Operation &in :
                     br.getThenRegion().front().without_terminator()) {
                  if (auto ld = dyn_cast<memref::LoadOp>(in)) {
                    if (vecVals.contains(ld) &&
                        !promotedAllocas.count(ld.getMemref()) &&
                        !storedMems.contains(ld.getMemref())) {
                      // Check if ld's index is invariant to `loop`.
                      bool invIdx = true;
                      SmallVector<Value> wl = {ld.getIndices()[0]};
                      while (!wl.empty() && invIdx) {
                        Value v = wl.pop_back_val();
                        if (loop.isDefinedOutsideOfLoop(v) || aff.count(v))
                          continue;
                        Operation *d = v.getDefiningOp();
                        if (!d || d->getNumRegions() > 0) {
                          invIdx = false;
                          break;
                        }
                        if (auto ll = dyn_cast<LLVM::LoadOp>(d)) {
                          if (!loop.isDefinedOutsideOfLoop(ll.getAddr()) ||
                              ll.getVolatile_())
                            invIdx = false;
                          continue;
                        }
                        if (isa<arith::MulIOp, arith::AddIOp, arith::IndexCastOp,
                                emitc::CastOp>(d)) {
                          for (Value opnd : d->getOperands())
                            wl.push_back(opnd);
                        } else {
                          invIdx = false;
                        }
                      }
                      if (invIdx) {
                        condHoist.emplace_back(br, ld);
                        hoistedLoads.insert(ld);
                      }
                    }
                  }
                }
              }
            }
          }
          // Hoist invariant vector loads before the loop, coalescing K=2..8
          // strided loads from the same memref into one contiguous [64, K] DMA.
          llvm::DenseSet<Operation *> emittedHoist;
          for (size_t hi = 0; hi < directHoist.size(); ++hi) {
            auto ld0 = directHoist[hi];
            if (emittedHoist.contains(ld0))
              continue;
            SmallVector<memref::LoadOp, 8> grp = {ld0};
            for (size_t hj = hi + 1; hj < directHoist.size() && grp.size() < 8;
                 ++hj) {
              if (!emittedHoist.contains(directHoist[hj]) &&
                  directHoist[hj].getMemref() == ld0.getMemref() &&
                  directHoist[hj].getType() == ld0.getType())
                grp.push_back(directHoist[hj]);
            }
            for (auto gld : grp) {
              emittedHoist.insert(gld);
              os << "__nram__ float " << name(gld) << "[64];\n";
            }
            if (grp.size() >= 2) {
              size_t K = grp.size();
              Type t = ld0.getType();
              auto ptr = name(ld0.getMemref());
              auto &a0 = aff[grp[0].getIndices()[0]];
              os << "if (" << a0.second << " == " << K;
              for (size_t k = 1; k < K; ++k) {
                auto &ak = aff[grp[k].getIndices()[0]];
                os << " && " << ak.second << " == " << K << " && " << ak.first
                   << " == " << a0.first << " + " << k;
              }
              os << ") {\n";
              os.indent();
              os << "__nram__ float _cg_f[" << (64 * K) << "];\n";
              if (t.isF32()) {
                os << "__memcpy(_cg_f, " << ptr << " + " << a0.first << ", "
                   << (64 * K) << " * sizeof(float), GDRAM2NRAM);\n";
              } else {
                os << "__nram__ " << nramElem(t) << " _cg_p[" << (64 * K)
                   << "];\n"
                   << "__memcpy(_cg_p, " << ptr << " + " << a0.first << ", "
                   << (64 * K) << " * sizeof(" << nramElem(t)
                   << "), GDRAM2NRAM);\n"
                   << toF32Fn(t) << "(_cg_f, _cg_p, " << (64 * K) << ");\n";
              }
              os << "for (int _l = 0; _l < 64; ++_l) {\n";
              for (size_t k = 0; k < K; ++k)
                os << "  " << name(grp[k]) << "[_l] = _cg_f[_l * " << K
                   << " + " << k << "];\n";
              os << "}\n";
              os.unindent() << "} else {\n";
              os.indent();
              for (auto gld : grp) {
                auto &ag = aff[gld.getIndices()[0]];
                emitVecLoad(gld, name(gld), ag.first, ag.second, false, "");
              }
              os.unindent() << "}\n";
            } else {
              auto &a = aff[ld0.getIndices()[0]];
              emitVecLoad(ld0, name(ld0), a.first, a.second, false, "");
            }
          }
          for (auto &[br, ld] : condHoist) {
            auto dst = name(ld);
            os << "__nram__ float " << dst << "[64];\n"
               << "if (" << name(br->getOperand(0)) << ") {\n";
            os.indent();
            auto p = emitInvAff(ld.getIndices()[0], loop);
            emitVecLoad(ld, dst, p.first, p.second, false, "");
            os.unindent() << "}\n";
          }

          // Check for 2-D Strip-Mined Stream Buffer (BT=64) when this loop
          // streams a single GDRAM output store and read-only stencil source.
          memref::StoreOp candDstStore;
          unsigned dstStoreCnt = 0;
          for (Operation &sub : loop.getBody()->without_terminator()) {
            if (auto st = dyn_cast<memref::StoreOp>(sub)) {
              if (!promotedAllocas.count(st.getMemRef()) &&
                  aff.count(st.getIndices()[0]) == 0 &&
                  affineVals.contains(st.getIndices()[0])) {
                candDstStore = st;
                ++dstStoreCnt;
              }
            }
          }
          StreamIdxInfo dstInfo;
          bool canStream =
              !inStreamLoop && !inCachedLoop && loop.getNumResults() == 0 &&
              matchPattern(loop.getLowerBound(), m_Zero()) &&
              FloatTile::isUnit(loop.getStep()) && dstStoreCnt == 1 &&
              parseStreamIdx(candDstStore.getIndices()[0], loop, dstInfo);
          Value streamSrcMem;
          StreamIdxInfo srcInfo;
          llvm::DenseMap<Operation *, int64_t> candSrcTaps;
          if (canStream) {
            // Find the primary read-only GDRAM memref accessed via linear iv+tap.
            loop.walk([&](memref::LoadOp ld) {
              if (!vecVals.contains(ld) || hoistedLoads.contains(ld) ||
                  promotedAllocas.count(ld.getMemref()) ||
                  storedMems.contains(ld.getMemref()))
                return;
              StreamIdxInfo si;
              if (parseStreamIdx(ld.getIndices()[0], loop, si) &&
                  si.tapConst <= 0 && si.tapConst >= -4) {
                if (!streamSrcMem) {
                  streamSrcMem = ld.getMemref();
                  srcInfo = si;
                  candSrcTaps[ld] = si.tapConst;
                } else if (streamSrcMem == ld.getMemref() &&
                           si.rowOff == srcInfo.rowOff) {
                  candSrcTaps[ld] = si.tapConst;
                }
              }
            });
            if (!streamSrcMem || candSrcTaps.empty())
              canStream = false;
          }

          if (canStream) {
            // Check whether the loop body is a pure K-tap linear stencil
            //   dst[t] = sum_k (w_k * src[t + tap_k]) (+ optional bias)
            // so all non-warmup rows [warm..bt-1] execute in bulk 2-D vector ops
            // (__bang_cycle_mul + __bang_add over (bt - warm) * 64 floats)!
            struct StencilTap {
              Value weight;
              int64_t tapOffset = 0;
              int64_t minValidT = 0;
            };
            SmallVector<StencilTap, 8> stencilTaps;
            Value stencilBiasCond, stencilBiasVal;
            int64_t stencilWarmup = 0;
            bool canBatchStencil = (storedMems.size() == 1);
            if (canBatchStencil) {
              unsigned totalStores = 0;
              loop.walk([&](Operation *sub) {
                if (sub != loop.getOperation() &&
                    isa<scf::ForOp, scf::WhileOp, func::CallOp>(sub))
                  canBatchStencil = false;
                if (isa<memref::StoreOp>(sub))
                  ++totalStores;
              });
              if (totalStores != 1)
                canBatchStencil = false;
            }
            if (canBatchStencil) {
              auto stripFlt = [](Value v) -> Value {
                while (v) {
                  if (auto e = v.getDefiningOp<arith::ExtFOp>())
                    v = e.getIn();
                  else if (auto t = v.getDefiningOp<arith::TruncFOp>())
                    v = t.getIn();
                  else if (auto c = v.getDefiningOp<emitc::CastOp>()) {
                    if (isa<FloatType>(c.getType()) &&
                        isa<FloatType>(c.getOperand().getType()))
                      v = c.getOperand();
                    else
                      break;
                  } else
                    break;
                }
                return v;
              };
              auto matchFAdd = [](Value v, Value &a, Value &b) -> bool {
                if (auto op = v.getDefiningOp<arith::AddFOp>()) {
                  a = op.getLhs();
                  b = op.getRhs();
                  return true;
                }
                if (auto op = v.getDefiningOp<emitc::AddOp>()) {
                  if (isa<FloatType>(op.getType())) {
                    a = op->getOperand(0);
                    b = op->getOperand(1);
                    return true;
                  }
                }
                return false;
              };
              auto matchFMul = [](Value v, Value &a, Value &b) -> bool {
                if (auto op = v.getDefiningOp<arith::MulFOp>()) {
                  a = op.getLhs();
                  b = op.getRhs();
                  return true;
                }
                if (auto op = v.getDefiningOp<emitc::MulOp>()) {
                  if (isa<FloatType>(op.getType())) {
                    a = op->getOperand(0);
                    b = op->getOperand(1);
                    return true;
                  }
                }
                return false;
              };
              auto isLoopInvWeight = [&](Value v) -> bool {
                v = stripFlt(v);
                if (auto *d = v.getDefiningOp(); d && hoistedLoads.contains(d))
                  return true;
                return loop.isDefinedOutsideOfLoop(v);
              };
              auto findVarIf = [&](Value v, Value &condOut, Value &thenOut,
                                   Value &elseOut) -> bool {
                v = stripFlt(v);
                if (auto sif = v.getDefiningOp<scf::IfOp>()) {
                  if (sif.getNumResults() == 1 && !sif.getElseRegion().empty()) {
                    condOut = sif.getCondition();
                    thenOut = cast<scf::YieldOp>(
                                  sif.getThenRegion().front().getTerminator())
                                  .getOperand(0);
                    elseOut = cast<scf::YieldOp>(
                                  sif.getElseRegion().front().getTerminator())
                                  .getOperand(0);
                    return true;
                  }
                  return false;
                }
                auto var = v.getDefiningOp<emitc::VariableOp>();
                if (!var)
                  return false;
                emitc::IfOp foundIf;
                Value tVal, eVal;
                for (Operation &sub : loop.getBody()->without_terminator()) {
                  if (auto asg = dyn_cast<emitc::AssignOp>(sub)) {
                    if (asg.getVar() == v)
                      return false;
                  } else if (auto br = dyn_cast<emitc::IfOp>(sub)) {
                    Value bt, be;
                    if (!br.getThenRegion().empty())
                      for (Operation &in :
                           br.getThenRegion().front().without_terminator())
                        if (auto asg = dyn_cast<emitc::AssignOp>(in))
                          if (asg.getVar() == v)
                            bt = asg.getValue();
                    if (!br.getElseRegion().empty())
                      for (Operation &in :
                           br.getElseRegion().front().without_terminator())
                        if (auto asg = dyn_cast<emitc::AssignOp>(in))
                          if (asg.getVar() == v)
                            be = asg.getValue();
                    if (bt || be) {
                      if (foundIf || !bt || !be)
                        return false;
                      foundIf = br;
                      tVal = bt;
                      eVal = be;
                    }
                  }
                }
                if (!foundIf)
                  return false;
                condOut = foundIf->getOperand(0);
                thenOut = tVal;
                elseOut = eVal;
                return true;
              };
              auto parseMinT = [&](Value cond, int64_t &minTOut) -> bool {
                auto cmp = cond.getDefiningOp<arith::CmpIOp>();
                if (!cmp)
                  return false;
                auto pred = cmp.getPredicate();
                if (pred != arith::CmpIPredicate::sge &&
                    pred != arith::CmpIPredicate::sgt)
                  return false;
                APInt rhsC;
                if (!matchPattern(cmp.getRhs(), m_ConstantInt(&rhsC)))
                  return false;
                int64_t thresh = rhsC.getSExtValue() +
                                 (pred == arith::CmpIPredicate::sgt ? 1 : 0);
                Value iv = loop.getInductionVar();
                Value lhs = cmp.getLhs();
                int64_t delta = 0;
                while (true) {
                  lhs = StridedLaneMap::stripCasts(lhs);
                  if (lhs == iv)
                    break;
                  if (auto add = lhs.getDefiningOp<arith::AddIOp>()) {
                    APInt c;
                    if (matchPattern(add.getRhs(), m_ConstantInt(&c))) {
                      delta += c.getSExtValue();
                      lhs = add.getLhs();
                      continue;
                    }
                    if (matchPattern(add.getLhs(), m_ConstantInt(&c))) {
                      delta += c.getSExtValue();
                      lhs = add.getRhs();
                      continue;
                    }
                  }
                  if (auto add = lhs.getDefiningOp<emitc::AddOp>()) {
                    APInt c;
                    if (matchPattern(add->getOperand(1), m_ConstantInt(&c))) {
                      delta += c.getSExtValue();
                      lhs = add->getOperand(0);
                      continue;
                    }
                    if (matchPattern(add->getOperand(0), m_ConstantInt(&c))) {
                      delta += c.getSExtValue();
                      lhs = add->getOperand(1);
                      continue;
                    }
                  }
                  return false;
                }
                minTOut = std::max<int64_t>(0, thresh - delta);
                return true;
              };

              Value cur = stripFlt(candDstStore.getValue());
              {
                Value c, t, e;
                if (findVarIf(cur, c, t, e) &&
                    loop.isDefinedOutsideOfLoop(c)) {
                  Value ts = stripFlt(t), es = stripFlt(e);
                  Value a, b;
                  if (matchFAdd(ts, a, b)) {
                    a = stripFlt(a);
                    b = stripFlt(b);
                    if (a == es && isLoopInvWeight(b)) {
                      stencilBiasCond = c;
                      stencilBiasVal = b;
                      cur = es;
                    } else if (b == es && isLoopInvWeight(a)) {
                      stencilBiasCond = c;
                      stencilBiasVal = a;
                      cur = es;
                    }
                  }
                }
              }
              SmallVector<Value, 8> sumTerms;
              std::function<void(Value)> flatAdd = [&](Value v) {
                v = stripFlt(v);
                Value a, b;
                if (matchFAdd(v, a, b)) {
                  flatAdd(a);
                  flatAdd(b);
                } else {
                  sumTerms.push_back(v);
                }
              };
              flatAdd(cur);
              for (Value term : sumTerms) {
                term = stripFlt(term);
                if (isLoopInvWeight(term) && !stencilBiasVal &&
                    !stencilBiasCond) {
                  stencilBiasVal = term;
                  continue;
                }
                Value w, tapV, ma, mb;
                if (matchFMul(term, ma, mb)) {
                  Value a = stripFlt(ma), b = stripFlt(mb);
                  if (isLoopInvWeight(a)) {
                    w = a;
                    tapV = b;
                  } else if (isLoopInvWeight(b)) {
                    w = b;
                    tapV = a;
                  } else {
                    canBatchStencil = false;
                    break;
                  }
                } else {
                  tapV = term;
                }
                StencilTap stTap;
                stTap.weight = w;
                if (auto ld = tapV.getDefiningOp<memref::LoadOp>();
                    ld && candSrcTaps.count(ld)) {
                  stTap.tapOffset = candSrcTaps[ld];
                  stTap.minValidT = std::max<int64_t>(0, -stTap.tapOffset);
                } else {
                  Value c, tv, ev;
                  int64_t minT = 0;
                  if (findVarIf(tapV, c, tv, ev) && parseMinT(c, minT)) {
                    auto ld = stripFlt(tv).getDefiningOp<memref::LoadOp>();
                    if (ld && candSrcTaps.count(ld)) {
                      stTap.tapOffset = candSrcTaps[ld];
                      stTap.minValidT =
                          std::max<int64_t>(minT, -stTap.tapOffset);
                    } else {
                      canBatchStencil = false;
                      break;
                    }
                  } else {
                    canBatchStencil = false;
                    break;
                  }
                }
                stencilWarmup = std::max(stencilWarmup, stTap.minValidT);
                stencilTaps.push_back(stTap);
              }
              if (stencilTaps.empty() || stencilWarmup > 16)
                canBatchStencil = false;
            }

            Type dstTy = cast<MemRefType>(candDstStore.getMemRef().getType())
                             .getElementType();
            Type srcTy =
                cast<MemRefType>(streamSrcMem.getType()).getElementType();
            auto dstAff = emitInvAff(dstInfo.laneTerm, loop);
            auto srcAff = emitInvAff(srcInfo.laneTerm, loop);
            std::string dstStepExpr = emitInvExpr(dstInfo.rowStep, loop);
            std::string srcStepExpr = emitInvExpr(srcInfo.rowStep, loop);
            std::string dstOffExpr =
                dstInfo.rowOff ? emitInvExpr(dstInfo.rowOff, loop) : "0LL";
            std::string srcOffExpr =
                srcInfo.rowOff ? emitInvExpr(srcInfo.rowOff, loop) : "0LL";
            std::string dstConstExpr = dstAff.first;
            for (Value ct : dstInfo.constTerms)
              dstConstExpr += " + " + emitInvExpr(ct, loop);
            std::string srcConstExpr = srcAff.first;
            for (Value ct : srcInfo.constTerms)
              srcConstExpr += " + " + emitInvExpr(ct, loop);

            llvm::DenseSet<Value> auxRoMems;
            loop.walk([&](memref::LoadOp ld) {
              if (vecVals.contains(ld) && !hoistedLoads.contains(ld) &&
                  !promotedAllocas.count(ld.getMemref()) &&
                  !storedMems.contains(ld.getMemref()) &&
                  ld.getMemref() != streamSrcMem)
                auxRoMems.insert(ld.getMemref());
            });

            os << "{\n";
            os.indent();
            os << "const int64_t _sm_dstep = " << dstStepExpr << ";\n"
               << "const int64_t _sm_sstep = " << srcStepExpr << ";\n"
               << "const int64_t _sm_doff = " << dstOffExpr << ";\n"
               << "const int64_t _sm_soff = " << srcOffExpr << ";\n"
               << "const int64_t _sm_dbase = (" << dstConstExpr
               << ") + _sm_doff * _sm_dstep;\n"
               << "const int64_t _sm_sbase = (" << srcConstExpr
               << ") + _sm_soff * _sm_sstep;\n"
               << "const bool _sm_dst_ok = ((" << dstAff.second
               << ") == 1 && _sm_dstep > 0 && _sm_dstep <= 0x1fffffff);\n"
               << "const bool _sm_src_ok = ((" << srcAff.second
               << ") == 1 && _sm_sstep > 0 && _sm_sstep <= 0x1fffffff && ((const void*)"
               << name(streamSrcMem) << " != (const void*)"
               << name(candDstStore.getMemRef()) << "));\n"
               << "__nram__ float _sm_xf[68][64], _sm_out[64][64];\n";
            if (canBatchStencil)
              os << "__nram__ float _sm_tmp[64 * 64];\n";
            if (!srcTy.isF32() || !dstTy.isF32())
              os << "__nram__ " << nramElem(!srcTy.isF32() ? srcTy : dstTy)
                 << " _sm_pk[64 * 64];\n";
            bool prevCached = inCachedLoop;
            auto prevRo = cachedLoopReadOnlyMems;
            auto prevNoAlias = cachedLoopNoAlias;
            if (!auxRoMems.empty()) {
              std::string naVar = "_lc_na_" + std::to_string(++affId);
              os << "_lc_ptr[0] = _lc_ptr[1] = _lc_ptr[2] = _lc_ptr[3] = nullptr; _lc_next = 0;\n"
                 << "const bool " << naVar << " = true";
              for (Value rm : auxRoMems)
                for (Value sm : storedMems)
                  os << " && ((const void*)" << name(rm) << " != (const void*)"
                     << name(sm) << ")";
              os << ";\n";
              inCachedLoop = true;
              cachedLoopReadOnlyMems = auxRoMems;
              cachedLoopNoAlias = naVar;
            }
            os << "const size_t _sm_ub = (size_t)"
               << name(loop.getUpperBound()) << ";\n"
               << "for (size_t _sm_t0 = 0; _sm_t0 < _sm_ub; _sm_t0 += 64) {\n";
            os.indent();
            os << "const size_t _sm_bt = (_sm_ub - _sm_t0 < 64) ? (_sm_ub - _sm_t0) : 64;\n"
               << "if (_sm_src_ok) {\n";
            os.indent();
            if (srcTy.isF32()) {
              os << "if (_sm_bt == 1) __memcpy(_sm_xf[4], "
                 << name(streamSrcMem)
                 << " + _sm_sbase + (int64_t)_sm_t0 * _sm_sstep, 64 * sizeof(float), GDRAM2NRAM);\n"
                 << "else __memcpy(_sm_xf[4], " << name(streamSrcMem)
                 << " + _sm_sbase + (int64_t)_sm_t0 * _sm_sstep, 64 * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(_sm_sstep * (int64_t)sizeof(float)), (uint32_t)(_sm_bt - 1));\n";
            } else {
              os << "if (_sm_bt == 1) __memcpy(_sm_pk, " << name(streamSrcMem)
                 << " + _sm_sbase + (int64_t)_sm_t0 * _sm_sstep, 64 * sizeof("
                 << nramElem(srcTy) << "), GDRAM2NRAM);\n"
                 << "else __memcpy(_sm_pk, " << name(streamSrcMem)
                 << " + _sm_sbase + (int64_t)_sm_t0 * _sm_sstep, 64 * sizeof("
                 << nramElem(srcTy) << "), GDRAM2NRAM, 64 * sizeof("
                 << nramElem(srcTy)
                 << "), (int32_t)(_sm_sstep * (int64_t)sizeof("
                 << nramElem(srcTy) << ")), (uint32_t)(_sm_bt - 1));\n"
                 << toF32Fn(srcTy)
                 << "(_sm_xf[4], _sm_pk, (uint32_t)(_sm_bt * 64));\n";
            }
            os.unindent() << "}\n";
            if (canBatchStencil) {
              os << "const size_t _sm_warm = (_sm_src_ok && _sm_dst_ok) ? "
                 << "((_sm_t0 < (size_t)" << stencilWarmup
                 << ") ? ((_sm_t0 + _sm_bt < (size_t)" << stencilWarmup
                 << ") ? _sm_bt : ((size_t)" << stencilWarmup
                 << " - _sm_t0)) : 0) : _sm_bt;\n"
                 << "for (size_t _sm_dt = 0; _sm_dt < _sm_warm; ++_sm_dt) {\n";
            } else {
              os << "for (size_t _sm_dt = 0; _sm_dt < _sm_bt; ++_sm_dt) {\n";
            }
            os.indent();
            os << "const size_t " << name(loop.getInductionVar())
               << " = _sm_t0 + _sm_dt;\n";
            inStreamLoop = true;
            streamDstStore = candDstStore;
            streamSrcLoadTap = candSrcTaps;
            {
              CppEmitter::Scope ls(e);
              if (failed(emitBlk(*loop.getBody())))
                return failure();
            }
            inStreamLoop = false;
            streamDstStore = nullptr;
            streamSrcLoadTap.clear();
            os.unindent() << "}\n";
            if (canBatchStencil) {
              os << "if (_sm_warm < _sm_bt) {\n";
              os.indent();
              os << "const uint32_t _sm_n = (uint32_t)((_sm_bt - _sm_warm) * 64);\n";
              for (size_t ti = 0; ti < stencilTaps.size(); ++ti) {
                auto &st = stencilTaps[ti];
                std::string dstBuf =
                    (ti == 0) ? "_sm_out[_sm_warm]" : "_sm_tmp";
                std::string srcBuf = "_sm_xf[4 + _sm_warm + (" +
                                     std::to_string(st.tapOffset) + ")]";
                if (!st.weight) {
                  os << "__memcpy(" << dstBuf << ", " << srcBuf
                     << ", _sm_n * sizeof(float), NRAM2NRAM);\n";
                } else if (vecVals.contains(st.weight)) {
                  os << "__bang_cycle_mul(" << dstBuf << ", " << srcBuf << ", "
                     << name(st.weight) << ", _sm_n, 64);\n";
                } else {
                  os << "__bang_mul_scalar(" << dstBuf << ", " << srcBuf
                     << ", (float)" << name(st.weight) << ", _sm_n);\n";
                }
                if (ti > 0)
                  os << "__bang_add(_sm_out[_sm_warm], _sm_out[_sm_warm], _sm_tmp, _sm_n);\n";
              }
              if (stencilBiasVal) {
                if (stencilBiasCond)
                  os << "if (" << name(stencilBiasCond) << ") ";
                if (vecVals.contains(stencilBiasVal))
                  os << "__bang_cycle_add(_sm_out[_sm_warm], _sm_out[_sm_warm], "
                     << name(stencilBiasVal) << ", _sm_n, 64);\n";
                else
                  os << "__bang_add_scalar(_sm_out[_sm_warm], _sm_out[_sm_warm], (float)"
                     << name(stencilBiasVal) << ", _sm_n);\n";
              }
              os.unindent() << "}\n";
            }
            os << "if (_sm_dst_ok) {\n";
            os.indent();
            if (dstTy.isF32()) {
              os << "if (_sm_bt == 1) __memcpy("
                 << name(candDstStore.getMemRef())
                 << " + _sm_dbase + (int64_t)_sm_t0 * _sm_dstep, _sm_out[0], 64 * sizeof(float), NRAM2GDRAM);\n"
                 << "else __memcpy(" << name(candDstStore.getMemRef())
                 << " + _sm_dbase + (int64_t)_sm_t0 * _sm_dstep, _sm_out[0], 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(_sm_dstep * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_sm_bt - 1));\n";
            } else {
              os << fromF32Fn(dstTy)
                 << "(_sm_pk, _sm_out[0], (uint32_t)(_sm_bt * 64));\n"
                 << "if (_sm_bt == 1) __memcpy("
                 << name(candDstStore.getMemRef())
                 << " + _sm_dbase + (int64_t)_sm_t0 * _sm_dstep, _sm_pk, 64 * sizeof("
                 << nramElem(dstTy) << "), NRAM2GDRAM);\n"
                 << "else __memcpy(" << name(candDstStore.getMemRef())
                 << " + _sm_dbase + (int64_t)_sm_t0 * _sm_dstep, _sm_pk, 64 * sizeof("
                 << nramElem(dstTy) << "), NRAM2GDRAM, (uint32_t)(_sm_dstep * (int64_t)sizeof("
                 << nramElem(dstTy) << ")), 64 * sizeof(" << nramElem(dstTy)
                 << "), (uint32_t)(_sm_bt - 1));\n";
            }
            os.unindent() << "}\n"
               << "if (_sm_src_ok && _sm_t0 + 64 < _sm_ub) {\n"
               << "  __memcpy(_sm_xf[0], _sm_xf[64], 4 * 64 * sizeof(float), NRAM2NRAM);\n"
               << "}\n";
            os.unindent() << "}\n";
            os.unindent() << "}\n";
            inCachedLoop = prevCached;
            cachedLoopReadOnlyMems = prevRo;
            cachedLoopNoAlias = prevNoAlias;
            continue;
          }

          llvm::DenseSet<Value> roMems;
          loop.walk([&](memref::LoadOp ld) {
            if (vecVals.contains(ld) && !hoistedLoads.contains(ld) &&
                !promotedAllocas.count(ld.getMemref()) &&
                !storedMems.contains(ld.getMemref())) {
              hasNonHoistedGdramLoad = true;
              roMems.insert(ld.getMemref());
            }
          });
          // Declare 4-entry FIFO vector load cache for sliding-window reuse.
          bool prevCached = inCachedLoop;
          auto prevRo = cachedLoopReadOnlyMems;
          auto prevNoAlias = cachedLoopNoAlias;
          bool enableCache = !inCachedLoop && hasNonHoistedGdramLoad && !roMems.empty();
          if (enableCache) {
            std::string naVar = "_lc_na_" + std::to_string(++affId);
            os << "_lc_ptr[0] = _lc_ptr[1] = _lc_ptr[2] = _lc_ptr[3] = nullptr; _lc_next = 0;\n"
               << "const bool " << naVar << " = true";
            for (Value rm : roMems)
              for (Value sm : storedMems)
                os << " && ((const void*)" << name(rm) << " != (const void*)"
                   << name(sm) << ")";
            os << ";\n";
            inCachedLoop = true;
            cachedLoopReadOnlyMems = roMems;
            cachedLoopNoAlias = naVar;
          }

          // Declare loop results and iter_args.
          for (auto [ia, init, res] :
               llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs(),
                         loop.getResults())) {
            if (vecVals.contains(ia)) {
              os << "__nram__ float " << name(res) << "[64];\n"
                 << "__nram__ float " << name(ia) << "[64];\n";
              if (vecVals.contains(init))
                os << "__memcpy(" << name(ia) << ", " << name(init)
                   << ", 64 * sizeof(float), NRAM2NRAM);\n";
              else
                os << "__bang_write_value(" << name(ia) << ", 64, (float)"
                   << name(init) << ");\n";
            } else {
              if (failed(e.emitType(loop.getLoc(), res.getType())))
                return failure();
              os << " " << name(res) << ";\n";
              if (failed(e.emitType(loop.getLoc(), ia.getType())))
                return failure();
              os << " " << name(ia) << " = " << name(init) << ";\n";
            }
          }
          os << "for (";
          if (failed(e.emitType(loop.getLoc(), loop.getInductionVar().getType())))
            return failure();
          os << " " << name(loop.getInductionVar()) << " = "
             << name(loop.getLowerBound()) << "; "
             << name(loop.getInductionVar()) << " < "
             << name(loop.getUpperBound()) << "; "
             << name(loop.getInductionVar()) << " += " << name(loop.getStep())
             << ") {\n";
          os.indent();
          {
            CppEmitter::Scope ls(e);
            if (failed(emitBlk(*loop.getBody())))
              return failure();
            auto yld = cast<scf::YieldOp>(loop.getBody()->getTerminator());
            for (auto [ia, yv] :
                 llvm::zip(loop.getRegionIterArgs(), yld.getOperands())) {
              if (vecVals.contains(ia)) {
                if (vecVals.contains(yv))
                  os << "__memcpy(" << name(ia) << ", " << name(yv)
                     << ", 64 * sizeof(float), NRAM2NRAM);\n";
                else
                  os << "__bang_write_value(" << name(ia) << ", 64, (float)"
                     << name(yv) << ");\n";
              } else {
                os << name(ia) << " = " << name(yv) << ";\n";
              }
            }
          }
          os.unindent() << "}\n";
          for (auto [ia, res] :
               llvm::zip(loop.getRegionIterArgs(), loop.getResults())) {
            if (vecVals.contains(ia)) {
              os << "__memcpy(" << name(res) << ", " << name(ia)
                 << ", 64 * sizeof(float), NRAM2NRAM);\n";
            } else {
              os << name(res) << " = " << name(ia) << ";\n"
                 << "(void)" << name(res) << ";\n";
            }
          }
          inCachedLoop = prevCached;
          cachedLoopReadOnlyMems = prevRo;
          cachedLoopNoAlias = prevNoAlias;
          continue;
        }
        // Affine integer ops.
        if (op.getNumResults() == 1 && affineVals.contains(op.getResult(0))) {
          Value r = op.getResult(0);
          if (isIntCast(op)) {
            aff[r] = aff[op.getOperand(0)];
          } else if (auto add = dyn_cast<arith::AddIOp>(op)) {
            Value a = add.getLhs(), b = add.getRhs();
            if (aff.count(a) && aff.count(b))
              bindAff(r, "(" + aff[a].first + " + " + aff[b].first + ")",
                      "(" + aff[a].second + " + " + aff[b].second + ")");
            else if (aff.count(a))
              bindAff(r, "(" + aff[a].first + " + (int64_t)" + name(b).str() + ")",
                      aff[a].second);
            else
              bindAff(r, "((int64_t)" + name(a).str() + " + " + aff[b].first + ")",
                      aff[b].second);
          } else if (auto sub = dyn_cast<arith::SubIOp>(op)) {
            Value a = sub.getLhs(), b = sub.getRhs();
            if (aff.count(a) && aff.count(b))
              bindAff(r, "(" + aff[a].first + " - " + aff[b].first + ")",
                      "(" + aff[a].second + " - " + aff[b].second + ")");
            else if (aff.count(a))
              bindAff(r, "(" + aff[a].first + " - (int64_t)" + name(b).str() + ")",
                      aff[a].second);
            else
              bindAff(r, "((int64_t)" + name(a).str() + " - " + aff[b].first + ")",
                      "(-" + aff[b].second + ")");
          } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
            Value a = mul.getLhs(), b = mul.getRhs();
            if (aff.count(a))
              bindAff(r, "(" + aff[a].first + " * (int64_t)" + name(b).str() + ")",
                      "(" + aff[a].second + " * (int64_t)" + name(b).str() + ")");
            else
              bindAff(r, "(" + aff[b].first + " * (int64_t)" + name(a).str() + ")",
                      "(" + aff[b].second + " * (int64_t)" + name(a).str() + ")");
          }
          continue;
        }
        // Vector variable / assign.
        if (auto var = dyn_cast<emitc::VariableOp>(op)) {
          if (vecVals.contains(var.getResult())) {
            os << "__nram__ float " << name(var.getResult()) << "[64];\n";
            continue;
          }
        }
        if (auto asg = dyn_cast<emitc::AssignOp>(op)) {
          if (vecVals.contains(asg.getVar())) {
            if (vecVals.contains(asg.getValue()))
              os << "__memcpy(" << name(asg.getVar()) << ", "
                 << name(asg.getValue()) << ", 64 * sizeof(float), NRAM2NRAM);\n";
            else
              os << "__bang_write_value(" << name(asg.getVar())
                 << ", 64, (float)" << name(asg.getValue()) << ");\n";
            continue;
          }
        }
        // Vector loads & stores.
        if (auto ld = dyn_cast<memref::LoadOp>(op)) {
          if (vecVals.contains(ld)) {
            auto dst = name(ld);
            os << "__nram__ float " << dst << "[64];\n";
            if (auto it = locNames.find(ld.getMemref()); it != locNames.end()) {
              os << "__memcpy(" << dst << ", " << it->second << "["
                 << name(ld.getIndices()[0])
                 << "], 64 * sizeof(float), NRAM2NRAM);\n";
            } else if (inStreamLoop && streamSrcLoadTap.count(ld)) {
              int64_t tap = streamSrcLoadTap[ld];
              auto &a = aff[ld.getIndices()[0]];
              os << "if (_sm_src_ok) {\n"
                 << "  __memcpy(" << dst << ", _sm_xf[4 + (int64_t)_sm_dt + ("
                 << tap << "LL)], 64 * sizeof(float), NRAM2NRAM);\n"
                 << "} else {\n";
              os.indent();
              emitVecLoad(ld, dst, a.first, a.second, false, "");
              os.unindent() << "}\n";
            } else {
              auto &a = aff[ld.getIndices()[0]];
              bool useCache = inCachedLoop &&
                              cachedLoopReadOnlyMems.contains(ld.getMemref());
              emitVecLoad(ld, dst, a.first, a.second, useCache,
                          cachedLoopNoAlias);
            }
            continue;
          }
        }
        if (auto st = dyn_cast<memref::StoreOp>(op)) {
          if (auto it = locNames.find(st.getMemRef()); it != locNames.end()) {
            if (vecVals.contains(st.getValue()))
              os << "__memcpy(" << it->second << "[" << name(st.getIndices()[0])
                 << "], " << name(st.getValue())
                 << ", 64 * sizeof(float), NRAM2NRAM);\n";
            else
              os << "__bang_write_value(" << it->second << "["
                 << name(st.getIndices()[0]) << "], 64, (float)"
                 << name(st.getValue()) << ");\n";
            continue;
          }
          if (aff.count(st.getIndices()[0])) {
            Type t = cast<MemRefType>(st.getMemRef().getType()).getElementType();
            auto ptr = name(st.getMemRef());
            auto &a = aff[st.getIndices()[0]];
            std::string srcBuf;
            if (vecVals.contains(st.getValue())) {
              srcBuf = name(st.getValue()).str();
            } else {
              srcBuf = "_uv_t0";
              os << "__bang_write_value(_uv_t0, 64, (float)"
                 << name(st.getValue()) << ");\n";
            }
            auto emitSingleStore = [&](const std::string &bE,
                                       const std::string &sE,
                                       const std::string &sBuf) {
              if (t.isF32()) {
                os << "if (" << sE << " == 1) __memcpy(" << ptr << " + " << bE
                   << ", " << sBuf << ", 64 * sizeof(float), NRAM2GDRAM);\n"
                   << "else if (" << sE << " > 0 && " << sE
                   << " <= 0x1fffffff) __memcpy(" << ptr << " + " << bE << ", "
                   << sBuf << ", sizeof(float), NRAM2GDRAM, (uint32_t)(" << sE
                   << " * (int64_t)sizeof(float)), sizeof(float), 63);\n"
                   << "else for (int _l = 0; _l < 64; ++_l) " << ptr << "["
                   << bE << " + _l * " << sE << "] = " << sBuf << "[_l];\n";
              } else {
                StringRef pk = t.isF16() ? "_uv_pk16" : "_uv_pkbf";
                os << fromF32Fn(t) << "(" << pk << ", " << sBuf << ", 64);\n"
                   << "if (" << sE << " == 1) __memcpy(" << ptr << " + " << bE
                   << ", " << pk << ", 64 * sizeof(" << nramElem(t)
                   << "), NRAM2GDRAM);\n"
                   << "else if (" << sE << " > 0 && " << sE
                   << " <= 0x1fffffff) __memcpy(" << ptr << " + " << bE << ", "
                   << pk << ", sizeof(" << nramElem(t)
                   << "), NRAM2GDRAM, (uint32_t)(" << sE << " * (int64_t)sizeof("
                   << nramElem(t) << ")), sizeof(" << nramElem(t)
                   << "), 63);\n"
                   << "else for (int _l = 0; _l < 64; ++_l) " << ptr << "["
                   << bE << " + _l * " << sE << "] = ("
                   << (t.isF16() ? "__half" : "__bang_bfloat16") << ")" << sBuf
                   << "[_l];\n";
              }
            };
            if (auto sgit = storeToGroup.find(st); sgit != storeToGroup.end()) {
              const auto &sg = storeGroups[sgit->second.first];
              unsigned k = sgit->second.second;
              unsigned K = sg.stores.size();
              std::string sid = std::to_string(sg.id);
              if (k == 0) {
                os << "__nram__ float _sg_v_" << sid << "[" << K << "][64];\n"
                   << "int64_t _sg_b_" << sid << "[" << K << "], _sg_s_" << sid
                   << "[" << K << "];\n"
                   << "const bool _sg_def_" << sid << " = true";
                for (Value rm : sg.readMems)
                  os << " && ((const void*)" << ptr << " != (const void*)"
                     << name(rm) << ")";
                os << ";\n";
              }
              os << "_sg_b_" << sid << "[" << k << "] = " << a.first
                 << "; _sg_s_" << sid << "[" << k << "] = " << a.second << ";\n"
                 << "if (_sg_def_" << sid << ") __memcpy(_sg_v_" << sid << "["
                 << k << "], " << srcBuf
                 << ", 64 * sizeof(float), NRAM2NRAM);\n"
                 << "else {\n";
              os.indent();
              emitSingleStore(a.first, a.second, srcBuf);
              os.unindent() << "}\n";
              if (k + 1 == K) {
                os << "if (_sg_def_" << sid << ") {\n";
                os.indent();
                os << "if (_sg_s_" << sid << "[0] == " << K;
                for (unsigned j = 1; j < K; ++j)
                  os << " && _sg_s_" << sid << "[" << j << "] == " << K
                     << " && _sg_b_" << sid << "[" << j << "] == _sg_b_" << sid
                     << "[0] + " << j;
                os << ") {\n";
                os.indent();
                os << "__nram__ float _sg_f_" << sid << "[" << (64 * K)
                   << "];\n"
                   << "for (int _l = 0; _l < 64; ++_l) {\n";
                for (unsigned j = 0; j < K; ++j)
                  os << "  _sg_f_" << sid << "[_l * " << K << " + " << j
                     << "] = _sg_v_" << sid << "[" << j << "][_l];\n";
                os << "}\n";
                if (t.isF32()) {
                  os << "__memcpy(" << ptr << " + _sg_b_" << sid << "[0], _sg_f_"
                     << sid << ", " << (64 * K)
                     << " * sizeof(float), NRAM2GDRAM);\n";
                } else {
                  os << "__nram__ " << nramElem(t) << " _sg_p_" << sid << "["
                     << (64 * K) << "];\n"
                     << fromF32Fn(t) << "(_sg_p_" << sid << ", _sg_f_" << sid
                     << ", " << (64 * K) << ");\n"
                     << "__memcpy(" << ptr << " + _sg_b_" << sid << "[0], _sg_p_"
                     << sid << ", " << (64 * K) << " * sizeof(" << nramElem(t)
                     << "), NRAM2GDRAM);\n";
                }
                os.unindent() << "} else {\n";
                os.indent();
                os << "for (unsigned _k = 0; _k < " << K << "; ++_k) {\n";
                os.indent();
                emitSingleStore("_sg_b_" + sid + "[_k]",
                                "_sg_s_" + sid + "[_k]",
                                "_sg_v_" + sid + "[_k]");
                os.unindent() << "}\n";
                os.unindent() << "}\n";
                os.unindent() << "}\n";
              }
              continue;
            }
            if (inStreamLoop && st == streamDstStore) {
              os << "if (_sm_dst_ok) {\n"
                 << "  __memcpy(_sm_out[_sm_dt], " << srcBuf
                 << ", 64 * sizeof(float), NRAM2NRAM);\n"
                 << "} else {\n";
              os.indent();
            }
            emitSingleStore(a.first, a.second, srcBuf);
            if (inStreamLoop && st == streamDstStore)
              os.unindent() << "}\n";
            continue;
          }
        }
        // Vector casts, select, math, binary ops.
        if (isa<arith::ExtFOp, arith::TruncFOp>(op) &&
            vecVals.contains(op.getResult(0))) {
          e.createValueName(op.getResult(0), name(op.getOperand(0)));
          continue;
        }
        if (auto sel = dyn_cast<arith::SelectOp>(op)) {
          if (vecVals.contains(sel.getResult())) {
            auto dst = name(sel.getResult());
            os << "__nram__ float " << dst << "[64];\n"
               << "if (" << name(sel.getCondition()) << ") ";
            if (vecVals.contains(sel.getTrueValue()))
              os << "__memcpy(" << dst << ", " << name(sel.getTrueValue())
                 << ", 64 * sizeof(float), NRAM2NRAM);\n";
            else
              os << "__bang_write_value(" << dst << ", 64, (float)"
                 << name(sel.getTrueValue()) << ");\n";
            os << "else ";
            if (vecVals.contains(sel.getFalseValue()))
              os << "__memcpy(" << dst << ", " << name(sel.getFalseValue())
                 << ", 64 * sizeof(float), NRAM2NRAM);\n";
            else
              os << "__bang_write_value(" << dst << ", 64, (float)"
                 << name(sel.getFalseValue()) << ");\n";
            continue;
          }
        }
        if (auto call = dyn_cast<emitc::CallOp>(op)) {
          if (call->getNumResults() == 1 && vecVals.contains(call.getResult(0))) {
            auto dst = name(call.getResult(0));
            auto src = name(call->getOperand(0));
            os << "__nram__ float " << dst << "[64];\n";
            if (call.getCallee() == "-")
              os << "__bang_mul_scalar(" << dst << ", " << src
                 << ", -1.0f, 64);\n";
            else
              emitBangVecExpF32(os, dst, src, "_uv_t0", "_uv_t1", "_uv_t2",
                                "_uv_ki", "64");
            continue;
          }
        }
        if (isa<emitc::AddOp, emitc::SubOp, emitc::MulOp, emitc::DivOp>(op) &&
            vecVals.contains(op.getResult(0))) {
          auto dst = name(op.getResult(0));
          Value a = op.getOperand(0), b = op.getOperand(1);
          bool aV = vecVals.contains(a), bV = vecVals.contains(b);
          os << "__nram__ float " << dst << "[64];\n";
          if (aV && bV) {
            StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add"
                               : isa<emitc::SubOp>(op) ? "__bang_sub"
                               : isa<emitc::MulOp>(op) ? "__bang_mul"
                                                       : "__bang_div";
            os << fnName << "(" << dst << ", " << name(a) << ", " << name(b)
               << ", 64);\n";
          } else if (aV && !bV) {
            if (isa<emitc::DivOp>(op))
              os << "__bang_mul_scalar(" << dst << ", " << name(a)
                 << ", 1.0f / (float)" << name(b) << ", 64);\n";
            else {
              StringRef fnName = isa<emitc::AddOp>(op)   ? "__bang_add_scalar"
                                 : isa<emitc::SubOp>(op) ? "__bang_sub_scalar"
                                                         : "__bang_mul_scalar";
              os << fnName << "(" << dst << ", " << name(a) << ", (float)"
                 << name(b) << ", 64);\n";
            }
          } else {
            if (isa<emitc::AddOp, emitc::MulOp>(op)) {
              os << (isa<emitc::AddOp>(op) ? "__bang_add_scalar("
                                           : "__bang_mul_scalar(")
                 << dst << ", " << name(b) << ", (float)" << name(a)
                 << ", 64);\n";
            } else if (isa<emitc::SubOp>(op)) {
              os << "__bang_sub_scalar(" << dst << ", (float)" << name(a)
                 << ", " << name(b) << ", 64);\n";
            } else {
              os << "__bang_write_value(_uv_t0, 64, (float)" << name(a)
                 << ");\n__bang_div(" << dst << ", _uv_t0, " << name(b)
                 << ", 64);\n";
            }
          }
          continue;
        }
        // Uniform scalar op.
        if (failed(e.emitOperation(op, true)))
          return failure();
      }
      return success();
    };
    return emitBlk(*vecBody);
  }

  LogicalResult emitLoop(CppEmitter &e, scf::ForOp loop) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    if (unsignedGuard)
      os << "if ((uint64_t)" << name(baseVal) << " + 64ULL <= (uint64_t)"
         << name(limitVal) << ") {\n";
    else
      os << "if ((int64_t)" << name(baseVal) << " + 64LL <= (int64_t)"
         << name(limitVal) << ") {\n";
    os.indent();
    {
      CppEmitter::Scope scope(e);
      if (failed(emitBody(e, loop)))
        return failure();
    }
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }

  LogicalResult emitFuseAxis(CppEmitter &e, gpu::GPUFuncOp fn) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    StringRef rowsVar = fuseAxis == "X" ? "rowsX" : "rowsY";
    StringRef tidVar = fuseAxis == "X" ? "taskIdX" : "taskIdY";
    os << "if (" << rowsVar << " == 64) {\n";
    os.indent();
    {
      CppEmitter::Scope scope(e);
      for (Operation *op : preGuardOps) {
        if (op->getNumResults() == 1 && affineVals.contains(op->getResult(0)))
          continue;
        if (failed(e.emitOperation(*op, true)))
          return failure();
        for (Value r : op->getResults())
          os << "(void)" << name(r) << ";\n";
      }
      if (unsignedGuard)
        os << "if ((uint64_t)" << tidVar << " * 64ULL + 64ULL <= (uint64_t)"
           << name(limitVal) << ") {\n";
      else
        os << "if ((int64_t)" << tidVar << " * 64LL + 64LL <= (int64_t)"
           << name(limitVal) << ") {\n";
      os.indent();
      if (failed(emitBody(e, fn)))
        return failure();
      os << "return;\n";
      os.unindent() << "}\n";
    }
    os.unindent() << "}\n";
    return success();
  }
};

// Accurate vectorized exp(x) in FP32 using Cody-Waite range reduction +
// degree-6 Horner polynomial (matches scalar expf to ~1 ULP).
static void emitCodyWaiteExpF32(raw_indented_ostream &os, StringRef dst,
                                StringRef src, StringRef t0, StringRef t1,
                                StringRef t2, StringRef ki, StringRef width) {
  os << "{\n";
  os.indent();
  os << "__bang_maximum_scalar(" << t0 << ", " << src << ", -87.33654475f, " << width << ");\n"
     << "__bang_minimum_scalar(" << t0 << ", " << t0 << ", 88.37626266f, " << width << ");\n"
     << "__bang_mul_scalar(" << t1 << ", " << t0 << ", 1.4426950408889634f, " << width << ");\n"
     << "__bang_float2int32_rn(" << ki << ", " << t1 << ", " << width << ", 0);\n"
     << "__bang_int322float(" << t1 << ", " << ki << ", " << width << ", 0);\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 0.693145751953125f, " << width << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << width << ");\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 1.428606765330187e-6f, " << width << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << width << ");\n"
     << "__bang_mul_scalar(" << t1 << ", " << t0 << ", 0.0013888889f, " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.008333334f, " << width << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.041666668f, " << width << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.16666667f, " << width << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.5f, " << width << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << width << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << width << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << width << ");\n"
     << "__bang_add_scalar(" << ki << ", " << ki << ", 127, " << width << ");\n"
     << "__bang_mul_scalar(" << ki << ", " << ki << ", 8388608, " << width << ");\n"
     << "__bang_mul(" << dst << ", " << t1 << ", (float*)" << ki << ", " << width << ");\n";
  os.unindent() << "}\n";
}

// General IR-driven cooperative grouped row-selection vectorizer (Pass 4A).
// Matches any BlockId(X) kernel performing row-wise scoring (+ optional sigmoid
// and element-type rounding) + bias addition, grouped top-2 group scoring,
// top-k_group group selection, top-k extraction with lowest-index tie-break,
// optional shared experts appended, and post-selection renormalization/scaling.
// All operands and modes are extracted directly from the MLIR SSA graph with
// zero kernel-name or argument-index assumptions.
struct GroupedRowTopK {
  Value scoresMem, biasMem, outValsMem, outIdsMem;
  Value numExperts, numGroups, topkGroup, totalTopK;
  Value numRows, numShared, scaleVal, flagVal;
  Type scoresElemTy, biasElemTy;
  bool hasSigmoid = false;
  bool roundToScoreTy = false;
  bool hasProceedFallback = false;
  bool flagControlsRenorm = false;
  double sumEps = 0.0;

  static Value stripInt(Value v) {
    while (v) {
      if (auto ic = v.getDefiningOp<arith::IndexCastOp>())
        v = ic.getIn();
      else if (auto ec = v.getDefiningOp<emitc::CastOp>())
        v = ec.getOperand();
      else if (auto es = v.getDefiningOp<arith::ExtSIOp>())
        v = es.getIn();
      else if (auto eu = v.getDefiningOp<arith::ExtUIOp>())
        v = eu.getIn();
      else if (auto tr = v.getDefiningOp<arith::TruncIOp>())
        v = tr.getIn();
      else if (auto uc = v.getDefiningOp<UnrealizedConversionCastOp>()) {
        if (uc->getNumOperands() == 1)
          v = uc->getOperand(0);
        else
          break;
      } else
        break;
    }
    return v;
  }

  static bool isFloatTy(Type t) { return t.isF32() || t.isF16() || t.isBF16(); }

  bool match(gpu::GPUFuncOp fn) {
    bool hasX = false, hasYZ = false;
    fn.walk([&](npu::BlockIdOp bid) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    });
    if (!hasX || hasYZ)
      return false;

    // Lightweight stack-struct store-to-load forwarding: resolve fields stored
    // into local allocas and copied via whole-struct memref load/store.
    auto getPtrBaseOff = [](Value ptr, int64_t &offOut) -> Value {
      offOut = 0;
      while (ptr) {
        if (auto gep = ptr.getDefiningOp<LLVM::GEPOp>()) {
          auto raw = gep.getRawConstantIndices();
          if (raw.size() == 1 && raw[0] != LLVM::GEPOp::kDynamicIndex) {
            int64_t elemBytes = 1;
            if (auto et = gep.getElemType(); et && et->isIntOrFloat())
              elemBytes = std::max<int64_t>(1, et->getIntOrFloatBitWidth() / 8);
            offOut += raw[0] * elemBytes;
            ptr = gep.getBase();
            continue;
          }
          if (raw.size() == 2 && raw[0] == 0 &&
              raw[1] != LLVM::GEPOp::kDynamicIndex) {
            int64_t foff = 0;
            if (auto et = gep.getElemType()) {
              if (auto st = dyn_cast<LLVM::LLVMStructType>(*et)) {
                auto body = st.getBody();
                for (int64_t fi = 0; fi < raw[1] && fi < (int64_t)body.size();
                     ++fi) {
                  int64_t sz = 4;
                  if (body[fi].isIntOrFloat())
                    sz = std::max<int64_t>(1, body[fi].getIntOrFloatBitWidth() / 8);
                  foff = (foff + sz - 1) / sz * sz;
                  foff += sz;
                }
              } else {
                foff = raw[1] * 4;
              }
            }
            offOut += foff;
            ptr = gep.getBase();
            continue;
          }
          break;
        }
        if (auto bc = ptr.getDefiningOp<LLVM::BitcastOp>()) {
          ptr = bc.getArg();
          continue;
        }
        if (auto ac = ptr.getDefiningOp<LLVM::AddrSpaceCastOp>()) {
          ptr = ac.getArg();
          continue;
        }
        if (auto ec = ptr.getDefiningOp<emitc::CastOp>()) {
          ptr = ec.getOperand();
          continue;
        }
        if (auto uc = ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
          if (uc->getNumOperands() == 1) {
            ptr = uc->getOperand(0);
            continue;
          }
        }
        break;
      }
      return ptr;
    };
    llvm::DenseMap<std::pair<Value, int64_t>, Value> localField;
    for (int pass = 0; pass < 3; ++pass) {
      fn.walk([&](Operation *op) {
        if (auto st = dyn_cast<LLVM::StoreOp>(op)) {
          int64_t off = 0;
          Value base = getPtrBaseOff(st.getAddr(), off);
          if (base && base.getDefiningOp<npu::AllocaOp>()) {
            Value val = st.getValue();
            if (auto ld = val.getDefiningOp<LLVM::LoadOp>()) {
              int64_t loff = 0;
              Value lbase = getPtrBaseOff(ld.getAddr(), loff);
              if (auto it = localField.find({lbase, loff});
                  it != localField.end())
                val = it->second;
            }
            localField[{base, off}] = val;
          }
        } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
          if (auto ld = st.getValue().getDefiningOp<memref::LoadOp>()) {
            int64_t soff = 0, loff = 0;
            Value sbase = getPtrBaseOff(st.getMemRef(), soff);
            Value lbase = getPtrBaseOff(ld.getMemref(), loff);
            if (sbase && lbase && sbase.getDefiningOp<npu::AllocaOp>() &&
                lbase.getDefiningOp<npu::AllocaOp>()) {
              SmallVector<std::pair<int64_t, Value>, 8> toCopy;
              for (auto &kv : localField)
                if (kv.first.first == lbase)
                  toCopy.emplace_back(kv.first.second, kv.second);
              for (auto &[foff, fval] : toCopy)
                localField[{sbase, foff}] = fval;
            }
          }
        }
      });
    }
    auto resolveInt = [&](Value v) -> Value {
      for (int depth = 0; depth < 8; ++depth) {
        v = stripInt(v);
        if (auto ld = v.getDefiningOp<LLVM::LoadOp>()) {
          int64_t off = 0;
          Value base = getPtrBaseOff(ld.getAddr(), off);
          if (auto it = localField.find({base, off}); it != localField.end()) {
            v = it->second;
            continue;
          }
        }
        break;
      }
      return stripInt(v);
    };

    // Determine which SSA values depend on BlockId(X) (including 1-hop through
    // local cooperative scratch memrefs storing blockIdX + lane / ng).
    llvm::DenseSet<Value> rowMems;
    auto rawDependsOnX = [](Value root) -> bool {
      SmallVector<Value, 16> wl = {root};
      llvm::DenseSet<Value> vis;
      unsigned steps = 0;
      while (!wl.empty() && steps < 48) {
        Value v = wl.pop_back_val();
        if (!vis.insert(v).second)
          continue;
        ++steps;
        Operation *d = v.getDefiningOp();
        if (!d)
          continue;
        if (auto bid = dyn_cast<npu::BlockIdOp>(d)) {
          if (bid.getDimension() == "X")
            return true;
          continue;
        }
        if (isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                arith::ExtUIOp, arith::TruncIOp, UnrealizedConversionCastOp,
                arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp>(d))
          for (Value o : d->getOperands())
            wl.push_back(o);
      }
      return false;
    };
    fn.walk([&](memref::StoreOp st) {
      auto mr = dyn_cast<MemRefType>(st.getMemRef().getType());
      if (mr && mr.getMemorySpaceAsInt() == 5 && rawDependsOnX(st.getValue()))
        rowMems.insert(st.getMemRef());
    });
    auto dependsOnRow = [&](Value root) -> bool {
      SmallVector<Value, 16> wl = {root};
      llvm::DenseSet<Value> vis;
      unsigned steps = 0;
      while (!wl.empty() && steps < 48) {
        Value v = wl.pop_back_val();
        if (!vis.insert(v).second)
          continue;
        ++steps;
        Operation *d = v.getDefiningOp();
        if (!d)
          continue;
        if (auto bid = dyn_cast<npu::BlockIdOp>(d)) {
          if (bid.getDimension() == "X")
            return true;
          continue;
        }
        if (auto ld = dyn_cast<memref::LoadOp>(d)) {
          if (rowMems.contains(ld.getMemref()))
            return true;
          continue;
        }
        if (isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                arith::ExtUIOp, arith::TruncIOp, UnrealizedConversionCastOp,
                arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp>(d))
          for (Value o : d->getOperands())
            wl.push_back(o);
      }
      return false;
    };

    // Classify 1-D memref arguments by read/write access.
    llvm::DenseMap<Value, bool> hasLoad, hasStore;
    SmallVector<Value, 6> memArgs;
    for (BlockArgument arg : fn.getArguments()) {
      auto mr = dyn_cast<MemRefType>(arg.getType());
      if (mr && mr.getRank() == 1)
        memArgs.push_back(arg);
    }
    fn.walk([&](memref::LoadOp ld) {
      if (auto ba = dyn_cast<BlockArgument>(ld.getMemref()))
        if (ba.getOwner() == &fn.getBody().front())
          hasLoad[ba] = true;
    });
    fn.walk([&](memref::StoreOp st) {
      if (auto ba = dyn_cast<BlockArgument>(st.getMemRef()))
        if (ba.getOwner() == &fn.getBody().front())
          hasStore[ba] = true;
    });
    SmallVector<Value, 4> roFloatMems;
    for (Value m : memArgs) {
      Type et = cast<MemRefType>(m.getType()).getElementType();
      if (hasStore.lookup(m)) {
        if (et.isF32() && !outValsMem)
          outValsMem = m;
        else if (et.isInteger(32) && !outIdsMem)
          outIdsMem = m;
        else
          return false;
      } else if (hasLoad.lookup(m) && isFloatTy(et)) {
        roFloatMems.push_back(m);
      } else if (hasLoad.lookup(m)) {
        return false;
      }
    }
    if (!outValsMem || !outIdsMem || roFloatMems.size() != 2)
      return false;

    auto isFuncArg = [&](Value v) -> bool {
      auto ba = dyn_cast<BlockArgument>(v);
      return ba && ba.getOwner() == &fn.getBody().front();
    };
    auto findRowStrideArg = [&](Value idx) -> Value {
      SmallVector<Value, 16> wl = {idx};
      llvm::DenseSet<Value> vis;
      while (!wl.empty()) {
        Value v = wl.pop_back_val();
        if (!vis.insert(v).second)
          continue;
        Operation *d = v.getDefiningOp();
        if (!d)
          continue;
        if (auto mul = dyn_cast<arith::MulIOp>(d)) {
          Value a = resolveInt(mul.getLhs()), b = resolveInt(mul.getRhs());
          if (dependsOnRow(mul.getLhs()) && isFuncArg(b) &&
              b.getType().isIntOrIndex())
            return b;
          if (dependsOnRow(mul.getRhs()) && isFuncArg(a) &&
              a.getType().isIntOrIndex())
            return a;
        }
        if (isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                arith::ExtUIOp, arith::TruncIOp, arith::AddIOp, arith::SubIOp>(d))
          for (Value o : d->getOperands())
            wl.push_back(o);
      }
      return Value();
    };

    // Distinguish scoresMem (indexed by row * numExperts + col) from biasMem (col).
    for (Value m : roFloatMems) {
      Value strideArg;
      bool rowDep = false;
      fn.walk([&](memref::LoadOp ld) {
        if (ld.getMemref() != m || ld.getIndices().size() != 1)
          return;
        if (dependsOnRow(ld.getIndices()[0]))
          rowDep = true;
        if (!strideArg)
          strideArg = findRowStrideArg(ld.getIndices()[0]);
      });
      if (rowDep && strideArg && !scoresMem) {
        scoresMem = m;
        numExperts = strideArg;
      } else if (!rowDep && !biasMem) {
        biasMem = m;
      }
    }
    if (!scoresMem || !biasMem || !numExperts)
      return false;
    scoresElemTy = cast<MemRefType>(scoresMem.getType()).getElementType();
    biasElemTy = cast<MemRefType>(biasMem.getType()).getElementType();

    // Extract numGroups from divsi(numExperts, numGroups).
    fn.walk([&](arith::DivSIOp div) {
      if (numGroups)
        return;
      if (resolveInt(div.getLhs()) == numExperts) {
        Value rhs = resolveInt(div.getRhs());
        if (isFuncArg(rhs) && rhs != numExperts && rhs.getType().isIntOrIndex())
          numGroups = rhs;
      }
    });
    if (!numGroups)
      return false;

    // Extract totalTopK from outIds/outVals store index `row * totalTopK + k`.
    fn.walk([&](memref::StoreOp st) {
      if (totalTopK)
        return;
      if ((st.getMemRef() == outIdsMem || st.getMemRef() == outValsMem) &&
          st.getIndices().size() == 1) {
        Value s = findRowStrideArg(st.getIndices()[0]);
        if (s && s != numExperts && s != numGroups)
          totalTopK = s;
      }
    });
    if (!totalTopK)
      return false;

    // Optional row bounds guard: `row < numRows`.
    fn.walk([&](arith::CmpIOp cmp) {
      if (numRows)
        return;
      auto pred = cmp.getPredicate();
      if (pred == arith::CmpIPredicate::slt && dependsOnRow(cmp.getLhs())) {
        Value r = resolveInt(cmp.getRhs());
        if (isFuncArg(r) && r != numExperts && r != numGroups && r != totalTopK &&
            r.getType().isIntOrIndex())
          numRows = r;
      }
    });

    // Confirm top-2 group reduction (`cmpf ogt` + `add` inside a loop).
    bool hasTop2Cmp = false;
    fn.walk([&](scf::ForOp f) {
      unsigned ogtCount = 0;
      f.walk([&](arith::CmpFOp c) {
        if (c.getPredicate() == arith::CmpFPredicate::OGT)
          ++ogtCount;
      });
      if (ogtCount >= 2)
        hasTop2Cmp = true;
    });
    if (!hasTop2Cmp)
      return false;

    // Extract topkGroup:
    //   Form A: `numGroups - topkGroup` (clearing bottom groups)
    //   Form B: `scf.for 0..topkGroup` enclosing `scf.for 0..numGroups`
    fn.walk([&](arith::SubIOp sub) {
      if (topkGroup)
        return;
      if (resolveInt(sub.getLhs()) == numGroups) {
        Value rhs = resolveInt(sub.getRhs());
        if (isFuncArg(rhs) && rhs != numExperts && rhs != numGroups &&
            rhs != totalTopK && rhs != numRows && rhs.getType().isIntOrIndex())
          topkGroup = rhs;
      }
    });
    if (!topkGroup) {
      fn.walk([&](scf::ForOp outer) {
        if (topkGroup)
          return;
        if (!matchPattern(outer.getLowerBound(), m_Zero()) ||
            !FloatTile::isUnit(outer.getStep()))
          return;
        Value oub = resolveInt(outer.getUpperBound());
        if (!isFuncArg(oub) || oub == numExperts || oub == numGroups ||
            oub == totalTopK || oub == numRows)
          return;
        bool scansGroups = false;
        outer.walk([&](scf::ForOp inner) {
          if (inner != outer && resolveInt(inner.getUpperBound()) == numGroups)
            scansGroups = true;
        });
        if (scansGroups)
          topkGroup = oub;
      });
    }
    if (!topkGroup)
      return false;

    // Optional numShared from `totalTopK - numShared` as loop bound.
    fn.walk([&](scf::ForOp f) {
      if (numShared)
        return;
      if (auto sub = f.getUpperBound().getDefiningOp<arith::SubIOp>()) {
        if (resolveInt(sub.getLhs()) == totalTopK) {
          Value rhs = resolveInt(sub.getRhs());
          if (isFuncArg(rhs) && rhs != numExperts && rhs != numGroups &&
              rhs != totalTopK && rhs != topkGroup && rhs != numRows &&
              rhs.getType().isIntOrIndex())
            numShared = rhs;
        }
      }
    });

    // Activation & element-type rounding semantics.
    fn.walk([&](Operation *op) {
      if (auto c = dyn_cast<emitc::CallOp>(op)) {
        StringRef nm = c.getCallee();
        if (nm.contains("tanh") || nm.contains("exp"))
          hasSigmoid = true;
      } else if (auto c = dyn_cast<func::CallOp>(op)) {
        StringRef nm = c.getCallee();
        if (nm.contains("tanh") || nm.contains("exp"))
          hasSigmoid = true;
      } else if (auto tr = dyn_cast<arith::TruncFOp>(op)) {
        if (!scoresElemTy.isF32() && tr.getType() == scoresElemTy)
          roundToScoreTy = true;
      }
    });

    // Check for uniform `1.0f / totalTopK` non-finite fallback.
    fn.walk([&](memref::StoreOp st) {
      if (st.getMemRef() != outValsMem)
        return;
      if (auto div = st.getValue().getDefiningOp<emitc::DivOp>()) {
        APFloat c(0.0f);
        if (matchPattern(div->getOperand(0), m_ConstantFloat(&c)) &&
            c.convertToDouble() == 1.0) {
          Value denom = div->getOperand(1);
          if (auto sit = denom.getDefiningOp<arith::SIToFPOp>())
            denom = sit.getIn();
          if (stripInt(denom) == totalTopK)
            hasProceedFallback = true;
        }
      }
    });

    // Extract scaleVal (float/double arg) and flagVal (i1/i8 arg).
    for (BlockArgument arg : fn.getArguments()) {
      if (isa<FloatType>(arg.getType()) && !arg.use_empty()) {
        if (scaleVal)
          return false;
        scaleVal = arg;
      } else if ((arg.getType().isInteger(1) || arg.getType().isInteger(8)) &&
                 !arg.use_empty()) {
        if (flagVal)
          return false;
        flagVal = arg;
      }
    }
    if (!scaleVal || !flagVal)
      return false;

    // Determine whether flagVal controls renormalization (grouped_topk) or
    // output scaling (moe_fused_gate), plus sum epsilon constant.
    auto condUsesFlag = [&](Value c) -> bool {
      if (c == flagVal)
        return true;
      if (auto cmp = c.getDefiningOp<arith::CmpIOp>())
        return cmp.getLhs() == flagVal || cmp.getRhs() == flagVal;
      return false;
    };
    bool matchedFlagMode = false;
    fn.walk([&](emitc::IfOp br) {
      if (matchedFlagMode || !condUsesFlag(br->getOperand(0)))
        return;
      bool hasDivScale = false, hasMulScale = false;
      br.walk([&](emitc::DivOp div) {
        Value lhs = div->getOperand(0);
        if (auto tr = lhs.getDefiningOp<arith::TruncFOp>())
          lhs = tr.getIn();
        if (lhs == scaleVal)
          hasDivScale = true;
      });
      br.walk([&](emitc::MulOp mul) {
        Value a = mul->getOperand(0), b = mul->getOperand(1);
        if (auto tr = a.getDefiningOp<arith::TruncFOp>()) a = tr.getIn();
        if (auto tr = b.getDefiningOp<arith::TruncFOp>()) b = tr.getIn();
        if (a == scaleVal || b == scaleVal)
          hasMulScale = true;
      });
      if (hasDivScale) {
        flagControlsRenorm = true;
        matchedFlagMode = true;
        br.walk([&](scf::ForOp sumLoop) {
          for (Value init : sumLoop.getInitArgs()) {
            APFloat fv(0.0f);
            if (matchPattern(init, m_ConstantFloat(&fv)))
              sumEps = fv.convertToDouble();
          }
        });
      } else if (hasMulScale) {
        flagControlsRenorm = false;
        matchedFlagMode = true;
      }
    });
    return matchedFlagMode;
  }

  void emit(CppEmitter &e) const {
    auto &os = e.ostream();
    auto nm = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };
    auto emitLoad = [&](Type t, StringRef dst, StringRef pk,
                        const std::string &srcExpr, StringRef countExpr,
                        StringRef padExpr) {
      if (t.isF32()) {
        os << "__memcpy(" << dst << ", " << srcExpr << ", (uint32_t)("
           << countExpr << ") * sizeof(float), GDRAM2NRAM);\n";
      } else {
        os << "__memcpy(" << pk << ", " << srcExpr << ", (uint32_t)("
           << countExpr << ") * sizeof(" << nramElem(t) << "), GDRAM2NRAM);\n"
           << toF32Fn(t) << "(" << dst << ", " << pk << ", " << padExpr
           << ");\n";
      }
    };

    const int maxN = hasProceedFallback ? 2048 : 1024;
    const char *negSentinel =
        hasProceedFallback ? "-INFINITY" : "-3.402823466e+38f";

    os << "{\n";
    os.indent();
    os << "const int64_t _gr_ne = (int64_t)" << nm(numExperts) << ";\n"
       << "const int64_t _gr_ng = (int64_t)" << nm(numGroups) << ";\n"
       << "const int64_t _gr_tkg = (int64_t)" << nm(topkGroup) << ";\n"
       << "const int64_t _gr_tk = (int64_t)" << nm(totalTopK) << ";\n"
       << "const int64_t _gr_sh = "
       << (numShared ? ("(int64_t)" + nm(numShared).str()) : "0LL") << ";\n"
       << "const bool _gr_fast = (_gr_ne > 0 && _gr_ne <= " << maxN << ") &&\n"
       << "    (_gr_ng > 0 && _gr_ng <= 32 && (_gr_ne % _gr_ng) == 0 && (_gr_ne / _gr_ng) >= 2) &&\n"
       << "    (_gr_tkg > 0 && _gr_tkg <= _gr_ng) &&\n"
       << "    (_gr_tk > 0 && _gr_tk <= 64 && _gr_sh >= 0 && _gr_sh < _gr_tk);\n"
       << "if (_gr_fast) {\n";
    os.indent();
    os << "const int64_t _gr_row = (int64_t)taskIdX;\n";
    if (numRows)
      os << "if (_gr_row >= (int64_t)" << nm(numRows) << ") return;\n";
    os << "const int32_t _gr_G = (int32_t)(_gr_ne / _gr_ng);\n"
       << "const uint32_t _gr_w = (uint32_t)((_gr_ne + 63LL) & ~63LL);\n"
       << "__nram__ float _gr_raw[" << maxN << "], _gr_rt[" << maxN
       << "], _gr_bi[" << maxN << "], _gr_sel[" << maxN << "];\n"
       << "__nram__ float _gr_t0[" << maxN << "], _gr_gbuf[" << maxN << "];\n"
       << "__nram__ float _gr_pk[64], _gr_outv[64];\n"
       << "__nram__ int32_t _gr_outid[64];\n";
    if (hasProceedFallback)
      os << "__nram__ float _gr_fin[" << maxN << "];\n";
    if (hasSigmoid)
      os << "__nram__ float _gr_t1[" << maxN << "], _gr_t2[" << maxN
         << "];\n__nram__ int32_t _gr_ki[" << maxN << "];\n";
    if (!scoresElemTy.isF32())
      os << "__nram__ " << nramElem(scoresElemTy) << " _gr_spk[" << maxN
         << "];\n";
    if (!biasElemTy.isF32())
      os << "__nram__ " << nramElem(biasElemTy) << " _gr_bpk[" << maxN
         << "];\n";
    emitLoad(scoresElemTy, "_gr_raw", "_gr_spk",
             (nm(scoresMem) + " + _gr_row * _gr_ne").str(), "_gr_ne", "_gr_w");
    emitLoad(biasElemTy, "_gr_bi", "_gr_bpk", nm(biasMem).str(), "_gr_ne",
             "_gr_w");
    if (hasProceedFallback) {
      os << "__bang_active_abs(_gr_t0, _gr_raw, _gr_w);\n"
         << "__bang_le_scalar(_gr_fin, _gr_t0, 3.402823466e+38f, _gr_w);\n";
    }
    if (!hasSigmoid) {
      os << "__memcpy(_gr_rt, _gr_raw, _gr_w * sizeof(float), NRAM2NRAM);\n";
    } else {
      os << "__bang_ge_scalar(_gr_t1, _gr_raw, 0.0f, _gr_w);\n"
         << "__bang_active_abs(_gr_t0, _gr_raw, _gr_w);\n"
         << "__bang_mul_scalar(_gr_t0, _gr_t0, -1.0f, _gr_w);\n";
      emitCodyWaiteExpF32(os, "_gr_rt", "_gr_t0", "_gr_t0", "_gr_gbuf",
                          "_gr_t2", "_gr_ki", "_gr_w");
      os << "__bang_add_scalar(_gr_t0, _gr_rt, 1.0f, _gr_w);\n"
         << "__bang_sub_scalar(_gr_t2, 1.0f, _gr_t1, _gr_w);\n"
         << "__bang_mul(_gr_t2, _gr_t2, _gr_rt, _gr_w);\n"
         << "__bang_add(_gr_t2, _gr_t2, _gr_t1, _gr_w);\n"
         << "__bang_div(_gr_rt, _gr_t2, _gr_t0, _gr_w);\n";
      if (roundToScoreTy && !scoresElemTy.isF32()) {
        os << fromF32Fn(scoresElemTy) << "(_gr_spk, _gr_rt, _gr_w);\n"
           << toF32Fn(scoresElemTy) << "(_gr_rt, _gr_spk, _gr_w);\n";
      }
    }
    if (roundToScoreTy && !scoresElemTy.isF32() &&
        scoresElemTy != biasElemTy) {
      os << fromF32Fn(scoresElemTy) << "(_gr_spk, _gr_bi, _gr_w);\n"
         << toF32Fn(scoresElemTy) << "(_gr_bi, _gr_spk, _gr_w);\n";
    }
    os << "__bang_add(_gr_sel, _gr_rt, _gr_bi, _gr_w);\n";
    if (roundToScoreTy && !scoresElemTy.isF32()) {
      os << fromF32Fn(scoresElemTy) << "(_gr_spk, _gr_sel, _gr_w);\n"
         << toF32Fn(scoresElemTy) << "(_gr_sel, _gr_spk, _gr_w);\n";
    }
    os << "for (int64_t _i = _gr_ne; _i < (int64_t)_gr_w; ++_i) _gr_sel[_i] = "
       << negSentinel << ";\n"
       << "__bang_ne(_gr_t0, _gr_sel, _gr_sel, _gr_w);\n";
    if (hasProceedFallback) {
      os << "if (__bang_sum(_gr_t0, _gr_w) != 0.0f) {\n"
         << "  for (int64_t _i = 0; _i < _gr_ne; ++_i) if (!(_gr_sel[_i] == _gr_sel[_i])) _gr_sel[_i] = -INFINITY;\n"
         << "}\n";
    } else {
      os << "if (__bang_sum(_gr_t0, _gr_w) == 0.0f) {\n";
      os.indent();
    }
    os << "float _gr_gs[32];\n"
       << "int32_t _gr_gsel[32];\n"
       << "const uint32_t _gr_gw = (uint32_t)((_gr_G + 63) & ~63);\n"
       << "__bang_write_value(_gr_gbuf, _gr_gw, " << negSentinel << ");\n"
       << "for (int32_t _g = 0; _g < (int32_t)_gr_ng; ++_g) {\n"
       << "  _gr_gsel[_g] = 0;\n"
       << "  __memcpy(_gr_gbuf, _gr_sel + _g * _gr_G, (uint32_t)_gr_G * sizeof(float), NRAM2NRAM);\n"
       << "  __bang_argmax(_gr_pk, _gr_gbuf, _gr_gw);\n"
       << "  const float _m1 = _gr_pk[0];\n"
       << "  float _m2 = " << negSentinel << ";\n"
       << "  if (_m1 != " << negSentinel << ") {\n"
       << "    __bang_eq_scalar(_gr_t0, _gr_gbuf, _m1, _gr_gw);\n"
       << "    const uint32_t _i1 = __bang_findfirst1(_gr_t0, _gr_gw);\n"
       << "    _gr_gbuf[_i1] = " << negSentinel << ";\n"
       << "    __bang_argmax(_gr_pk, _gr_gbuf, _gr_gw);\n"
       << "    _m2 = _gr_pk[0];\n"
       << "  }\n";
    if (!roundToScoreTy || scoresElemTy.isF32()) {
      os << "  _gr_gs[_g] = _m1 + _m2;\n";
    } else {
      os << "  _gr_t0[0] = _m1 + _m2;\n"
         << "  " << fromF32Fn(scoresElemTy) << "(_gr_spk, _gr_t0, 64);\n"
         << "  " << toF32Fn(scoresElemTy) << "(_gr_t0, _gr_spk, 64);\n"
         << "  _gr_gs[_g] = _gr_t0[0];\n";
    }
    os << "}\n"
       << "int32_t _gr_proceed = 1;\n"
       << "for (int32_t _r = 0; _r < (int32_t)_gr_tkg; ++_r) {\n"
       << "  float _bv = -INFINITY;\n"
       << "  int32_t _bg = -1;\n"
       << "  for (int32_t _g = 0; _g < (int32_t)_gr_ng; ++_g) {\n"
       << "    if (!_gr_gsel[_g] && (_bg < 0 || _gr_gs[_g] > _bv)) {\n"
       << "      _bv = _gr_gs[_g]; _bg = _g;\n"
       << "    }\n"
       << "  }\n"
       << "  if (_bg < 0"
       << (hasProceedFallback ? " || _bv == -INFINITY" : "")
       << ") { _gr_proceed = 0; break; }\n"
       << "  _gr_gsel[_bg] = 1;\n"
       << "}\n"
       << "const int64_t _gr_ooff = _gr_row * _gr_tk;\n";
    if (hasProceedFallback) {
      os << "if (!_gr_proceed) {\n"
         << "  const float _invk = 1.0f / (float)_gr_tk;\n"
         << "  for (int32_t _r = 0; _r < (int32_t)_gr_tk; ++_r) { _gr_outid[_r] = _r; _gr_outv[_r] = _invk; }\n"
         << "  __memcpy(" << nm(outIdsMem)
         << " + _gr_ooff, _gr_outid, (uint32_t)_gr_tk * sizeof(int32_t), NRAM2GDRAM);\n"
         << "  __memcpy(" << nm(outValsMem)
         << " + _gr_ooff, _gr_outv, (uint32_t)_gr_tk * sizeof(float), NRAM2GDRAM);\n"
         << "  return;\n"
         << "}\n";
    } else {
      os << "(void)_gr_proceed;\n";
    }
    os << "__bang_write_value(_gr_gbuf, _gr_gw, " << negSentinel << ");\n"
       << "for (int32_t _g = 0; _g < (int32_t)_gr_ng; ++_g) {\n"
       << "  if (!_gr_gsel[_g]) __memcpy(_gr_sel + _g * _gr_G, _gr_gbuf, (uint32_t)_gr_G * sizeof(float), NRAM2NRAM);\n"
       << "}\n";
    if (hasProceedFallback) {
      os << "for (int64_t _i = _gr_ne; _i < (int64_t)_gr_w; ++_i) _gr_fin[_i] = 1.0f;\n"
         << "if (__bang_sum(_gr_fin, _gr_w) < (float)_gr_w) {\n"
         << "  for (int64_t _i = 0; _i < _gr_ne; ++_i) if (_gr_fin[_i] == 0.0f) _gr_sel[_i] = -INFINITY;\n"
         << "}\n";
    }
    os << "const int32_t _gr_rtk = (int32_t)(_gr_tk - _gr_sh);\n"
       << "float _gr_osum = (float)" << sumEps << ";\n"
       << "for (int32_t _k = 0; _k < _gr_rtk; ++_k) {\n"
       << "  __bang_argmax(_gr_pk, _gr_sel, _gr_w);\n"
       << "  const float _bv = _gr_pk[0];\n"
       << "  int32_t _be = 0;\n"
       << "  if (_bv != " << negSentinel << ") {\n"
       << "    __bang_eq_scalar(_gr_t0, _gr_sel, _bv, _gr_w);\n"
       << "    _be = (int32_t)__bang_findfirst1(_gr_t0, _gr_w);\n"
       << "    _gr_sel[_be] = " << negSentinel << ";\n"
       << "  }\n"
       << "  _gr_outid[_k] = _be;\n"
       << "  _gr_outv[_k] = _gr_rt[_be];\n"
       << "  _gr_osum += _gr_rt[_be];\n"
       << "}\n"
       << "const float _gr_sc0 = (float)" << nm(scaleVal) << ";\n";
    if (numShared) {
      os << "for (int32_t _i = 0; _i < (int32_t)_gr_sh; ++_i) {\n"
         << "  _gr_outid[_gr_rtk + _i] = (int32_t)(_gr_ne + _i);\n"
         << "  _gr_outv[_gr_rtk + _i] = _gr_osum / _gr_sc0;\n"
         << "}\n";
    }
    if (flagControlsRenorm) {
      os << "float _gr_mul = _gr_sc0;\n"
         << "if (" << nm(flagVal) << " != 0) _gr_mul /= _gr_osum;\n";
    } else {
      os << "const float _gr_inv = 1.0f / _gr_osum;\n"
         << "const float _gr_mul = (" << nm(flagVal)
         << " != 0) ? (_gr_inv * _gr_sc0) : _gr_inv;\n";
    }
    os << "for (int32_t _i = 0; _i < (int32_t)_gr_tk; ++_i) _gr_outv[_i] *= _gr_mul;\n"
       << "__memcpy(" << nm(outIdsMem)
       << " + _gr_ooff, _gr_outid, (uint32_t)_gr_tk * sizeof(int32_t), NRAM2GDRAM);\n"
       << "__memcpy(" << nm(outValsMem)
       << " + _gr_ooff, _gr_outv, (uint32_t)_gr_tk * sizeof(float), NRAM2GDRAM);\n"
       << "return;\n";
    if (!hasProceedFallback)
      os.unindent() << "}\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
  }
};

// General IR-driven block softmax + top-K mass accumulation + prefix threshold
// bitmask vectorizer (Pass 4B). Matches any BlockId(X) kernel taking a 2-D
// [rows, W] block of logits, accumulating per-row top-K softmax probabilities
// into a W-wide mass vector, selecting the descending mass prefix up to top_p,
// and applying a bit-exact -INFINITY mask to unselected columns.
struct BlockRowTopKMask {
  Value srcMem, dstMem, rowsVal, topPVal;
  Type elemTy;
  int64_t rowWidth = 0;
  int64_t kTop = 0;
  double epsFloor = 1e-9;

  bool match(gpu::GPUFuncOp fn) {
    bool hasX = false, hasYZ = false;
    fn.walk([&](npu::BlockIdOp bid) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    });
    if (!hasX || hasYZ)
      return false;

    // Identify unique read-only srcMem and write-only dstMem (through both
    // memref ops and unrealized_conversion_cast -> llvm ptr load/store).
    auto traceAccess = [](Value mem, bool &isRead, bool &isWrite) {
      SmallVector<Value, 16> wl = {mem};
      llvm::DenseSet<Value> vis;
      while (!wl.empty()) {
        Value v = wl.pop_back_val();
        if (!vis.insert(v).second)
          continue;
        for (Operation *u : v.getUsers()) {
          if (isa<memref::LoadOp, LLVM::LoadOp>(u))
            isRead = true;
          else if (auto c = dyn_cast<func::CallOp>(u);
                   c && c.getCallee().contains("ldg"))
            isRead = true;
          else if (isa<memref::StoreOp, LLVM::StoreOp>(u))
            isWrite = true;
          else if (isa<UnrealizedConversionCastOp, LLVM::GEPOp,
                       LLVM::BitcastOp, LLVM::AddrSpaceCastOp,
                       emitc::CastOp>(u))
            for (Value r : u->getResults())
              wl.push_back(r);
        }
      }
    };

    for (BlockArgument arg : fn.getArguments()) {
      auto mr = dyn_cast<MemRefType>(arg.getType());
      if (!mr)
        continue;
      Type et = mr.getElementType();
      if (mr.getRank() != 1 || !(et.isF32() || et.isF16() || et.isBF16()))
        return false;
      bool r = false, w = false;
      traceAccess(arg, r, w);
      if (r && !w && !srcMem)
        srcMem = arg;
      else if (w && !r && !dstMem)
        dstMem = arg;
      else
        return false;
    }
    if (!srcMem || !dstMem)
      return false;
    elemTy = cast<MemRefType>(srcMem.getType()).getElementType();
    if (cast<MemRefType>(dstMem.getType()).getElementType() != elemTy)
      return false;

    auto isFuncArg = [&](Value v) -> bool {
      auto ba = dyn_cast<BlockArgument>(v);
      return ba && ba.getOwner() == &fn.getBody().front();
    };
    auto isBlockX = [](Value v) -> bool {
      v = GroupedRowTopK::stripInt(v);
      auto bid = v.getDefiningOp<npu::BlockIdOp>();
      return bid && bid.getDimension() == "X";
    };

    // Extract (rowsVal, rowWidth) from `blockIdX * rows * W`.
    fn.walk([&](arith::MulIOp mul) {
      if (rowsVal)
        return;
      APInt c;
      Value other;
      if (matchPattern(mul.getRhs(), m_ConstantInt(&c)))
        other = mul.getLhs();
      else if (matchPattern(mul.getLhs(), m_ConstantInt(&c)))
        other = mul.getRhs();
      else
        return;
      int64_t w = c.getSExtValue();
      if (w < 64 || w > 512 || (w & (w - 1)) != 0)
        return;
      auto inner = GroupedRowTopK::stripInt(other).getDefiningOp<arith::MulIOp>();
      if (!inner)
        return;
      Value a = GroupedRowTopK::stripInt(inner.getLhs());
      Value b = GroupedRowTopK::stripInt(inner.getRhs());
      if (isBlockX(a) && isFuncArg(b) && b.getType().isIntOrIndex()) {
        rowsVal = b;
        rowWidth = w;
      } else if (isBlockX(b) && isFuncArg(a) && a.getType().isIntOrIndex()) {
        rowsVal = a;
        rowWidth = w;
      }
    });
    if (!rowsVal || !rowWidth)
      return false;

    // Extract topPVal from `topP >= 1.0f` AND `cum < topP`.
    llvm::DenseSet<Value> geOne, ltCand;
    fn.walk([&](arith::CmpFOp cmp) {
      if (cmp.getPredicate() == arith::CmpFPredicate::OGE) {
        APFloat c(0.0f);
        if (isFuncArg(cmp.getLhs()) && cmp.getLhs().getType().isF32() &&
            matchPattern(cmp.getRhs(), m_ConstantFloat(&c)) &&
            c.convertToDouble() == 1.0)
          geOne.insert(cmp.getLhs());
      } else if (cmp.getPredicate() == arith::CmpFPredicate::OLT) {
        if (isFuncArg(cmp.getRhs()) && cmp.getRhs().getType().isF32())
          ltCand.insert(cmp.getRhs());
      }
    });
    for (Value v : geOne) {
      if (ltCand.contains(v)) {
        topPVal = v;
        break;
      }
    }
    if (!topPVal)
      return false;

    // Confirm exp/exp2, -INFINITY, small positive eps floor, and top-K loop.
    bool hasExp = false, hasNegInf = false, hasEps = false;
    fn.walk([&](Operation *op) {
      if (auto c = dyn_cast<func::CallOp>(op)) {
        if (c.getCallee().contains("exp"))
          hasExp = true;
      } else if (auto c = dyn_cast<emitc::CallOp>(op)) {
        if (c.getCallee().contains("exp"))
          hasExp = true;
      } else if (auto cst = dyn_cast<arith::ConstantOp>(op)) {
        if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) {
          APFloat fv = fa.getValue();
          if (fv.isInfinity() && fv.isNegative())
            hasNegInf = true;
        }
      } else if (auto mx = dyn_cast<arith::MaxNumFOp>(op)) {
        APFloat fv(0.0f);
        if (matchPattern(mx.getRhs(), m_ConstantFloat(&fv)) ||
            matchPattern(mx.getLhs(), m_ConstantFloat(&fv))) {
          double d = fv.convertToDouble();
          if (d > 0.0 && d < 1e-3) {
            epsFloor = d;
            hasEps = true;
          }
        }
      } else if (auto f = dyn_cast<scf::ForOp>(op)) {
        APInt ub;
        if (!kTop && matchPattern(f.getLowerBound(), m_One()) &&
            FloatTile::isUnit(f.getStep()) &&
            matchPattern(f.getUpperBound(), m_ConstantInt(&ub))) {
          int64_t k = ub.getSExtValue();
          if (k >= 2 && k <= 32) {
            bool hasMax = false;
            f.walk([&](arith::MaxNumFOp) { hasMax = true; });
            if (hasMax)
              kTop = k;
          }
        }
      }
    });
    return hasExp && hasNegInf && hasEps && kTop > 0;
  }

  void emit(CppEmitter &e) const {
    auto &os = e.ostream();
    auto nm = [&](Value v) { return e.getOrCreateName(v); };
    const bool isF32 = elemTy.isF32();
    const bool isF16 = elemTy.isF16();
    const char *uType = isF32 ? "uint32_t" : "uint16_t";
    const char *nramType = isF32 ? "float" : (isF16 ? "half" : "__bang_bfloat16");
    const char *toF32 = isF16 ? "__bang_half2float" : "__bang_bfloat162float";
    const char *allOnes = isF32 ? "0xffffffffu" : "0xffffu";
    const char *negInfBits =
        isF32 ? "0xff800000u" : (isF16 ? "0xfc00u" : "0xff80u");
    const int64_t W = rowWidth;
    std::string wStr = std::to_string(W);

    os << "{\n";
    os.indent();
    os << "const int32_t _bm_rows = (int32_t)" << nm(rowsVal) << ";\n"
       << "if (_bm_rows > 0 && _bm_rows <= 32) {\n";
    os.indent();
    os << "const int64_t _bm_base = (int64_t)taskIdX * (int64_t)_bm_rows * "
       << W << ";\n"
       << "const uint32_t _bm_tot_elems = (uint32_t)(_bm_rows * " << W << ");\n"
       << "__nram__ float _bm_xf[32 * " << W << "];\n"
       << "__nram__ " << uType << " _bm_raw[32 * " << W << "], _bm_km[" << W
       << "], _bm_im[" << W << "];\n"
       << "__nram__ float _bm_mass[" << W << "], _bm_rem[" << W << "], _bm_ex["
       << W << "], _bm_eq[" << W << "];\n"
       << "__nram__ float _bm_t0[" << W << "], _bm_t1[" << W << "], _bm_t2["
       << W << "], _bm_pk[64];\n"
       << "__nram__ int32_t _bm_ki[" << W << "];\n"
       << "__memcpy(_bm_raw, " << nm(srcMem)
       << " + _bm_base, _bm_tot_elems * sizeof(" << uType
       << "), GDRAM2NRAM);\n";
    if (isF32)
      os << "__memcpy(_bm_xf, _bm_raw, _bm_tot_elems * sizeof(float), NRAM2NRAM);\n";
    else
      os << toF32 << "(_bm_xf, (const " << nramType
         << "*)_bm_raw, _bm_tot_elems);\n";
    os << "__bang_write_value(_bm_mass, " << W << ", 0.0f);\n"
       << "for (int32_t _r = 0; _r < _bm_rows; ++_r) {\n";
    os.indent();
    os << "float *_row = _bm_xf + _r * " << W << ";\n"
       << "__bang_add_scalar(_bm_rem, _row, 0.0f, " << W << ");\n"
       << "__bang_argmax(_bm_pk, _bm_rem, " << W << ");\n"
       << "const float _rmax = _bm_pk[0];\n"
       << "__bang_sub_scalar(_bm_ex, _row, _rmax, " << W << ");\n";
    emitCodyWaiteExpF32(os, "_bm_ex", "_bm_ex", "_bm_t0", "_bm_t1", "_bm_t2",
                        "_bm_ki", wStr);
    os << "const float _inv_den = 1.0f / __bang_sum(_bm_ex, " << W << ");\n"
       << "for (int _k = 0; _k < " << kTop << "; ++_k) {\n"
       << "  __bang_argmax(_bm_pk, _bm_rem, " << W << ");\n"
       << "  __bang_eq_scalar(_bm_eq, _bm_rem, _bm_pk[0], " << W << ");\n"
       << "  const uint32_t _idx = __bang_findfirst1(_bm_eq, " << W << ");\n"
       << "  _bm_rem[_idx] = -INFINITY;\n"
       << "  _bm_mass[_idx] += _bm_ex[_idx] * _inv_den;\n"
       << "}\n";
    os.unindent() << "}\n"
       << "__bang_write_value(_bm_km, " << W << ", (" << uType << ")0);\n"
       << "__bang_write_value(_bm_im, " << W << ", (" << uType << ")"
       << negInfBits << ");\n"
       << "const float _bm_topp = " << nm(topPVal) << ";\n"
       << "if (_bm_topp >= 1.0f) {\n"
       << "  bool _any = false;\n"
       << "  for (int _e = 0; _e < " << W << "; ++_e) {\n"
       << "    if (_bm_mass[_e] > 0.0f) {\n"
       << "      _bm_km[_e] = (" << uType << ")" << allOnes << ";\n"
       << "      _bm_im[_e] = (" << uType << ")0;\n"
       << "      _any = true;\n"
       << "    }\n"
       << "  }\n"
       << "  if (!_any) { _bm_km[0] = (" << uType << ")" << allOnes
       << "; _bm_im[0] = (" << uType << ")0; }\n"
       << "} else {\n"
       << "  float _tot = __bang_sum(_bm_mass, " << W << ");\n"
       << "  if (_tot < (float)" << epsFloor << ") _tot = (float)" << epsFloor
       << ";\n"
       << "  float _cum = 0.0f;\n"
       << "  for (int _k = 0; _k < " << W << "; ++_k) {\n"
       << "    if (_k > 0 && (_cum / _tot) >= _bm_topp) break;\n"
       << "    __bang_argmax(_bm_pk, _bm_mass, " << W << ");\n"
       << "    const float _mv = _bm_pk[0];\n"
       << "    __bang_eq_scalar(_bm_eq, _bm_mass, _mv, " << W << ");\n"
       << "    const uint32_t _e = __bang_findfirst1(_bm_eq, " << W << ");\n"
       << "    _bm_mass[_e] = -1.0f;\n"
       << "    _bm_km[_e] = (" << uType << ")" << allOnes << ";\n"
       << "    _bm_im[_e] = (" << uType << ")0;\n"
       << "    _cum += _mv;\n"
       << "  }\n"
       << "}\n"
       << "for (int32_t _r = 0; _r < _bm_rows; ++_r) {\n"
       << "  " << uType << " *_dst = _bm_raw + _r * " << W << ";\n"
       << "  __bang_band(_dst, _dst, _bm_km, " << W << ");\n"
       << "  __bang_bor(_dst, _dst, _bm_im, " << W << ");\n"
       << "}\n"
       << "__memcpy(" << nm(dstMem)
       << " + _bm_base, _bm_raw, _bm_tot_elems * sizeof(" << uType
       << "), NRAM2GDRAM);\n"
       << "return;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
  }
};

// ============================================================================
// Pass 5A: MatrixStateRecurrence
// General IR-driven NRAM-resident 2-D matrix-state recurrence pass.
// Recognizes two equivalent forms of gated linear-attention / delta-rule state
// updates S[Dv, Dk] (D in {64, 128}) directly from MLIR SSA dataflow without
// hardcoded argument indices or struct byte offsets:
//   Mode A (multi-token): BlockId(X,Y) with init loop 0..D*D into block-private
//     workspace -> token loop (q/k load + optional L2 norm, exp(g), beta,
//     S@k matvec, rank-1 update, S@q output) -> finalize loop 0..D*D.
//   Mode B (single-token Z-distributed): BlockId(X,Y,Z) where taskDimZ == D
//     distributes Dv rows across Z; coalesces all D rows onto taskIdZ == 0 in
//     NRAM for bulk DMA + vectorized matvec / rank-1 update.
// ============================================================================
struct MatrixStateRecurrence {
  bool isModeB = false;
  int dim = 0;
  scf::ForOp initLoop, tokenLoop, finLoop;

  // Common extracted SSA values (all live before initLoop, or in pureSlice).
  Value initMem, initBase, initS2, initS3;
  Value finMem, finBase, finS2, finS3;
  Value finS2Cond, finS2Then, finS2Else; // Mode B conditional finS2
  Value qMem, kMem, vMem, gMem, bMem, outMem;
  Value scaleVal, normFlag;
  Type dataTy, gateTy;

  // Mode A: per-token linear address components (baseTerms + t * step)
  Value tokBegin, tokEnd;
  SmallVector<Value, 3> qBaseTerms, kBaseTerms, vBaseTerms, gBaseTerms,
      bBaseTerms, oBaseTerms;
  Value qStep, kStep, vStep, gStep, bStep, oStep;
  SmallVector<Operation *, 24> modeAPrepOps;

  // Mode B: single-token bases (defined before initLoop) + g/beta/norm slice
  SmallVector<Value, 3> qBaseB, kBaseB, vBaseB, oBaseB;
  Value gIdxB, bIdxB;

  static Value stripI(Value v) { return GroupedRowTopK::stripInt(v); }
  static Value stripF(Value v) {
    while (v) {
      if (auto e = v.getDefiningOp<arith::ExtFOp>())
        v = e.getIn();
      else if (auto t = v.getDefiningOp<arith::TruncFOp>())
        v = t.getIn();
      else
        break;
    }
    return v;
  }
  static bool isCallContaining(Operation *op, StringRef needle) {
    if (auto c = dyn_cast<func::CallOp>(op))
      return c.getCallee().contains(needle);
    if (auto c = dyn_cast<emitc::CallOp>(op))
      return c.getCallee().contains(needle);
    return false;
  }
  static bool isFloatElem(Type t) {
    return t.isF32() || t.isF16() || t.isBF16();
  }
  static void collectAddTerms(Value v, SmallVectorImpl<Value> &out) {
    v = stripI(v);
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      collectAddTerms(add.getLhs(), out);
      collectAddTerms(add.getRhs(), out);
    } else {
      out.push_back(v);
    }
  }
  static bool dependsOnValue(Value root, Value target) {
    SmallVector<Value, 16> wl = {root};
    llvm::DenseSet<Value> vis;
    unsigned n = 0;
    while (!wl.empty() && n < 32) {
      Value v = wl.pop_back_val();
      if (v == target)
        return true;
      if (!vis.insert(v).second)
        continue;
      ++n;
      if (Operation *d = v.getDefiningOp()) {
        if (isa<arith::IndexCastOp, emitc::CastOp, arith::ExtSIOp,
                arith::ExtUIOp, arith::TruncIOp, UnrealizedConversionCastOp,
                arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
                arith::RemSIOp, arith::DivUIOp, arith::RemUIOp>(d))
          for (Value o : d->getOperands())
            wl.push_back(o);
      }
    }
    return false;
  }
  static bool isBlockDim(Value v, StringRef dimName) {
    v = stripI(v);
    auto bid = v.getDefiningOp<npu::BlockIdOp>();
    return bid && bid.getDimension() == dimName;
  }

  // Decompose `baseTerms + t * step (+ innerIv)` inside a token loop.
  static bool parseTokenLinear(Value idx, Value tIv, Value innerIv,
                               SmallVectorImpl<Value> &baseTerms,
                               Value &stepOut) {
    SmallVector<Value, 6> terms;
    collectAddTerms(idx, terms);
    baseTerms.clear();
    stepOut = Value();
    bool sawInner = !innerIv;
    for (Value tm : terms) {
      Value s = stripI(tm);
      if (innerIv && s == innerIv) {
        sawInner = true;
        continue;
      }
      if (auto mul = s.getDefiningOp<arith::MulIOp>()) {
        Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
        if (a == tIv && !dependsOnValue(b, tIv)) {
          stepOut = b;
          continue;
        }
        if (b == tIv && !dependsOnValue(a, tIv)) {
          stepOut = a;
          continue;
        }
      }
      if (!dependsOnValue(s, tIv) && (!innerIv || !dependsOnValue(s, innerIv)))
        baseTerms.push_back(s);
      else
        return false;
    }
    return stepOut && sawInner && !baseTerms.empty();
  }

  // Decompose Mode A init/fin index: `base + (iv % D) * s2 + (iv / D) * s3`.
  static bool parse2DStateIdx(Value idx, Value iv, int D, Value &baseOut,
                              Value &s2Out, Value &s3Out) {
    SmallVector<Value, 6> terms;
    collectAddTerms(idx, terms);
    baseOut = s2Out = s3Out = Value();
    for (Value tm : terms) {
      Value s = stripI(tm);
      if (auto mul = s.getDefiningOp<arith::MulIOp>()) {
        auto checkDivRem = [&](Value lhs, Value rhs) -> bool {
          lhs = stripI(lhs);
          rhs = stripI(rhs);
          APInt c;
          if (isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(
                  lhs.getDefiningOp())) {
            Operation *rem = lhs.getDefiningOp();
            if (stripI(rem->getOperand(0)) == iv &&
                matchPattern(rem->getOperand(1), m_ConstantInt(&c)) &&
                c.getSExtValue() == D) {
              s2Out = rhs;
              return true;
            }
          }
          if (isa_and_nonnull<arith::DivSIOp, arith::DivUIOp>(
                  lhs.getDefiningOp())) {
            Operation *div = lhs.getDefiningOp();
            if (stripI(div->getOperand(0)) == iv &&
                matchPattern(div->getOperand(1), m_ConstantInt(&c)) &&
                c.getSExtValue() == D) {
              s3Out = rhs;
              return true;
            }
          }
          return false;
        };
        if (checkDivRem(mul.getLhs(), mul.getRhs()) ||
            checkDivRem(mul.getRhs(), mul.getLhs()))
          continue;
      }
      if (!dependsOnValue(s, iv) && !baseOut)
        baseOut = s;
      else
        return false;
    }
    return baseOut && s2Out && s3Out;
  }

  bool matchModeA(gpu::GPUFuncOp fn) {
    Value wsMem;
    // Find initLoop: `scf.for 0..D*D` storing loaded initMem into f32 wsMem.
    fn.walk([&](scf::ForOp f) {
      if (initLoop)
        return;
      APInt ub;
      if (!matchPattern(f.getLowerBound(), m_Zero()) ||
          !FloatTile::isUnit(f.getStep()) ||
          !matchPattern(f.getUpperBound(), m_ConstantInt(&ub)))
        return;
      int64_t n = ub.getSExtValue();
      int d = (n == 4096) ? 64 : ((n == 16384) ? 128 : 0);
      if (!d)
        return;
      memref::LoadOp ld;
      memref::StoreOp st;
      unsigned lds = 0, sts = 0;
      f.walk([&](memref::LoadOp op) {
        ld = op;
        ++lds;
      });
      f.walk([&](memref::StoreOp op) {
        st = op;
        ++sts;
      });
      if (lds != 1 || sts != 1 || stripF(st.getValue()) != ld)
        return;
      auto wsMr = dyn_cast<MemRefType>(st.getMemRef().getType());
      auto inMr = dyn_cast<MemRefType>(ld.getMemref().getType());
      if (!wsMr || !wsMr.getElementType().isF32() || !inMr ||
          !isFloatElem(inMr.getElementType()))
        return;
      if (!isa<BlockArgument>(st.getMemRef()) ||
          !isa<BlockArgument>(ld.getMemref()))
        return;
      Value b, s2, s3;
      if (!parse2DStateIdx(ld.getIndices()[0], f.getInductionVar(), d, b, s2,
                           s3))
        return;
      initLoop = f;
      dim = d;
      wsMem = st.getMemRef();
      initMem = ld.getMemref();
      initBase = b;
      initS2 = s2;
      initS3 = s3;
      dataTy = inMr.getElementType();
    });
    if (!initLoop)
      return false;

    // Locate sibling tokenLoop and finLoop in the same block after initLoop.
    Block *blk = initLoop->getBlock();
    bool pastInit = false;
    for (Operation &op : blk->without_terminator()) {
      if (&op == initLoop.getOperation()) {
        pastInit = true;
        continue;
      }
      if (!pastInit)
        continue;
      if (auto f = dyn_cast<scf::ForOp>(op)) {
        if (!tokenLoop) {
          if (!FloatTile::isUnit(f.getStep()))
            return false;
          tokenLoop = f;
        } else if (!finLoop) {
          APInt ub;
          if (!matchPattern(f.getLowerBound(), m_Zero()) ||
              !FloatTile::isUnit(f.getStep()) ||
              !matchPattern(f.getUpperBound(), m_ConstantInt(&ub)) ||
              ub.getSExtValue() != dim * dim)
            return false;
          finLoop = f;
        }
      }
    }
    if (!tokenLoop || !finLoop)
      return false;

    // Parse finLoop: loads wsMem, stores finMem[finBase + (iv%D)*finS2 + (iv/D)*finS3].
    memref::LoadOp fLd;
    memref::StoreOp fSt;
    finLoop.walk([&](memref::LoadOp op) { fLd = op; });
    finLoop.walk([&](memref::StoreOp op) { fSt = op; });
    if (!fLd || !fSt || fLd.getMemref() != wsMem)
      return false;
    if (!parse2DStateIdx(fSt.getIndices()[0], finLoop.getInductionVar(), dim,
                         finBase, finS2, finS3))
      return false;
    finMem = fSt.getMemRef();

    tokBegin = tokenLoop.getLowerBound();
    tokEnd = tokenLoop.getUpperBound();
    Value tIv = tokenLoop.getInductionVar();

    // Parse tokenLoop body: q/k load loop, g exp, beta load, normIf, v loop, out loop.
    SmallVector<scf::ForOp, 8> subLoops;
    for (Operation &op : tokenLoop.getBody()->without_terminator())
      if (auto sf = dyn_cast<scf::ForOp>(op))
        subLoops.push_back(sf);
    if (subLoops.size() < 5)
      return false;

    // 1. First 0..D loop with 2 GDRAM loads -> qMem & kMem.
    scf::ForOp qkLoop = subLoops[0];
    APInt qkUb;
    if (!matchPattern(qkLoop.getUpperBound(), m_ConstantInt(&qkUb)) ||
        qkUb.getSExtValue() != dim)
      return false;
    SmallVector<memref::LoadOp, 4> qkLoads;
    qkLoop.walk([&](memref::LoadOp ld) {
      if (isa<BlockArgument>(ld.getMemref()))
        qkLoads.push_back(ld);
    });
    if (qkLoads.size() != 2)
      return false;
    qMem = qkLoads[0].getMemref();
    kMem = qkLoads[1].getMemref();
    if (!parseTokenLinear(qkLoads[0].getIndices()[0], tIv,
                          qkLoop.getInductionVar(), qBaseTerms, qStep) ||
        !parseTokenLinear(qkLoads[1].getIndices()[0], tIv,
                          qkLoop.getInductionVar(), kBaseTerms, kStep))
      return false;

    // 2. Scalar g (feeding exp) and beta loads in tokenLoop.
    memref::LoadOp gLd, bLd;
    for (Operation &op : tokenLoop.getBody()->without_terminator()) {
      if (isCallContaining(&op, "exp")) {
        if (auto ld = stripF(op.getOperand(0)).getDefiningOp<memref::LoadOp>())
          gLd = ld;
      } else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (gLd && !bLd && ld != gLd && isa<BlockArgument>(ld.getMemref()))
          bLd = ld;
      }
    }
    if (!gLd || !bLd)
      return false;
    gMem = gLd.getMemref();
    bMem = bLd.getMemref();
    gateTy = cast<MemRefType>(gMem.getType()).getElementType();
    if (!isFloatElem(gateTy) ||
        cast<MemRefType>(bMem.getType()).getElementType() != gateTy)
      return false;
    if (!parseTokenLinear(gLd.getIndices()[0], tIv, Value(), gBaseTerms, gStep) ||
        !parseTokenLinear(bLd.getIndices()[0], tIv, Value(), bBaseTerms, bStep))
      return false;

    // 3. normIf & scaleVal (`if (normFlag) { ... rsqrt(...) * scaleVal ... }`).
    for (Operation &op : tokenLoop.getBody()->without_terminator()) {
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        bool hasRsqrt = false;
        br.walk([&](Operation *sub) {
          if (isCallContaining(sub, "rsqrt"))
            hasRsqrt = true;
        });
        if (hasRsqrt && tokenLoop.isDefinedOutsideOfLoop(br->getOperand(0))) {
          normFlag = br->getOperand(0);
          br.walk([&](Operation *sub) {
            if (isa<emitc::MulOp, arith::MulFOp>(sub)) {
              if (tokenLoop.isDefinedOutsideOfLoop(sub->getOperand(1)))
                scaleVal = sub->getOperand(1);
              else if (tokenLoop.isDefinedOutsideOfLoop(sub->getOperand(0)))
                scaleVal = sub->getOperand(0);
            }
          });
          break;
        }
      }
    }
    if (!normFlag || !scaleVal)
      return false;

    // 4. vLoop (0..D loading vMem) and outLoop (0..D storing outMem).
    for (scf::ForOp sf : subLoops) {
      if (sf == qkLoop)
        continue;
      sf.walk([&](memref::LoadOp ld) {
        if (!vMem && isa<BlockArgument>(ld.getMemref()) &&
            ld.getMemref() != wsMem && ld.getMemref() != qMem &&
            ld.getMemref() != kMem) {
          SmallVector<Value, 3> bt;
          Value stp;
          if (parseTokenLinear(ld.getIndices()[0], tIv, sf.getInductionVar(),
                               bt, stp)) {
            vMem = ld.getMemref();
            vBaseTerms = bt;
            vStep = stp;
          }
        }
      });
      sf.walk([&](memref::StoreOp st) {
        if (!outMem && isa<BlockArgument>(st.getMemRef()) &&
            st.getMemRef() != wsMem) {
          SmallVector<Value, 3> bt;
          Value stp;
          if (parseTokenLinear(st.getIndices()[0], tIv, sf.getInductionVar(),
                               bt, stp)) {
            outMem = st.getMemRef();
            oBaseTerms = bt;
            oStep = stp;
          }
        }
      });
    }
    if (!vMem || !outMem)
      return false;

    // Collect pure scalar prep ops in `blk` between initLoop and tokenLoop,
    // plus the pure backward slice in `blk` of finS2/finS3 (after tokenLoop).
    modeAPrepOps.clear();
    bool between = false;
    for (Operation &op : blk->without_terminator()) {
      if (&op == initLoop.getOperation()) {
        between = true;
        continue;
      }
      if (&op == tokenLoop.getOperation())
        break;
      if (between) {
        if (op.getNumRegions() > 0 ||
            isa<memref::LoadOp, memref::StoreOp, LLVM::StoreOp>(op))
          return false;
        modeAPrepOps.push_back(&op);
      }
    }
    // Add pure ops after tokenLoop before finLoop that feed finS2 / finS3.
    llvm::DenseSet<Operation *> finSlice;
    SmallVector<Value, 8> wl = {finS2, finS3};
    while (!wl.empty()) {
      Value v = wl.pop_back_val();
      Operation *d = v.getDefiningOp();
      if (!d || d->getBlock() != blk || !tokenLoop->isBeforeInBlock(d))
        continue;
      if (!finSlice.insert(d).second)
        continue;
      if (d->getNumRegions() > 0 ||
          isa<memref::LoadOp, memref::StoreOp, LLVM::StoreOp>(d))
        return false;
      for (Value o : d->getOperands())
        wl.push_back(o);
    }
    for (Operation &op : blk->without_terminator())
      if (finSlice.contains(&op))
        modeAPrepOps.push_back(&op);

    isModeB = false;
    return true;
  }

  bool matchModeB(gpu::GPUFuncOp fn) {
    // Mode B: single-token Z-distributed decode (BlockId X, Y, Z).
    // Find initLoop (0..D) loading initMem[initZBase + dk * initS3] into local.
    Value localState;
    fn.walk([&](scf::ForOp f) {
      if (initLoop)
        return;
      APInt ub;
      if (!matchPattern(f.getLowerBound(), m_Zero()) ||
          !FloatTile::isUnit(f.getStep()) ||
          !matchPattern(f.getUpperBound(), m_ConstantInt(&ub)))
        return;
      int64_t d = ub.getSExtValue();
      if (d != 64 && d != 128)
        return;
      memref::LoadOp ld;
      memref::StoreOp st;
      unsigned lds = 0, sts = 0;
      f.walk([&](memref::LoadOp op) {
        if (isa<BlockArgument>(op.getMemref())) {
          ld = op;
          ++lds;
        }
      });
      f.walk([&](memref::StoreOp op) {
        if (!isa<BlockArgument>(op.getMemRef())) {
          st = op;
          ++sts;
        }
      });
      if (lds != 1 || sts != 1)
        return;
      auto inMr = dyn_cast<MemRefType>(ld.getMemref().getType());
      if (!inMr || !isFloatElem(inMr.getElementType()))
        return;
      // Decompose ld index: `initZBase + iv * initS3` (keep initZBase intact).
      auto topAdd = stripI(ld.getIndices()[0]).getDefiningOp<arith::AddIOp>();
      if (!topAdd)
        return;
      Value s3, zBase;
      auto matchIvMul = [&](Value cand, Value other) -> bool {
        if (auto mul = stripI(cand).getDefiningOp<arith::MulIOp>()) {
          if (stripI(mul.getLhs()) == f.getInductionVar()) {
            s3 = stripI(mul.getRhs());
            zBase = stripI(other);
            return true;
          }
          if (stripI(mul.getRhs()) == f.getInductionVar()) {
            s3 = stripI(mul.getLhs());
            zBase = stripI(other);
            return true;
          }
        }
        return false;
      };
      if (!matchIvMul(topAdd.getLhs(), topAdd.getRhs()) &&
          !matchIvMul(topAdd.getRhs(), topAdd.getLhs()))
        return;
      if (!s3 || !zBase || dependsOnValue(zBase, f.getInductionVar()))
        return;
      // Extract initS2 from zBase = ... + z * initS2.
      SmallVector<Value, 6> zTerms;
      collectAddTerms(zBase, zTerms);
      Value s2;
      for (Value zt : zTerms) {
        if (auto mul = stripI(zt).getDefiningOp<arith::MulIOp>()) {
          if (isBlockDim(mul.getLhs(), "Z"))
            s2 = stripI(mul.getRhs());
          else if (isBlockDim(mul.getRhs(), "Z"))
            s2 = stripI(mul.getLhs());
        }
      }
      if (!s2)
        return;
      initLoop = f;
      dim = (int)d;
      initMem = ld.getMemref();
      initBase = zBase;
      initS2 = s2;
      initS3 = s3;
      localState = st.getMemRef();
      dataTy = inMr.getElementType();
    });
    if (!initLoop)
      return false;

    Block *blk = initLoop->getBlock();
    // Next sibling 0..D loop loading qMem and kMem.
    scf::ForOp qkLoop;
    Value sharedMem;
    bool pastInit = false;
    for (Operation &op : blk->without_terminator()) {
      if (&op == initLoop.getOperation()) {
        pastInit = true;
        continue;
      }
      if (!pastInit)
        continue;
      if (auto sf = dyn_cast<scf::ForOp>(op)) {
        if (!qkLoop) {
          APInt ub;
          if (matchPattern(sf.getUpperBound(), m_ConstantInt(&ub)) &&
              ub.getSExtValue() == dim && sf.getNumResults() == 2) {
            qkLoop = sf;
            sf.walk([&](memref::StoreOp st) {
              if (!sharedMem && !isa<BlockArgument>(st.getMemRef()))
                sharedMem = st.getMemRef();
            });
          }
        }
        // Track last 0..D loop storing to GDRAM as finLoop.
        APInt ub;
        if (matchPattern(sf.getUpperBound(), m_ConstantInt(&ub)) &&
            ub.getSExtValue() == dim) {
          bool readsLocal = false, writesGdram = false;
          sf.walk([&](memref::LoadOp ld) {
            if (ld.getMemref() == localState)
              readsLocal = true;
          });
          sf.walk([&](memref::StoreOp st) {
            if (st.getMemRef() != localState && st.getMemRef() != sharedMem)
              writesGdram = true;
          });
          if (readsLocal && writesGdram)
            finLoop = sf;
        }
      }
    }
    if (!qkLoop || !finLoop)
      return false;

    // Extract qMem, kMem and their base terms (strip iv).
    SmallVector<memref::LoadOp, 4> qkLoads;
    qkLoop.walk([&](memref::LoadOp ld) {
      if (isa<BlockArgument>(ld.getMemref()))
        qkLoads.push_back(ld);
    });
    if (qkLoads.size() != 2)
      return false;
    auto stripIvBase = [&](Value idx, Value iv,
                           SmallVectorImpl<Value> &out) -> bool {
      SmallVector<Value, 6> terms;
      collectAddTerms(idx, terms);
      out.clear();
      bool saw = false;
      for (Value tm : terms) {
        if (stripI(tm) == iv) {
          saw = true;
          continue;
        }
        if (dependsOnValue(tm, iv))
          return false;
        out.push_back(stripI(tm));
      }
      return saw && !out.empty();
    };
    qMem = qkLoads[0].getMemref();
    kMem = qkLoads[1].getMemref();
    if (!stripIvBase(qkLoads[0].getIndices()[0], qkLoop.getInductionVar(),
                     qBaseB) ||
        !stripIvBase(qkLoads[1].getIndices()[0], qkLoop.getInductionVar(),
                     kBaseB))
      return false;

    // Extract normFlag and scaleVal (`v286 = v280 * v115`).
    emitc::IfOp normIfB;
    for (Operation &op : blk->without_terminator()) {
      if (auto br = dyn_cast<emitc::IfOp>(op)) {
        if (initLoop->isBeforeInBlock(br)) {
          bool hasRsqrt = false;
          br.walk([&](Operation *sub) {
            if (isCallContaining(sub, "rsqrt"))
              hasRsqrt = true;
          });
          if (hasRsqrt) {
            normIfB = br;
            normFlag = br->getOperand(0);
            break;
          }
        }
      }
    }
    if (normIfB) {
      // Find first mul right after normIfB using a variable assigned inside normIfB.
      llvm::DenseSet<Value> normVars;
      normIfB.walk([&](emitc::AssignOp asg) { normVars.insert(asg.getVar()); });
      for (Operation *cur = normIfB->getNextNode(); cur && !scaleVal;
           cur = cur->getNextNode()) {
        if (isa<emitc::MulOp, arith::MulFOp>(cur)) {
          if (normVars.contains(cur->getOperand(0)))
            scaleVal = cur->getOperand(1);
          else if (normVars.contains(cur->getOperand(1)))
            scaleVal = cur->getOperand(0);
        }
      }
    }
    if (!scaleVal) {
      fn.walk([&](Operation *sub) {
        if (!scaleVal && isCallContaining(sub, "rsqrt")) {
          APFloat fv(0.0f);
          if (matchPattern(sub->getOperand(0), m_ConstantFloat(&fv)) &&
              fv.convertToDouble() == (double)dim)
            scaleVal = sub->getResult(0);
        }
      });
    }
    if (!normFlag || !scaleVal)
      return false;

    // Extract gMem[gIdxB] (feeding exp) and bMem[bIdxB] right after it.
    memref::LoadOp gLd, bLd;
    for (Operation &op : blk->without_terminator()) {
      if (!initLoop->isBeforeInBlock(&op))
        continue;
      if (isCallContaining(&op, "exp")) {
        if (auto ld = stripF(op.getOperand(0)).getDefiningOp<memref::LoadOp>())
          gLd = ld;
      } else if (auto ld = dyn_cast<memref::LoadOp>(op)) {
        if (gLd && !bLd && ld != gLd && ld.getMemref() != localState &&
            ld.getMemref() != sharedMem)
          bLd = ld;
      }
    }
    if (!gLd || !bLd)
      return false;
    gMem = gLd.getMemref();
    gIdxB = gLd.getIndices()[0];
    bMem = bLd.getMemref();
    bIdxB = bLd.getIndices()[0];
    gateTy = cast<MemRefType>(gMem.getType()).getElementType();
    if (!isFloatElem(gateTy) ||
        cast<MemRefType>(bMem.getType()).getElementType() != gateTy)
      return false;

    // Extract vMem[vBaseB + z] and outMem[oBaseB + z] from z-guarded if block.
    for (Operation &op : blk->without_terminator()) {
      auto br = dyn_cast<emitc::IfOp>(op);
      if (!br || !initLoop->isBeforeInBlock(br))
        continue;
      memref::LoadOp vLd;
      memref::StoreOp oSt;
      br.walk([&](memref::LoadOp ld) {
        if (isa<BlockArgument>(ld.getMemref()))
          vLd = ld;
      });
      br.walk([&](memref::StoreOp st) {
        if (isa<BlockArgument>(st.getMemRef()))
          oSt = st;
      });
      if (vLd && oSt) {
        auto stripZBase = [&](Value idx, SmallVectorImpl<Value> &out) -> bool {
          SmallVector<Value, 6> terms;
          collectAddTerms(idx, terms);
          out.clear();
          bool sawZ = false;
          for (Value tm : terms) {
            if (isBlockDim(tm, "Z")) {
              sawZ = true;
              continue;
            }
            out.push_back(stripI(tm));
          }
          return sawZ && !out.empty();
        };
        if (stripZBase(vLd.getIndices()[0], vBaseB) &&
            stripZBase(oSt.getIndices()[0], oBaseB)) {
          vMem = vLd.getMemref();
          outMem = oSt.getMemRef();
          break;
        }
      }
    }
    if (!vMem || !outMem)
      return false;

    // Extract finMem, finBase, finS3, and conditional finS2 from finLoop.
    memref::StoreOp fSt;
    finLoop.walk([&](memref::StoreOp st) {
      if (st.getMemRef() != localState && st.getMemRef() != sharedMem)
        fSt = st;
    });
    if (!fSt)
      return false;
    finMem = fSt.getMemRef();
    SmallVector<Value, 6> fTerms;
    collectAddTerms(fSt.getIndices()[0], fTerms);
    for (Value tm : fTerms) {
      Value s = stripI(tm);
      if (auto mul = s.getDefiningOp<arith::MulIOp>()) {
        if (stripI(mul.getLhs()) == finLoop.getInductionVar()) {
          finS3 = stripI(mul.getRhs());
          continue;
        }
        if (stripI(mul.getRhs()) == finLoop.getInductionVar()) {
          finS3 = stripI(mul.getLhs());
          continue;
        }
      }
      if (!dependsOnValue(s, finLoop.getInductionVar()) && !finBase)
        finBase = s;
    }
    if (!finBase || !finS3)
      return false;

    // Find finS2 from the emitc.if producing/assigning finBase = ... + z * finS2.
    auto findZMul = [&](Value root) -> Value {
      SmallVector<Value, 6> ts;
      collectAddTerms(root, ts);
      for (Value t : ts) {
        if (auto m = stripI(t).getDefiningOp<arith::MulIOp>()) {
          if (isBlockDim(m.getLhs(), "Z"))
            return stripI(m.getRhs());
          if (isBlockDim(m.getRhs(), "Z"))
            return stripI(m.getLhs());
        }
      }
      return Value();
    };
    if (auto br = finBase.getDefiningOp<scf::IfOp>()) {
      if (!br.getThenRegion().empty() && !br.getElseRegion().empty()) {
        auto ty = br.getThenRegion().front().getTerminator();
        auto ey = br.getElseRegion().front().getTerminator();
        unsigned idx = cast<OpResult>(finBase).getResultNumber();
        if (idx < ty->getNumOperands() && idx < ey->getNumOperands()) {
          finS2Cond = br.getCondition();
          finS2Then = findZMul(ty->getOperand(idx));
          finS2Else = findZMul(ey->getOperand(idx));
        }
      }
    } else if (finBase.getDefiningOp<emitc::VariableOp>()) {
      for (Operation &op : blk->without_terminator()) {
        auto br = dyn_cast<emitc::IfOp>(op);
        if (!br || !op.isBeforeInBlock(initLoop))
          continue;
        Value tv, ev;
        if (!br.getThenRegion().empty())
          for (Operation &in : br.getThenRegion().front().without_terminator())
            if (auto asg = dyn_cast<emitc::AssignOp>(in))
              if (asg.getVar() == finBase)
                tv = asg.getValue();
        if (!br.getElseRegion().empty())
          for (Operation &in : br.getElseRegion().front().without_terminator())
            if (auto asg = dyn_cast<emitc::AssignOp>(in))
              if (asg.getVar() == finBase)
                ev = asg.getValue();
        if (tv && ev) {
          finS2Cond = br->getOperand(0);
          finS2Then = findZMul(tv);
          finS2Else = findZMul(ev);
          break;
        }
      }
    }
    if (!finS2Cond || !finS2Then || !finS2Else)
      return false;
    isModeB = true;
    return true;
  }

  bool match(gpu::GPUFuncOp fn) {
    bool hasX = false, hasY = false, hasZ = false;
    fn.walk([&](npu::BlockIdOp bid) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    });
    if (!hasX || !hasY)
      return false;
    return hasZ ? matchModeB(fn) : matchModeA(fn);
  }

  LogicalResult emitAtInitLoop(CppEmitter &e) const {
    auto &os = e.ostream();
    auto nm = [&](Value v) { return e.getOrCreateName(v); };
    auto nramElem = [](Type t) -> StringRef {
      return t.isF32() ? "float" : (t.isF16() ? "half" : "__bang_bfloat16");
    };
    auto toF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_half2float" : "__bang_bfloat162float";
    };
    auto fromF32Fn = [](Type t) -> StringRef {
      return t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16";
    };
    auto emitLoad = [&](StringRef dst, StringRef pk, const std::string &srcExpr,
                        int count) {
      if (dataTy.isF32()) {
        os << "__memcpy(" << dst << ", " << srcExpr << ", " << count
           << " * sizeof(float), GDRAM2NRAM);\n";
      } else {
        os << "__memcpy(" << pk << ", " << srcExpr << ", " << count
           << " * sizeof(" << nramElem(dataTy) << "), GDRAM2NRAM);\n"
           << toF32Fn(dataTy) << "(" << dst << ", " << pk << ", " << count
           << ");\n";
      }
    };
    auto emitStore = [&](const std::string &dstExpr, StringRef src,
                         StringRef pk, int count) {
      if (dataTy.isF32()) {
        os << "__memcpy(" << dstExpr << ", " << src << ", " << count
           << " * sizeof(float), NRAM2GDRAM);\n";
      } else {
        os << fromF32Fn(dataTy) << "(" << pk << ", " << src << ", " << count
           << ");\n"
           << "__memcpy(" << dstExpr << ", " << pk << ", " << count
           << " * sizeof(" << nramElem(dataTy) << "), NRAM2GDRAM);\n";
      }
    };
    auto sumExpr = [&](ArrayRef<Value> terms) {
      std::string s = "(int64_t)" + nm(terms[0]).str();
      for (size_t i = 1; i < terms.size(); ++i)
        s += " + (int64_t)" + nm(terms[i]).str();
      return "(" + s + ")";
    };

    const int D = dim;
    const int DD = D * D;

    if (!isModeB) {
      // Pre-emit pure scalar prep ops (shared with fallback if !fast).
      for (Operation *op : modeAPrepOps) {
        if (!e.preEmittedOps.contains(op)) {
          if (failed(e.emitOperation(*op, true)))
            return failure();
          e.preEmittedOps.insert(op);
        }
      }
      os << "if ((int64_t)" << nm(initS3) << " == 1 && (int64_t)" << nm(initS2)
         << " == " << D << " && (int64_t)" << nm(finS3) << " == 1 && (int64_t)"
         << nm(finS2) << " == " << D << ") {\n";
      os.indent();
      os << "__nram__ float _ms_S[" << DD << "], _ms_tmpM[" << DD << "];\n"
         << "__nram__ float _ms_qv[" << D << "], _ms_kv[" << D << "], _ms_vv["
         << D << "], _ms_proj[" << D << "], _ms_vnew[" << D << "], _ms_outv["
         << D << "], _ms_tmp[" << D << "];\n";
      if (!dataTy.isF32())
        os << "__nram__ " << nramElem(dataTy) << " _ms_pk[" << DD << "];\n";
      emitLoad("_ms_S", "_ms_pk",
               (nm(initMem) + " + (int64_t)" + nm(initBase)).str(), DD);
      os << "const float _ms_scale = " << nm(scaleVal) << ";\n"
         << "for (int64_t _t = (int64_t)" << nm(tokBegin) << "; _t < (int64_t)"
         << nm(tokEnd) << "; ++_t) {\n";
      os.indent();
      os << "const int64_t _qb = " << sumExpr(qBaseTerms) << " + _t * (int64_t)"
         << nm(qStep) << ";\n"
         << "const int64_t _kb = " << sumExpr(kBaseTerms) << " + _t * (int64_t)"
         << nm(kStep) << ";\n"
         << "const int64_t _vb = " << sumExpr(vBaseTerms) << " + _t * (int64_t)"
         << nm(vStep) << ";\n"
         << "const int64_t _gb = " << sumExpr(gBaseTerms) << " + _t * (int64_t)"
         << nm(gStep) << ";\n"
         << "const int64_t _bb = " << sumExpr(bBaseTerms) << " + _t * (int64_t)"
         << nm(bStep) << ";\n"
         << "const int64_t _ob = " << sumExpr(oBaseTerms) << " + _t * (int64_t)"
         << nm(oStep) << ";\n";
      emitLoad("_ms_qv", "_ms_pk", (nm(qMem) + " + _qb").str(), D);
      emitLoad("_ms_kv", "_ms_pk", (nm(kMem) + " + _kb").str(), D);
      emitLoad("_ms_vv", "_ms_pk", (nm(vMem) + " + _vb").str(), D);
      os << "const float _decay = __cn_scalar_exp_f32((float)" << nm(gMem)
         << "[_gb]);\n"
         << "const float _beta_t = (float)" << nm(bMem) << "[_bb];\n"
         << "float _qscale = _ms_scale, _kscale = 1.0f;\n"
         << "if (" << nm(normFlag) << ") {\n"
         << "  __bang_mul(_ms_tmp, _ms_qv, _ms_qv, " << D << ");\n"
         << "  _qscale = __cn_scalar_rsqrt_f32(__bang_sum(_ms_tmp, " << D
         << ") + 1.0e-6f) * _ms_scale;\n"
         << "  __bang_mul(_ms_tmp, _ms_kv, _ms_kv, " << D << ");\n"
         << "  _kscale = __cn_scalar_rsqrt_f32(__bang_sum(_ms_tmp, " << D
         << ") + 1.0e-6f);\n"
         << "}\n"
         << "__bang_mul_scalar(_ms_qv, _ms_qv, _qscale, " << D << ");\n"
         << "__bang_mul_scalar(_ms_kv, _ms_kv, _kscale, " << D << ");\n"
         << "__bang_cycle_mul(_ms_tmpM, _ms_S, _ms_kv, " << DD << ", " << D
         << ");\n"
         << "#if __BANG_ARCH__ >= 613\n"
         << "__bang_sum(_ms_proj, _ms_tmpM, " << D << ", " << D << ");\n"
         << "#else\n"
         << "for (int _r = 0; _r < " << D
         << "; ++_r) _ms_proj[_r] = __bang_sum(_ms_tmpM + _r * " << D << ", "
         << D << ");\n"
         << "#endif\n"
         << "__bang_mul_scalar(_ms_proj, _ms_proj, _decay, " << D << ");\n"
         << "__bang_sub(_ms_vnew, _ms_vv, _ms_proj, " << D << ");\n"
         << "__bang_mul_scalar(_ms_vnew, _ms_vnew, _beta_t, " << D << ");\n"
         << "__bang_mul_scalar(_ms_S, _ms_S, _decay, " << DD << ");\n"
         << "for (int _r = 0; _r < " << D << "; ++_r) {\n"
         << "  __bang_mul_scalar(_ms_tmp, _ms_kv, _ms_vnew[_r], " << D << ");\n"
         << "  __bang_add(_ms_S + _r * " << D << ", _ms_S + _r * " << D
         << ", _ms_tmp, " << D << ");\n"
         << "}\n"
         << "__bang_cycle_mul(_ms_tmpM, _ms_S, _ms_qv, " << DD << ", " << D
         << ");\n"
         << "#if __BANG_ARCH__ >= 613\n"
         << "__bang_sum(_ms_outv, _ms_tmpM, " << D << ", " << D << ");\n"
         << "#else\n"
         << "for (int _r = 0; _r < " << D
         << "; ++_r) _ms_outv[_r] = __bang_sum(_ms_tmpM + _r * " << D << ", "
         << D << ");\n"
         << "#endif\n";
      emitStore((nm(outMem) + " + _ob").str(), "_ms_outv", "_ms_pk", D);
      os.unindent() << "}\n";
      emitStore((nm(finMem) + " + (int64_t)" + nm(finBase)).str(), "_ms_S",
                "_ms_pk", DD);
      os << "return;\n";
      os.unindent() << "}\n";
      return success();
    }

    // Mode B: single-token Z-distributed decode.
    std::string finS2Expr = "(" + nm(finS2Cond).str() + " ? (int64_t)" +
                            nm(finS2Then).str() + " : (int64_t)" +
                            nm(finS2Else).str() + ")";
    os << "if ((int64_t)taskDimZ == " << D << " && (int64_t)" << nm(initS3)
       << " == 1 && (int64_t)" << nm(initS2) << " == " << D << " && (int64_t)"
       << nm(finS3) << " == 1 && " << finS2Expr << " == " << D << ") {\n";
    os.indent();
    os << "if (taskIdZ != 0) return;\n";
    {
      CppEmitter::Scope msScope(e);
      // Emit the pure backward slice in initLoop->getBlock() for
      // {gMem, gIdxB, bMem, bIdxB, normFlag} that isn't already in scope.
      Block *blk = initLoop->getBlock();
      llvm::DenseSet<Operation *> sliceOps;
      SmallVector<Value, 16> wl = {gMem, gIdxB, bMem, bIdxB, normFlag};
      while (!wl.empty()) {
        Value v = wl.pop_back_val();
        if (e.hasValueInScope(v))
          continue;
        Operation *d = v.getDefiningOp();
        if (!d || d->getBlock() != blk)
          continue;
        if (!sliceOps.insert(d).second)
          continue;
        for (Value o : d->getOperands())
          wl.push_back(o);
      }
      for (Operation &op : blk->without_terminator())
        if (sliceOps.contains(&op))
          if (failed(e.emitOperation(op, true)))
            return failure();

      os << "const float _ms_scale = " << nm(scaleVal) << ";\n"
         << "__nram__ float _ms_S[" << DD << "], _ms_tmpM[" << DD << "];\n"
         << "__nram__ float _ms_qv[" << D << "], _ms_kv[" << D << "], _ms_vv["
         << D << "], _ms_proj[" << D << "], _ms_delta[" << D << "], _ms_outv["
         << D << "], _ms_tmp[" << D << "];\n";
      if (!dataTy.isF32())
        os << "__nram__ " << nramElem(dataTy) << " _ms_pk[" << DD << "];\n";
      emitLoad("_ms_S", "_ms_pk",
               (nm(initMem) + " + (int64_t)" + nm(initBase)).str(), DD);
      emitLoad("_ms_qv", "_ms_pk",
               (nm(qMem) + " + " + sumExpr(qBaseB)).str(), D);
      emitLoad("_ms_kv", "_ms_pk",
               (nm(kMem) + " + " + sumExpr(kBaseB)).str(), D);
      emitLoad("_ms_vv", "_ms_pk",
               (nm(vMem) + " + " + sumExpr(vBaseB)).str(), D);
      os << "const float _decay = __cn_scalar_exp_f32((float)" << nm(gMem)
         << "[" << nm(gIdxB) << "]);\n"
         << "const float _beta_t = (float)" << nm(bMem) << "[" << nm(bIdxB)
         << "];\n"
         << "float _qscale = _ms_scale, _kscale = 1.0f;\n"
         << "if (" << nm(normFlag) << ") {\n"
         << "  __bang_mul(_ms_tmp, _ms_qv, _ms_qv, " << D << ");\n"
         << "  _qscale = __cn_scalar_rsqrt_f32(__bang_sum(_ms_tmp, " << D
         << ") + 1.0e-6f) * _ms_scale;\n"
         << "  __bang_mul(_ms_tmp, _ms_kv, _ms_kv, " << D << ");\n"
         << "  _kscale = __cn_scalar_rsqrt_f32(__bang_sum(_ms_tmp, " << D
         << ") + 1.0e-6f);\n"
         << "}\n"
         << "__bang_mul_scalar(_ms_qv, _ms_qv, _qscale, " << D << ");\n"
         << "__bang_mul_scalar(_ms_kv, _ms_kv, _kscale, " << D << ");\n"
         << "__bang_mul_scalar(_ms_S, _ms_S, _decay, " << DD << ");\n"
         << "__bang_cycle_mul(_ms_tmpM, _ms_S, _ms_kv, " << DD << ", " << D
         << ");\n"
         << "#if __BANG_ARCH__ >= 613\n"
         << "__bang_sum(_ms_proj, _ms_tmpM, " << D << ", " << D << ");\n"
         << "#else\n"
         << "for (int _r = 0; _r < " << D
         << "; ++_r) _ms_proj[_r] = __bang_sum(_ms_tmpM + _r * " << D << ", "
         << D << ");\n"
         << "#endif\n"
         << "__bang_sub(_ms_delta, _ms_vv, _ms_proj, " << D << ");\n"
         << "__bang_mul_scalar(_ms_delta, _ms_delta, _beta_t, " << D << ");\n"
         << "for (int _r = 0; _r < " << D << "; ++_r) {\n"
         << "  __bang_mul_scalar(_ms_tmp, _ms_kv, _ms_delta[_r], " << D << ");\n"
         << "  __bang_add(_ms_S + _r * " << D << ", _ms_S + _r * " << D
         << ", _ms_tmp, " << D << ");\n"
         << "}\n"
         << "__bang_cycle_mul(_ms_tmpM, _ms_S, _ms_qv, " << DD << ", " << D
         << ");\n"
         << "#if __BANG_ARCH__ >= 613\n"
         << "__bang_sum(_ms_outv, _ms_tmpM, " << D << ", " << D << ");\n"
         << "#else\n"
         << "for (int _r = 0; _r < " << D
         << "; ++_r) _ms_outv[_r] = __bang_sum(_ms_tmpM + _r * " << D << ", "
         << D << ");\n"
         << "#endif\n";
      emitStore((nm(outMem) + " + " + sumExpr(oBaseB)).str(), "_ms_outv",
                "_ms_pk", D);
      emitStore((nm(finMem) + " + (int64_t)" + nm(finBase)).str(), "_ms_S",
                "_ms_pk", DD);
      os << "return;\n";
    }
    os.unindent() << "}\n";
    return success();
  }
};

// ============================================================================
// Pass 5B: OnlineSoftmaxPagedAttention
// General IR-driven 3-pass paged-KV softmax attention recognizer -> double-
// buffered async-DMA + WRAM __bang_matmul online-softmax FlashAttention pass.
// Extracts all tensor buffers, strides, page size, head counts, scale, alibi
// slopes, and sequence lookup buffers directly from the 3-loop SSA graph.
// ============================================================================
struct OnlineSoftmaxPagedAttention {
  Value outMem, qMem, kMem, vMem;
  Value blockTables, totalKvLens, cuSeqlensQ, alibiSlopes;
  Value numHeads, numKvHeads, scaleVal, pageBlockSize;
  Value btBatchStride, qStride, qHeadStride;
  Value kBatchStride, kRowStride, kHeadStride;
  Value vBatchStride, vRowStride, vHeadStride;
  Value oStride, oHeadStride, numSeqs, headSize, lenStride;
  Type elemTy;

  static Value stripI(Value v) { return GroupedRowTopK::stripInt(v); }
  static bool isBlockDim(Value v, StringRef d) {
    auto bid = stripI(v).getDefiningOp<npu::BlockIdOp>();
    return bid && bid.getDimension() == d;
  }

  bool match(gpu::GPUFuncOp fn) {
    bool hasX = false, hasY = false, hasZ = false;
    fn.walk([&](npu::BlockIdOp bid) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    });
    if (!hasX || !hasY || hasZ)
      return false;

    auto isFuncArg = [&](Value v) -> bool {
      auto ba = dyn_cast<BlockArgument>(v);
      return ba && ba.getOwner() == &fn.getBody().front();
    };

    // Find 3 sibling 0..limit scf.for loops (score, exp, pv) + store loop in same block.
    scf::ForOp scoreLoop, expLoop, pvLoop, storeLoop;
    fn.walk([&](scf::ForOp f1) {
      if (scoreLoop)
        return;
      if (!matchPattern(f1.getLowerBound(), m_Zero()) ||
          !FloatTile::isUnit(f1.getStep()))
        return;
      Value lim = f1.getUpperBound();
      SmallVector<scf::ForOp, 6> sibs;
      for (Operation &op : f1->getBlock()->without_terminator())
        if (auto sf = dyn_cast<scf::ForOp>(op))
          sibs.push_back(sf);
      SmallVector<scf::ForOp, 4> sameLim;
      for (scf::ForOp sf : sibs)
        if (sf.getUpperBound() == lim &&
            matchPattern(sf.getLowerBound(), m_Zero()) &&
            FloatTile::isUnit(sf.getStep()))
          sameLim.push_back(sf);
      if (sameLim.size() != 3)
        return;
      bool hasExpIn2 = false;
      sameLim[1].walk([&](emitc::CallOp c) {
        if (c.getCallee().contains("exp"))
          hasExpIn2 = true;
      });
      if (!hasExpIn2)
        return;
      // Find trailing store loop after sameLim[2].
      for (scf::ForOp sf : sibs) {
        if (sameLim[2]->isBeforeInBlock(sf) &&
            matchPattern(sf.getLowerBound(), m_Zero()) &&
            FloatTile::isUnit(sf.getStep())) {
          storeLoop = sf;
          break;
        }
      }
      if (!storeLoop)
        return;
      scoreLoop = sameLim[0];
      expLoop = sameLim[1];
      pvLoop = sameLim[2];
    });
    if (!scoreLoop || !expLoop || !pvLoop || !storeLoop)
      return false;

    auto findMulPartner = [&](Value idx,
                              llvm::function_ref<bool(Value)> pred) -> Value {
      SmallVector<Value, 8> terms;
      MatrixStateRecurrence::collectAddTerms(idx, terms);
      for (Value tm : terms) {
        if (auto mul = stripI(tm).getDefiningOp<arith::MulIOp>()) {
          Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
          if (pred(a) && isFuncArg(b))
            return b;
          if (pred(b) && isFuncArg(a))
            return a;
        }
      }
      return Value();
    };

    // 1. Parse storeLoop -> outMem, oStride, oHeadStride, headSize.
    headSize = stripI(storeLoop.getUpperBound());
    if (!isFuncArg(headSize))
      return false;
    storeLoop.walk([&](memref::StoreOp st) {
      if (!outMem && isFuncArg(st.getMemRef())) {
        outMem = st.getMemRef();
        oStride = findMulPartner(st.getIndices()[0],
                                 [](Value v) { return isBlockDim(v, "X"); });
        oHeadStride = findMulPartner(st.getIndices()[0],
                                     [](Value v) { return isBlockDim(v, "Y"); });
      }
    });
    if (!outMem || !oStride || !oHeadStride)
      return false;
    elemTy = cast<MemRefType>(outMem.getType()).getElementType();
    if (!MatrixStateRecurrence::isFloatElem(elemTy))
      return false;

    // 2. Parse scoreLoop -> pageBlockSize, blockTables, btBatchStride, q/k + strides, scale.
    Value tIv = scoreLoop.getInductionVar();
    Value pageVal, offVal, physVal, kvHeadVal;
    scoreLoop.walk([&](Operation *op) {
      if (auto div = dyn_cast<arith::DivUIOp>(op)) {
        if (stripI(div.getLhs()) == tIv && isFuncArg(stripI(div.getRhs()))) {
          pageVal = div.getResult();
          pageBlockSize = stripI(div.getRhs());
        }
      } else if (auto div = dyn_cast<arith::DivSIOp>(op)) {
        if (stripI(div.getLhs()) == tIv && isFuncArg(stripI(div.getRhs()))) {
          pageVal = div.getResult();
          pageBlockSize = stripI(div.getRhs());
        }
      }
    });
    if (!pageVal || !pageBlockSize)
      return false;
    scoreLoop.walk([&](arith::SubIOp sub) {
      if (!offVal && stripI(sub.getLhs()) == tIv &&
          MatrixStateRecurrence::dependsOnValue(sub.getRhs(), pageVal))
        offVal = sub.getResult();
    });
    scoreLoop.walk([&](memref::LoadOp ld) {
      if (!blockTables && isFuncArg(ld.getMemref())) {
        Type et = ld.getType();
        if ((et.isInteger(32) || et.isInteger(64)) &&
            MatrixStateRecurrence::dependsOnValue(ld.getIndices()[0], pageVal)) {
          blockTables = ld.getMemref();
          physVal = ld.getResult();
          btBatchStride = findMulPartner(ld.getIndices()[0], [&](Value v) {
            return !MatrixStateRecurrence::dependsOnValue(v, pageVal);
          });
        }
      }
    });
    if (!blockTables || !physVal || !btBatchStride || !offVal)
      return false;

    // Inner dot loop in scoreLoop -> qMem, kMem, strides, kvHeadVal.
    scf::ForOp dotLoop;
    scoreLoop.walk([&](scf::ForOp sf) {
      if (sf != scoreLoop && stripI(sf.getUpperBound()) == headSize)
        dotLoop = sf;
    });
    if (!dotLoop)
      return false;
    dotLoop.walk([&](memref::LoadOp ld) {
      if (!isFuncArg(ld.getMemref()))
        return;
      Value idx = ld.getIndices()[0];
      if (!kMem && MatrixStateRecurrence::dependsOnValue(idx, physVal)) {
        kMem = ld.getMemref();
        kBatchStride = findMulPartner(idx, [&](Value v) {
          return MatrixStateRecurrence::dependsOnValue(v, physVal);
        });
        kRowStride = findMulPartner(idx, [&](Value v) {
          return MatrixStateRecurrence::dependsOnValue(v, offVal);
        });
        SmallVector<Value, 8> ts;
        MatrixStateRecurrence::collectAddTerms(idx, ts);
        for (Value tm : ts) {
          if (auto m = stripI(tm).getDefiningOp<arith::MulIOp>()) {
            Value a = stripI(m.getLhs()), b = stripI(m.getRhs());
            if (isFuncArg(b) && b != kBatchStride && b != kRowStride &&
                !MatrixStateRecurrence::dependsOnValue(a, tIv)) {
              kvHeadVal = a;
              kHeadStride = b;
            } else if (isFuncArg(a) && a != kBatchStride && a != kRowStride &&
                       !MatrixStateRecurrence::dependsOnValue(b, tIv)) {
              kvHeadVal = b;
              kHeadStride = a;
            }
          }
        }
      } else if (!qMem && ld.getMemref() != kMem) {
        qMem = ld.getMemref();
        qStride = findMulPartner(idx,
                                 [](Value v) { return isBlockDim(v, "X"); });
        qHeadStride = findMulPartner(idx,
                                     [](Value v) { return isBlockDim(v, "Y"); });
      }
    });
    if (!qMem || !kMem || !qStride || !qHeadStride || !kBatchStride ||
        !kRowStride || !kHeadStride || !kvHeadVal)
      return false;

    // Extract numHeads, numKvHeads from `kvHead = taskIdY / (numHeads / numKvHeads)`.
    auto parseGqaDiv = [&](Value v) {
      Operation *d = stripI(v).getDefiningOp();
      if (!d || !isa<arith::DivUIOp, arith::DivSIOp>(d))
        return;
      Value denom = stripI(d->getOperand(1));
      if (Operation *d2 = denom.getDefiningOp();
          d2 && isa<arith::DivUIOp, arith::DivSIOp>(d2)) {
        Value a = stripI(d2->getOperand(0)), b = stripI(d2->getOperand(1));
        if (isFuncArg(a) && isFuncArg(b)) {
          numHeads = a;
          numKvHeads = b;
        }
      }
    };
    parseGqaDiv(kvHeadVal);
    if (!numHeads || !numKvHeads)
      return false;

    // Extract scaleVal (f32 arg multiplying dotLoop result).
    scoreLoop.walk([&](emitc::MulOp mul) {
      if (scaleVal)
        return;
      Value a = mul->getOperand(0), b = mul->getOperand(1);
      if (isFuncArg(a) && a.getType().isF32())
        scaleVal = a;
      else if (isFuncArg(b) && b.getType().isF32())
        scaleVal = b;
    });
    if (!scaleVal)
      return false;

    // 3. Parse pvLoop -> vMem, vBatchStride, vRowStride, vHeadStride.
    Value pvT = pvLoop.getInductionVar();
    Value pvPage, pvOff, pvPhys;
    pvLoop.walk([&](Operation *op) {
      if (auto div = dyn_cast<arith::DivUIOp>(op)) {
        if (stripI(div.getLhs()) == pvT &&
            stripI(div.getRhs()) == pageBlockSize)
          pvPage = div.getResult();
      } else if (auto div = dyn_cast<arith::DivSIOp>(op)) {
        if (stripI(div.getLhs()) == pvT &&
            stripI(div.getRhs()) == pageBlockSize)
          pvPage = div.getResult();
      }
    });
    pvLoop.walk([&](arith::SubIOp sub) {
      if (!pvOff && pvPage && stripI(sub.getLhs()) == pvT &&
          MatrixStateRecurrence::dependsOnValue(sub.getRhs(), pvPage))
        pvOff = sub.getResult();
    });
    pvLoop.walk([&](memref::LoadOp ld) {
      if (!pvPhys && ld.getMemref() == blockTables)
        pvPhys = ld.getResult();
    });
    pvLoop.walk([&](memref::LoadOp ld) {
      if (!vMem && isFuncArg(ld.getMemref()) && ld.getMemref() != qMem &&
          ld.getMemref() != kMem && ld.getMemref() != blockTables &&
          cast<MemRefType>(ld.getMemref().getType()).getElementType() ==
              elemTy) {
        Value idx = ld.getIndices()[0];
        vMem = ld.getMemref();
        vBatchStride = findMulPartner(idx, [&](Value v) {
          return pvPhys && MatrixStateRecurrence::dependsOnValue(v, pvPhys);
        });
        vRowStride = findMulPartner(idx, [&](Value v) {
          return pvOff && MatrixStateRecurrence::dependsOnValue(v, pvOff);
        });
        vHeadStride = findMulPartner(idx, [&](Value v) {
          return MatrixStateRecurrence::dependsOnValue(v, kvHeadVal);
        });
      }
    });
    if (!vMem || !vBatchStride || !vRowStride || !vHeadStride)
      return false;

    // 4. Extract cuSeqlensQ, numSeqs, totalKvLens, lenStride, alibiSlopes.
    fn.walk([&](scf::WhileOp wh) {
      if (cuSeqlensQ)
        return;
      wh.walk([&](memref::LoadOp ld) {
        if (!cuSeqlensQ && isFuncArg(ld.getMemref()) &&
            ld.getMemref() != blockTables) {
          Type et = ld.getType();
          if (et.isInteger(32) || et.isInteger(64))
            cuSeqlensQ = ld.getMemref();
        }
      });
    });
    fn.walk([&](memref::LoadOp ld) {
      if (!isFuncArg(ld.getMemref()))
        return;
      Type et = ld.getType();
      if (!totalKvLens && (et.isInteger(32) || et.isInteger(64)) &&
          ld.getMemref() != blockTables && ld.getMemref() != cuSeqlensQ) {
        totalKvLens = ld.getMemref();
        lenStride = findMulPartner(ld.getIndices()[0],
                                   [](Value) { return true; });
      }
      if (!alibiSlopes && et.isF32() && ld.getMemref() != qMem &&
          ld.getMemref() != kMem && ld.getMemref() != vMem &&
          ld.getMemref() != outMem && isBlockDim(ld.getIndices()[0], "Y")) {
        alibiSlopes = ld.getMemref();
      }
    });
    // numSeqs: integer arg compared with 0 right before binary search (and added with -1).
    fn.walk([&](arith::AddIOp add) {
      if (numSeqs)
        return;
      APInt c;
      if (matchPattern(add.getRhs(), m_ConstantInt(&c)) && c.isAllOnes() &&
          isFuncArg(stripI(add.getLhs())))
        numSeqs = stripI(add.getLhs());
    });
    return cuSeqlensQ && totalKvLens && lenStride && numSeqs && alibiSlopes;
  }

  void emit(CppEmitter &e) const {
    auto &os = e.ostream();
    auto nm = [&](Value v) { return e.getOrCreateName(v); };
    const bool isF32 = elemTy.isF32();
    const bool isF16 = elemTy.isF16();
    const char *cType = isF32 ? "float" : (isF16 ? "__half" : "__bang_bfloat16");
    const char *nramType = isF32 ? "float" : (isF16 ? "half" : "__bang_bfloat16");
    const char *toF32 = isF16 ? "__bang_half2float" : "__bang_bfloat162float";
    const char *fromF32 = isF16 ? "__bang_float2half" : "__bang_float2bfloat16";

    os << "{\n";
    os.indent();
    os << "const size_t _pa_H = (size_t)" << nm(headSize) << ";\n"
       << "const size_t _pa_pbs = (size_t)" << nm(pageBlockSize) << ";\n"
       << "const bool _pa_fast = (_pa_H > 0 && _pa_H <= 256 && ((_pa_H & 63) == 0)) &&\n"
       << "    (_pa_pbs > 0 && _pa_pbs <= 64) &&\n"
       << "    (" << nm(kRowStride) << " == (int64_t)_pa_H && "
       << nm(vRowStride) << " == (int64_t)_pa_H) &&\n"
       << "    (" << nm(numHeads) << " > 0 && " << nm(numKvHeads) << " > 0);\n"
       << "if (_pa_fast) {\n";
    os.indent();
    os << "const size_t _pa_gtok0 = (size_t)taskIdX;\n"
       << "const size_t _pa_nh = (size_t)" << nm(numHeads) << ";\n"
       << "const size_t _pa_nkv = (size_t)" << nm(numKvHeads) << ";\n"
       << "const size_t _pa_gqa = _pa_nh / _pa_nkv;\n"
       << "const bool _pa_seq_direct = (" << nm(cuSeqlensQ)
       << " != nullptr) && ((size_t)taskDimX == (size_t)" << nm(numSeqs) << ");\n"
       << "const size_t _pa_hpt = (_pa_seq_direct && (size_t)taskDimY < _pa_nh && (_pa_nh % (size_t)taskDimY == 0)) ? (_pa_nh / (size_t)taskDimY) : 1UL;\n"
       << "const size_t _pa_hbase = (size_t)taskIdY * _pa_hpt;\n"
       << "if (_pa_hbase >= _pa_nh) return;\n"
       << "size_t _pa_grp = 1;\n"
       << "if (!_pa_seq_direct && (size_t)taskDimY >= _pa_nh && _pa_gqa > 1 && (_pa_nh % _pa_gqa == 0)) {\n"
       << "  const size_t _pa_kv_tasks = (size_t)taskDimX * _pa_nkv;\n"
       << "  if (_pa_kv_tasks >= 16) _pa_grp = _pa_gqa;\n"
       << "  else if (_pa_kv_tasks * 2 >= 16 && (_pa_gqa % 2 == 0)) _pa_grp = _pa_gqa / 2;\n"
       << "  else if (_pa_kv_tasks * 4 >= 16 && (_pa_gqa % 4 == 0)) _pa_grp = _pa_gqa / 4;\n"
       << "  if (_pa_grp > 8 || (_pa_grp * _pa_H > 1024)) _pa_grp = 1;\n"
       << "}\n"
       << "if ((_pa_hbase % _pa_grp) != 0) return;\n"
       << "size_t _pa_seq = _pa_gtok0, _pa_qtok_begin = 0, _pa_qtok_end = 1, _pa_qlen = 1, _pa_seq_tok0 = _pa_gtok0;\n"
       << "if (" << nm(cuSeqlensQ) << " != nullptr) {\n"
       << "  if (_pa_seq_direct) {\n"
       << "    _pa_seq = _pa_gtok0;\n"
       << "    _pa_seq_tok0 = (size_t)" << nm(cuSeqlensQ) << "[_pa_seq];\n"
       << "    _pa_qlen = (size_t)(" << nm(cuSeqlensQ) << "[_pa_seq + 1] - "
       << nm(cuSeqlensQ) << "[_pa_seq]);\n"
       << "    _pa_qtok_begin = 0;\n"
       << "    _pa_qtok_end = _pa_qlen;\n"
       << "  } else {\n"
       << "    size_t _lo = 0, _hi = (" << nm(numSeqs)
       << " == 0) ? 0 : (size_t)(" << nm(numSeqs) << " - 1);\n"
       << "    _pa_seq = 0;\n"
       << "    while (_lo <= _hi) {\n"
       << "      size_t _mid = (_lo + _hi) >> 1;\n"
       << "      size_t _st = (size_t)" << nm(cuSeqlensQ) << "[_mid];\n"
       << "      size_t _en = (size_t)" << nm(cuSeqlensQ) << "[_mid + 1];\n"
       << "      if (_pa_gtok0 >= _st && _pa_gtok0 < _en) { _pa_seq = _mid; break; }\n"
       << "      else if (_pa_gtok0 < _st) { if (_mid == 0) break; _hi = _mid - 1; }\n"
       << "      else { _lo = _mid + 1; }\n"
       << "    }\n"
       << "    _pa_seq_tok0 = (size_t)" << nm(cuSeqlensQ) << "[_pa_seq];\n"
       << "    _pa_qtok_begin = _pa_gtok0 - _pa_seq_tok0;\n"
       << "    _pa_qlen = (size_t)(" << nm(cuSeqlensQ) << "[_pa_seq + 1] - "
       << nm(cuSeqlensQ) << "[_pa_seq]);\n"
       << "    _pa_qtok_end = _pa_qtok_begin + 1;\n"
       << "  }\n"
       << "}\n"
       << "const bool _pa_qmode = _pa_seq_direct || ((" << nm(cuSeqlensQ)
       << " != nullptr) && (_pa_grp == 1) && ((size_t)taskDimX > 1) && (_pa_qlen > 1));\n"
       << "const size_t _pa_qgrp = (_pa_H <= 128) ? 16UL : 4UL;\n"
       << "if (_pa_qmode && !_pa_seq_direct) {\n"
       << "  if ((_pa_qtok_begin % _pa_qgrp) != 0) return;\n"
       << "  _pa_qtok_end = _pa_qtok_begin + _pa_qgrp;\n"
       << "  if (_pa_qtok_end > _pa_qlen) _pa_qtok_end = _pa_qlen;\n"
       << "}\n"
       << "const size_t _pa_tot_kv = (size_t)" << nm(totalKvLens)
       << "[_pa_seq * (size_t)" << nm(lenStride) << "];\n"
       << "const auto *_pa_bt = " << nm(blockTables) << " + (int64_t)_pa_seq * "
       << nm(btBatchStride) << ";\n"
       << "__nram__ float _pa_qf[2048], _pa_acc[2048];\n"
       << "__nram__ float _pa_sc[16 * 128], _pa_pr[16 * 128], _pa_pk64[64];\n"
       << "__nram__ float _pa_neg[128], _pa_zero[128];\n"
       << "__wram__ float _pa_wb[123904];\n"
       << "float _pa_rmax[16], _pa_rsum[16], _pa_alibi[16];\n";
    if (isF32)
      os << "__nram__ float _pa_kbuf[2][8192], _pa_vbuf[2][8192], _pa_vt[8192];\n";
    else
      os << "__nram__ float _pa_kvf[16384];\n__nram__ " << nramType
         << " _pa_kbuf[2][16384], _pa_vbuf[2][16384];\n";
    os << "__bang_write_value(_pa_neg, 128, -3.4e38f);\n"
       << "__bang_write_value(_pa_zero, 128, 0.0f);\n"
       << "for (size_t _pa_hi = 0; _pa_hi < _pa_hpt; ++_pa_hi) {\n";
    os.indent();
    os << "const size_t _pa_head0 = _pa_hbase + _pa_hi;\n"
       << "const size_t _pa_kv_head = _pa_head0 / _pa_gqa;\n"
       << "const int64_t _pa_kh_off = (int64_t)_pa_kv_head * " << nm(kHeadStride)
       << ";\n"
       << "const int64_t _pa_vh_off = (int64_t)_pa_kv_head * " << nm(vHeadStride)
       << ";\n"
       << "for (size_t _pa_qtok = _pa_qtok_begin; _pa_qtok < _pa_qtok_end; _pa_qtok += _pa_qgrp) {\n";
    os.indent();
    os << "const size_t _pa_gtok = _pa_seq_tok0 + _pa_qtok;\n"
       << "size_t _pa_M = _pa_grp;\n"
       << "if (_pa_qmode) {\n"
       << "  _pa_M = _pa_qtok_end - _pa_qtok;\n"
       << "  if (_pa_M > _pa_qgrp) _pa_M = _pa_qgrp;\n"
       << "}\n"
       << "const size_t _pa_causal = (_pa_tot_kv - _pa_qlen) + _pa_qtok;\n"
       << "const size_t _pa_total_t = _pa_causal + (_pa_qmode ? _pa_M : 1UL);\n"
       << "const float _pa_ah0 = (" << nm(alibiSlopes) << " == nullptr) ? 0.0f : "
       << nm(alibiSlopes) << "[_pa_head0];\n"
       << "for (size_t _g = 0; _g < _pa_M; ++_g) {\n"
       << "  _pa_alibi[_g] = _pa_qmode ? _pa_ah0 : ((" << nm(alibiSlopes)
       << " == nullptr) ? 0.0f : " << nm(alibiSlopes) << "[_pa_head0 + _g]);\n"
       << "  _pa_rmax[_g] = -INFINITY;\n"
       << "  _pa_rsum[_g] = 0.0f;\n"
       << "}\n"
       << "if (_pa_qmode && _pa_M > 1 && " << nm(qStride) << " > 0 && "
       << nm(qStride) << " * (int64_t)sizeof(" << nramType
       << ") <= 0x1fffffff) {\n"
       << "  const " << cType << " *_q0 = " << nm(qMem)
       << " + (int64_t)_pa_gtok * " << nm(qStride) << " + (int64_t)_pa_head0 * "
       << nm(qHeadStride) << ";\n";
    if (isF32)
      os << "  __memcpy(_pa_qf, _q0, (uint32_t)(_pa_H * sizeof(float)), GDRAM2NRAM, (uint32_t)(_pa_H * sizeof(float)), (int32_t)("
         << nm(qStride) << " * (int64_t)sizeof(float)), (uint32_t)(_pa_M - 1));\n";
    else
      os << "  __memcpy(_pa_kbuf[0], _q0, (uint32_t)(_pa_H * sizeof(" << nramType
         << ")), GDRAM2NRAM, (uint32_t)(_pa_H * sizeof(" << nramType
         << ")), (int32_t)(" << nm(qStride) << " * (int64_t)sizeof(" << nramType
         << ")), (uint32_t)(_pa_M - 1));\n  " << toF32
         << "(_pa_qf, _pa_kbuf[0], (uint32_t)(_pa_M * _pa_H));\n";
    os << "} else {\n"
       << "  for (size_t _g = 0; _g < _pa_M; ++_g) {\n"
       << "    const size_t _tok_g = _pa_qmode ? (_pa_gtok + _g) : _pa_gtok;\n"
       << "    const size_t _hd = _pa_qmode ? _pa_head0 : (_pa_head0 + _g);\n"
       << "    const " << cType << " *_qv = " << nm(qMem)
       << " + (int64_t)_tok_g * " << nm(qStride) << " + (int64_t)_hd * "
       << nm(qHeadStride) << ";\n";
    if (isF32)
      os << "    __memcpy(_pa_qf + _g * _pa_H, _qv, _pa_H * sizeof(float), GDRAM2NRAM);\n";
    else
      os << "    __memcpy(_pa_kbuf[0], _qv, _pa_H * sizeof(" << nramType
         << "), GDRAM2NRAM);\n    " << toF32
         << "(_pa_qf + _g * _pa_H, _pa_kbuf[0], (uint32_t)_pa_H);\n";
    os << "  }\n"
       << "}\n"
       << "__bang_mul_scalar(_pa_qf, _pa_qf, " << nm(scaleVal)
       << ", (uint32_t)(_pa_M * _pa_H));\n"
       << "__bang_write_value(_pa_acc, (uint32_t)(_pa_M * _pa_H), 0.0f);\n"
       << "size_t _pa_max_toks = "
       << (isF32 ? "(_pa_H <= 128) ? 64UL : 32UL" : "(_pa_H <= 128) ? 128UL : 64UL")
       << ";\n"
       << "if (_pa_H <= 128 && _pa_total_t <= 64 && _pa_max_toks > 64) _pa_max_toks = 64UL;\n"
       << "size_t _pa_max_pages = _pa_max_toks / _pa_pbs;\n"
       << "if (_pa_max_pages == 0) _pa_max_pages = 1;\n"
       << "const size_t _pa_num_pages = (_pa_total_t + _pa_pbs - 1) / _pa_pbs;\n"
       << "size_t _pa_cur_toks = 0;\n"
       << "if (_pa_num_pages > 0) {\n"
       << "  size_t _p1_0 = _pa_max_pages; if (_p1_0 > _pa_num_pages) _p1_0 = _pa_num_pages;\n"
       << "  for (size_t _p = 0; _p < _p1_0; ++_p) {\n"
       << "    const int64_t _phys = (int64_t)_pa_bt[_p];\n"
       << "    size_t _ntok = _pa_total_t - _p * _pa_pbs; if (_ntok > _pa_pbs) _ntok = _pa_pbs;\n"
       << "    const size_t _bytes = _ntok * _pa_H * sizeof(" << nramType << ");\n"
       << "    __memcpy_async(_pa_kbuf[0] + _pa_cur_toks * _pa_H, " << nm(kMem)
       << " + _phys * " << nm(kBatchStride)
       << " + _pa_kh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
       << "    __memcpy_async(_pa_vbuf[0] + _pa_cur_toks * _pa_H, " << nm(vMem)
       << " + _phys * " << nm(vBatchStride)
       << " + _pa_vh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
       << "    _pa_cur_toks += _ntok;\n"
       << "  }\n"
       << "}\n"
       << "int _pa_slot = 0;\n"
       << "for (size_t _p0 = 0; _p0 < _pa_num_pages; _p0 += _pa_max_pages) {\n";
    os.indent();
    os << "const size_t _p1 = (_p0 + _pa_max_pages < _pa_num_pages) ? (_p0 + _pa_max_pages) : _pa_num_pages;\n"
       << "const size_t _chunk_t0 = _p0 * _pa_pbs;\n"
       << "const size_t _tok_off = _pa_cur_toks;\n"
       << "__sync_io();\n"
       << "size_t _pa_nxt_toks = 0;\n"
       << "if (_p1 < _pa_num_pages) {\n"
       << "  const int _nxt = _pa_slot ^ 1;\n"
       << "  size_t _p2 = _p1 + _pa_max_pages; if (_p2 > _pa_num_pages) _p2 = _pa_num_pages;\n"
       << "  __sync_compute();\n"
       << "  for (size_t _p = _p1; _p < _p2; ++_p) {\n"
       << "    const int64_t _phys = (int64_t)_pa_bt[_p];\n"
       << "    size_t _ntok = _pa_total_t - _p * _pa_pbs; if (_ntok > _pa_pbs) _ntok = _pa_pbs;\n"
       << "    const size_t _bytes = _ntok * _pa_H * sizeof(" << nramType << ");\n"
       << "    __memcpy_async(_pa_kbuf[_nxt] + _pa_nxt_toks * _pa_H, " << nm(kMem)
       << " + _phys * " << nm(kBatchStride)
       << " + _pa_kh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
       << "    __memcpy_async(_pa_vbuf[_nxt] + _pa_nxt_toks * _pa_H, " << nm(vMem)
       << " + _phys * " << nm(vBatchStride)
       << " + _pa_vh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
       << "    _pa_nxt_toks += _ntok;\n"
       << "  }\n"
       << "}\n";
    if (isF32) {
      os << "float *_pa_kf_cur = _pa_kbuf[_pa_slot];\n"
         << "float *_pa_vf_cur = _pa_vbuf[_pa_slot];\n"
         << "if (_tok_off < _pa_max_toks) {\n"
         << "  __bang_write_value(_pa_kf_cur + _tok_off * _pa_H, (uint32_t)((_pa_max_toks - _tok_off) * _pa_H), 0.0f);\n"
         << "  __bang_write_value(_pa_vf_cur + _tok_off * _pa_H, (uint32_t)((_pa_max_toks - _tok_off) * _pa_H), 0.0f);\n"
         << "}\n"
         << "__bang_reshape_filter(_pa_wb, _pa_kf_cur, (uint32_t)_pa_max_toks, 1, 1, (uint32_t)_pa_H, NRAM2WRAM);\n"
         << "__sync_move();\n"
         << "__bang_matmul(_pa_sc, _pa_qf, _pa_wb, (uint32_t)_pa_M, (uint32_t)_pa_H, (uint32_t)_pa_max_toks);\n";
    } else {
      os << toF32
         << "(_pa_kvf, _pa_kbuf[_pa_slot], (uint32_t)(_tok_off * _pa_H));\n"
         << "if (_tok_off < _pa_max_toks) {\n"
         << "  __bang_write_value(_pa_kvf + _tok_off * _pa_H, (uint32_t)((_pa_max_toks - _tok_off) * _pa_H), 0.0f);\n"
         << "}\n"
         << "__bang_reshape_filter(_pa_wb, _pa_kvf, (uint32_t)_pa_max_toks, 1, 1, (uint32_t)_pa_H, NRAM2WRAM);\n"
         << "__sync_move();\n"
         << "__bang_matmul(_pa_sc, _pa_qf, _pa_wb, (uint32_t)_pa_M, (uint32_t)_pa_H, (uint32_t)_pa_max_toks);\n";
    }
    os << "for (size_t _g = 0; _g < _pa_M; ++_g) {\n";
    os.indent();
    os << "float *_scg = _pa_sc + _g * _pa_max_toks;\n"
       << "float *_prg = _pa_pr + _g * _pa_max_toks;\n"
       << "float *_accg = _pa_acc + _g * _pa_H;\n"
       << "const size_t _pa_causal_g = _pa_causal + (_pa_qmode ? _g : 0UL);\n"
       << "if (_chunk_t0 > _pa_causal_g) {\n"
       << "  __bang_write_value(_prg, (uint32_t)_pa_max_toks, 0.0f);\n"
       << "  continue;\n"
       << "}\n"
       << "size_t _valid_g = _pa_causal_g - _chunk_t0 + 1;\n"
       << "if (_valid_g > _tok_off) _valid_g = _tok_off;\n"
       << "if (_pa_alibi[_g] != 0.0f) {\n"
       << "  const float _sl = _pa_alibi[_g];\n"
       << "  for (size_t _i = 0; _i < _valid_g; ++_i) _scg[_i] += _sl * -(float)(_pa_causal_g - (_chunk_t0 + _i));\n"
       << "}\n"
       << "if (_valid_g < _pa_max_toks) __memcpy(_scg + _valid_g, _pa_neg, (_pa_max_toks - _valid_g) * sizeof(float), NRAM2NRAM);\n"
       << "__bang_argmax(_pa_pk64, _scg, (uint32_t)_pa_max_toks);\n"
       << "const float _cmax = _pa_pk64[0];\n"
       << "const float _nmax = (_cmax > _pa_rmax[_g]) ? _cmax : _pa_rmax[_g];\n"
       << "const float _rescale = (_pa_rmax[_g] == -INFINITY) ? 0.0f : __cn_scalar_exp_f32(_pa_rmax[_g] - _nmax);\n"
       << "__bang_sub_scalar(_scg, _scg, _nmax, (uint32_t)_pa_max_toks);\n"
       << "__bang_maximum_scalar(_scg, _scg, -80.0f, (uint32_t)_pa_max_toks);\n"
       << "__bang_active_exp_less_0(_prg, _scg, (uint32_t)_pa_max_toks);\n"
       << "if (_valid_g < _pa_max_toks) __memcpy(_prg + _valid_g, _pa_zero, (_pa_max_toks - _valid_g) * sizeof(float), NRAM2NRAM);\n"
       << "const float _csum = __bang_sum(_prg, (uint32_t)_pa_max_toks);\n"
       << "_pa_rsum[_g] = _pa_rsum[_g] * _rescale + _csum;\n"
       << "_pa_rmax[_g] = _nmax;\n"
       << "if (_rescale != 1.0f && _rescale != 0.0f) __bang_mul_scalar(_accg, _accg, _rescale, (uint32_t)_pa_H);\n";
    os.unindent() << "}\n";
    if (isF32) {
      os << "__bang_transpose(_pa_vt, _pa_vf_cur, (uint32_t)_pa_max_toks, (uint32_t)_pa_H);\n"
         << "__bang_reshape_filter(_pa_wb, _pa_vt, (uint32_t)_pa_H, 1, 1, (uint32_t)_pa_max_toks, NRAM2WRAM);\n"
         << "__sync_move();\n"
         << "__bang_matmul(_pa_vt, _pa_pr, _pa_wb, (uint32_t)_pa_M, (uint32_t)_pa_max_toks, (uint32_t)_pa_H);\n"
         << "__bang_add(_pa_acc, _pa_acc, _pa_vt, (uint32_t)(_pa_M * _pa_H));\n";
    } else {
      os << "if (_tok_off < _pa_max_toks) {\n"
         << "  __bang_write_value((uint16_t*)_pa_vbuf[_pa_slot] + _tok_off * _pa_H, (uint32_t)((_pa_max_toks - _tok_off) * _pa_H), (uint16_t)0);\n"
         << "}\n"
         << "__bang_transpose(_pa_kbuf[_pa_slot], _pa_vbuf[_pa_slot], (uint32_t)_pa_max_toks, (uint32_t)_pa_H);\n"
         << toF32
         << "(_pa_kvf, _pa_kbuf[_pa_slot], (uint32_t)(_pa_max_toks * _pa_H));\n"
         << "__bang_reshape_filter(_pa_wb, _pa_kvf, (uint32_t)_pa_H, 1, 1, (uint32_t)_pa_max_toks, NRAM2WRAM);\n"
         << "__sync_move();\n"
         << "__bang_matmul(_pa_kvf, _pa_pr, _pa_wb, (uint32_t)_pa_M, (uint32_t)_pa_max_toks, (uint32_t)_pa_H);\n"
         << "__bang_add(_pa_acc, _pa_acc, _pa_kvf, (uint32_t)(_pa_M * _pa_H));\n";
    }
    os << "_pa_cur_toks = _pa_nxt_toks;\n"
       << "_pa_slot ^= 1;\n";
    os.unindent() << "}\n"
       << "for (size_t _g = 0; _g < _pa_M; ++_g) {\n"
       << "  const float _inv = 1.0f / (_pa_rsum[_g] + 1.0e-6f);\n"
       << "  __bang_mul_scalar(_pa_acc + _g * _pa_H, _pa_acc + _g * _pa_H, _inv, (uint32_t)_pa_H);\n"
       << "}\n"
       << "if (_pa_qmode && _pa_M > 1 && " << nm(oStride) << " > 0 && "
       << nm(oStride) << " * (int64_t)sizeof(" << nramType
       << ") <= 0x1fffffff) {\n"
       << "  " << cType << " *_o0 = " << nm(outMem) << " + (int64_t)_pa_gtok * "
       << nm(oStride) << " + (int64_t)_pa_head0 * " << nm(oHeadStride) << ";\n";
    if (isF32)
      os << "  __memcpy(_o0, _pa_acc, (uint32_t)(_pa_H * sizeof(float)), NRAM2GDRAM, (uint32_t)("
         << nm(oStride)
         << " * (int64_t)sizeof(float)), (uint32_t)(_pa_H * sizeof(float)), (uint32_t)(_pa_M - 1));\n";
    else
      os << "  " << fromF32
         << "(_pa_kbuf[0], _pa_acc, (uint32_t)(_pa_M * _pa_H));\n"
         << "  __memcpy(_o0, _pa_kbuf[0], (uint32_t)(_pa_H * sizeof(" << nramType
         << ")), NRAM2GDRAM, (uint32_t)(" << nm(oStride)
         << " * (int64_t)sizeof(" << nramType << ")), (uint32_t)(_pa_H * sizeof("
         << nramType << ")), (uint32_t)(_pa_M - 1));\n";
    os << "} else {\n"
       << "  for (size_t _g = 0; _g < _pa_M; ++_g) {\n"
       << "    const size_t _tok_g = _pa_qmode ? (_pa_gtok + _g) : _pa_gtok;\n"
       << "    const size_t _hd = _pa_qmode ? _pa_head0 : (_pa_head0 + _g);\n"
       << "    " << cType << " *_outp = " << nm(outMem)
       << " + (int64_t)_tok_g * " << nm(oStride) << " + (int64_t)_hd * "
       << nm(oHeadStride) << ";\n";
    if (isF32)
      os << "    __memcpy(_outp, _pa_acc + _g * _pa_H, _pa_H * sizeof(float), NRAM2GDRAM);\n";
    else
      os << "    " << fromF32
         << "(_pa_kbuf[0], _pa_acc + _g * _pa_H, (uint32_t)_pa_H);\n"
         << "    __memcpy(_outp, _pa_kbuf[0], _pa_H * sizeof(" << nramType
         << "), NRAM2GDRAM);\n";
    os << "  }\n"
       << "}\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n"
       << "return;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
  }
};

// ============================================================================
// Pass 5C: BlockLocalAttentionMatmul
// General IR-driven 3-D block local+history attention matmul pass.
// Recognizes BlockId(X,Y,Z) kernels performing L2-normalized Q/K, dual
// dot-products Q@State^T and Q@K^T, row softmax with log(valid_bs/ref_bs)
// history bucket, and W@V value matmul via WRAM __bang_matmul.
// Extracts all memrefs, strides, sizes, and per-head scalar buffers purely
// from the MLIR SSA graph.
// ============================================================================
struct BlockLocalAttentionMatmul {
  Value qMem, kMem, vMem, stateMem, indicesMem, validMem, outMem;
  Value lsMem, hbMem, hcMem;
  Value lsDtype, hbDtype, hcDtype;
  Value qStrideT, qStrideH, qStrideK;
  Value kStrideT, kStrideH, kStrideK;
  Value vStrideT, vStrideH, vStrideV;
  Value stSlotStride, stHStride, stVStride, stKStride;
  Value outStrideT, outStrideH, outStrideV;
  Value scaleVal, refBsVal, blockSize, numSlots;
  Value numQHeads, numKHeads, numVHeads;
  Type elemTy;

  static Value stripI(Value v) { return GroupedRowTopK::stripInt(v); }
  static bool isBlockDim(Value v, StringRef d) {
    auto bid = stripI(v).getDefiningOp<npu::BlockIdOp>();
    return bid && bid.getDimension() == d;
  }

  bool match(gpu::GPUFuncOp fn) {
    bool hasX = false, hasY = false, hasZ = false;
    fn.walk([&](npu::BlockIdOp bid) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    });
    if (!hasX || !hasY || !hasZ)
      return false;

    auto isFuncArg = [&](Value v) -> bool {
      auto ba = dyn_cast<BlockArgument>(v);
      return ba && ba.getOwner() == &fn.getBody().front();
    };

    // Classify memref args by element type and load/store usage.
    llvm::DenseMap<Value, bool> hasMemLoad, hasMemStore;
    fn.walk([&](memref::LoadOp ld) {
      if (isFuncArg(ld.getMemref()))
        hasMemLoad[ld.getMemref()] = true;
    });
    fn.walk([&](memref::StoreOp st) {
      if (isFuncArg(st.getMemRef()))
        hasMemStore[st.getMemRef()] = true;
    });

    SmallVector<Value, 6> roFloatMems, bytePtrArgs;
    for (BlockArgument arg : fn.getArguments()) {
      auto mr = dyn_cast<MemRefType>(arg.getType());
      if (!mr || mr.getRank() != 1)
        continue;
      Type et = mr.getElementType();
      if (hasMemStore.lookup(arg)) {
        if (!MatrixStateRecurrence::isFloatElem(et) || outMem)
          return false;
        outMem = arg;
      } else if (et.isInteger(32) || et.isInteger(64)) {
        if (indicesMem)
          return false;
        indicesMem = arg;
      } else if (et.isInteger(8)) {
        if (hasMemLoad.lookup(arg)) {
          if (validMem)
            return false;
          validMem = arg;
        } else {
          bytePtrArgs.push_back(arg);
        }
      } else if (MatrixStateRecurrence::isFloatElem(et) &&
                 hasMemLoad.lookup(arg)) {
        roFloatMems.push_back(arg);
      }
    }
    if (!outMem || !indicesMem || !validMem || bytePtrArgs.size() != 3 ||
        roFloatMems.size() != 4)
      return false;
    elemTy = cast<MemRefType>(outMem.getType()).getElementType();

    // Extract indicesLoad (slot), numSlots (slot < numSlots), blockSize (req * blockSize).
    Value slotVal, reqVal;
    fn.walk([&](memref::LoadOp ld) {
      if (!slotVal && ld.getMemref() == indicesMem) {
        slotVal = ld.getResult();
        reqVal = stripI(ld.getIndices()[0]);
      }
    });
    if (!slotVal || !reqVal)
      return false;
    fn.walk([&](arith::CmpIOp cmp) {
      if (!numSlots && cmp.getPredicate() == arith::CmpIPredicate::slt &&
          stripI(cmp.getLhs()) == slotVal && isFuncArg(stripI(cmp.getRhs())))
        numSlots = stripI(cmp.getRhs());
    });
    Value rowBaseVal;
    fn.walk([&](arith::MulIOp mul) {
      if (blockSize)
        return;
      Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
      if (a == reqVal && isFuncArg(b) && b != numSlots) {
        blockSize = b;
        rowBaseVal = mul.getResult();
      } else if (b == reqVal && isFuncArg(a) && a != numSlots) {
        blockSize = a;
        rowBaseVal = mul.getResult();
      }
    });
    if (!numSlots || !blockSize || !rowBaseVal)
      return false;

    auto findMulArg = [&](Value idx,
                          llvm::function_ref<bool(Value)> pred) -> Value {
      SmallVector<Value, 12> terms;
      MatrixStateRecurrence::collectAddTerms(idx, terms);
      for (Value tm : terms) {
        if (auto m = stripI(tm).getDefiningOp<arith::MulIOp>()) {
          Value a = stripI(m.getLhs()), b = stripI(m.getRhs());
          if (pred(a) && isFuncArg(b))
            return b;
          if (pred(b) && isFuncArg(a))
            return a;
        }
      }
      return Value();
    };

    // Extract outMem strides from the inactive-request zero-store loop!
    fn.walk([&](memref::StoreOp st) {
      if (outStrideT || st.getMemRef() != outMem)
        return;
      Value idx = st.getIndices()[0];
      outStrideH = findMulArg(idx, [](Value v) { return isBlockDim(v, "Z"); });
      outStrideT = findMulArg(idx, [&](Value v) {
        return v == rowBaseVal ||
               MatrixStateRecurrence::dependsOnValue(v, rowBaseVal);
      });
      outStrideV = findMulArg(idx, [](Value v) {
        return MatrixStateRecurrence::dependsOnValue(v, Value()) ||
               !isBlockDim(v, "Z");
      });
      // Refine outStrideV: the multiplier of `(v0 + ...)` depending on BlockId(X).
      outStrideV = findMulArg(idx, [&](Value v) {
        SmallVector<Value, 8> wl = {v};
        llvm::DenseSet<Value> vis;
        while (!wl.empty()) {
          Value x = wl.pop_back_val();
          if (!vis.insert(x).second)
            continue;
          if (isBlockDim(x, "X"))
            return true;
          if (Operation *d = x.getDefiningOp())
            if (isa<arith::AddIOp, arith::MulIOp, arith::IndexCastOp,
                    emitc::CastOp, arith::ExtSIOp>(d))
              for (Value o : d->getOperands())
                wl.push_back(o);
        }
        return false;
      });
    });
    if (!outStrideT || !outStrideH || !outStrideV)
      return false;

    // Collect slotVal and any reload of slotVal from a local NRAM cache memref.
    SmallVector<Value, 4> slotVals = {slotVal};
    llvm::DenseSet<Value> slotCaches;
    fn.walk([&](memref::StoreOp st) {
      if (st.getValue() == slotVal && !isFuncArg(st.getMemRef()))
        slotCaches.insert(st.getMemRef());
    });
    fn.walk([&](memref::LoadOp ld) {
      if (slotCaches.contains(ld.getMemref()))
        slotVals.push_back(ld.getResult());
    });
    auto dependsOnSlot = [&](Value v) {
      for (Value sv : slotVals)
        if (v == sv || MatrixStateRecurrence::dependsOnValue(v, sv))
          return true;
      return false;
    };

    // Identify stateMem (the float memref indexed by slotVal) and its 4 strides.
    for (Value m : roFloatMems) {
      fn.walk([&](memref::LoadOp ld) {
        if (stateMem || ld.getMemref() != m)
          return;
        Value idx = ld.getIndices()[0];
        if (dependsOnSlot(idx)) {
          stateMem = m;
          stSlotStride = findMulArg(idx, dependsOnSlot);
          stHStride =
              findMulArg(idx, [](Value v) { return isBlockDim(v, "Z"); });
          stVStride = findMulArg(idx, [](Value v) {
            SmallVector<Value, 8> wl = {v};
            llvm::DenseSet<Value> vis;
            while (!wl.empty()) {
              Value x = wl.pop_back_val();
              if (!vis.insert(x).second)
                continue;
              if (isBlockDim(x, "X"))
                return true;
              if (Operation *d = x.getDefiningOp())
                if (isa<arith::AddIOp, arith::MulIOp, arith::IndexCastOp,
                        emitc::CastOp, arith::ExtSIOp>(d))
                  for (Value o : d->getOperands())
                    wl.push_back(o);
            }
            return false;
          });
          // stKStride: the remaining func-arg multiplier in idx.
          SmallVector<Value, 12> ts;
          MatrixStateRecurrence::collectAddTerms(idx, ts);
          for (Value tm : ts) {
            if (auto mul = stripI(tm).getDefiningOp<arith::MulIOp>()) {
              Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
              for (Value cand : {a, b}) {
                if (isFuncArg(cand) && cand != stSlotStride &&
                    cand != stHStride && cand != stVStride)
                  stKStride = cand;
              }
            }
          }
        }
      });
    }
    if (!stateMem || !stSlotStride || !stHStride || !stVStride || !stKStride)
      return false;

    // Identify qMem, kMem (in RowNorm 0..4 square-sum loops) and vMem (remaining).
    auto extractHeadDiv = [&](Value idx, Value hStride, Value &numVH,
                              Value &numXH) {
      SmallVector<Value, 12> ts;
      MatrixStateRecurrence::collectAddTerms(idx, ts);
      for (Value tm : ts) {
        if (auto mul = stripI(tm).getDefiningOp<arith::MulIOp>()) {
          Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
          Value hVal = (b == hStride) ? a : ((a == hStride) ? b : Value());
          if (!hVal)
            continue;
          if (auto d1 = stripI(hVal).getDefiningOp<arith::DivSIOp>()) {
            if (isBlockDim(d1.getLhs(), "Z")) {
              if (auto d2 = stripI(d1.getRhs()).getDefiningOp<arith::DivSIOp>()) {
                if (isFuncArg(stripI(d2.getLhs())) &&
                    isFuncArg(stripI(d2.getRhs()))) {
                  numVH = stripI(d2.getLhs());
                  numXH = stripI(d2.getRhs());
                }
              }
            }
          }
        }
      }
    };

    for (Value m : roFloatMems) {
      if (m == stateMem)
        continue;
      if (cast<MemRefType>(m.getType()).getElementType() != elemTy)
        return false;
      bool inNormLoop = false;
      memref::LoadOp normLd;
      fn.walk([&](memref::LoadOp ld) {
        if (ld.getMemref() != m || normLd)
          return;
        if (auto sf = ld->getParentOfType<scf::ForOp>()) {
          APInt ub;
          if (matchPattern(sf.getUpperBound(), m_ConstantInt(&ub)) &&
              ub.getSExtValue() == 4) {
            bool hasSq = false;
            sf.walk([&](Operation *sub) {
              if (isa<emitc::MulOp, arith::MulFOp>(sub) &&
                  sub->getOperand(0) == sub->getOperand(1))
                hasSq = true;
            });
            if (hasSq) {
              inNormLoop = true;
              normLd = ld;
            }
          }
        }
      });
      if (inNormLoop && normLd) {
        Value idx = normLd.getIndices()[0];
        Value sT = findMulArg(idx, [&](Value v) {
          return v == rowBaseVal ||
                 MatrixStateRecurrence::dependsOnValue(v, rowBaseVal);
        });
        // Check if sT's partner also adds rtile*16 (depends on BlockId(Y) rem).
        bool isQ = false;
        SmallVector<Value, 12> ts;
        MatrixStateRecurrence::collectAddTerms(idx, ts);
        Value sH, sK;
        for (Value tm : ts) {
          if (auto mul = stripI(tm).getDefiningOp<arith::MulIOp>()) {
            Value a = stripI(mul.getLhs()), b = stripI(mul.getRhs());
            if (b == sT || a == sT) {
              Value partner = (b == sT) ? a : b;
              // Q adds `row = rtile*16 + warp` inside `(row_base + row) * q_stride_t`.
              SmallVector<Value, 16> wl = {partner};
              llvm::DenseSet<Value> vis;
              while (!wl.empty()) {
                Value x = wl.pop_back_val();
                if (!vis.insert(x).second)
                  continue;
                if (isa_and_nonnull<arith::RemSIOp>(x.getDefiningOp()))
                  isQ = true;
                if (Operation *d = x.getDefiningOp())
                  if (isa<arith::AddIOp, arith::MulIOp, arith::IndexCastOp,
                          emitc::CastOp, arith::ExtSIOp>(d))
                    for (Value o : d->getOperands())
                      wl.push_back(o);
              }
            } else {
              for (Value cand : {a, b}) {
                if (isFuncArg(cand) && cand != sT) {
                  Value other = (cand == a) ? b : a;
                  if (MatrixStateRecurrence::dependsOnValue(
                          other, normLd->getParentOfType<scf::ForOp>()
                                     .getInductionVar()))
                    sK = cand;
                  else
                    sH = cand;
                }
              }
            }
          }
        }
        if (isQ && !qMem) {
          qMem = m;
          qStrideT = sT;
          qStrideH = sH;
          qStrideK = sK;
          extractHeadDiv(idx, sH, numVHeads, numQHeads);
        } else if (!isQ && !kMem) {
          kMem = m;
          kStrideT = sT;
          kStrideH = sH;
          kStrideK = sK;
          Value vh2;
          extractHeadDiv(idx, sH, vh2, numKHeads);
        }
      } else if (!vMem) {
        vMem = m;
        fn.walk([&](memref::LoadOp ld) {
          if (vStrideT || ld.getMemref() != m)
            return;
          Value idx = ld.getIndices()[0];
          vStrideT = findMulArg(idx, [&](Value v) {
            return v == rowBaseVal ||
                   MatrixStateRecurrence::dependsOnValue(v, rowBaseVal);
          });
          vStrideH =
              findMulArg(idx, [](Value v) { return isBlockDim(v, "Z"); });
          vStrideV = findMulArg(idx, [](Value v) {
            SmallVector<Value, 8> wl = {v};
            llvm::DenseSet<Value> vis;
            while (!wl.empty()) {
              Value x = wl.pop_back_val();
              if (!vis.insert(x).second)
                continue;
              if (isBlockDim(x, "X"))
                return true;
              if (Operation *d = x.getDefiningOp())
                if (isa<arith::AddIOp, arith::MulIOp, arith::IndexCastOp,
                        emitc::CastOp, arith::ExtSIOp>(d))
                  for (Value o : d->getOperands())
                    wl.push_back(o);
            }
            return false;
          });
        });
      }
    }
    if (!qMem || !kMem || !vMem || !qStrideT || !qStrideH || !qStrideK ||
        !kStrideT || !kStrideH || !kStrideK || !vStrideT || !vStrideH ||
        !vStrideV || !numVHeads || !numQHeads || !numKHeads)
      return false;

    // Map each LoadScalar result (emitc.if or emitc.variable) to (bytePtrArg, dtypeArg).
    auto traceScalarLoad = [&](Value root, Value &ptrArg,
                               Value &dtArg) -> bool {
      ptrArg = dtArg = Value();
      SmallVector<Value, 32> wl = {root};
      llvm::DenseSet<Value> vis;
      while (!wl.empty()) {
        Value v = wl.pop_back_val();
        if (!v || !vis.insert(v).second)
          continue;
        if (isFuncArg(v)) {
          if (llvm::is_contained(bytePtrArgs, v))
            ptrArg = v;
          else if (v.getType().isInteger(32) && v != blockSize &&
                   v != numSlots && v != numQHeads && v != numKHeads &&
                   v != numVHeads)
            dtArg = v;
          continue;
        }
        Operation *d = v.getDefiningOp();
        if (!d)
          continue;
        if (auto br = dyn_cast<scf::IfOp>(d)) {
          wl.push_back(br.getCondition());
          unsigned rIdx = cast<OpResult>(v).getResultNumber();
          for (Region &reg : br->getRegions())
            if (!reg.empty()) {
              Operation *term = reg.front().getTerminator();
              if (rIdx < term->getNumOperands())
                wl.push_back(term->getOperand(rIdx));
            }
        } else if (isa<emitc::VariableOp>(d)) {
          for (Operation *u : v.getUsers()) {
            if (auto asg = dyn_cast<emitc::AssignOp>(u);
                asg && asg.getVar() == v) {
              wl.push_back(asg.getValue());
              if (auto pIf = asg->getParentOfType<emitc::IfOp>())
                wl.push_back(pIf->getOperand(0));
            }
          }
        } else if (d->getNumRegions() == 0 &&
                   !isa<emitc::CallOp, func::CallOp, npu::BlockIdOp>(d)) {
          for (Value o : d->getOperands())
            wl.push_back(o);
        }
      }
      return ptrArg && dtArg;
    };

    // Find log(vbs / refBs) -> refBsVal, hcMem/hcDtype, hbMem/hbDtype.
    fn.walk([&](Operation *c) {
      if (refBsVal || !MatrixStateRecurrence::isCallContaining(c, "log"))
        return;
      Operation *div = c->getOperand(0).getDefiningOp();
      if (div && isa<emitc::DivOp, arith::DivFOp>(div) &&
          isFuncArg(div->getOperand(1)) &&
          div->getOperand(1).getType().isF32())
        refBsVal = div->getOperand(1);
      for (Operation *u : c->getUsers()) {
        if (isa<emitc::MulOp, arith::MulFOp>(u)) {
          Value hcVal = (u->getOperand(0) == c->getResult(0))
                            ? u->getOperand(1)
                            : u->getOperand(0);
          traceScalarLoad(hcVal, hcMem, hcDtype);
          for (Operation *u2 : u->getUsers()) {
            if (isa<emitc::AddOp, arith::AddFOp>(u2)) {
              Value hbVal = (u2->getOperand(0) == u->getResult(0))
                                ? u2->getOperand(1)
                                : u2->getOperand(0);
              traceScalarLoad(hbVal, hbMem, hbDtype);
            }
          }
        }
      }
    });
    if (!refBsVal || !hcMem || !hcDtype || !hbMem || !hbDtype)
      return false;

    // Remaining bytePtrArg -> lsMem, remaining scalar f32 arg -> scaleVal,
    // remaining dtype i32 arg -> lsDtype.
    for (Value bp : bytePtrArgs)
      if (bp != hbMem && bp != hcMem)
        lsMem = bp;
    for (BlockArgument arg : fn.getArguments()) {
      if (arg.getType().isF32() && arg != refBsVal)
        scaleVal = arg;
      if (arg.getType().isInteger(32) && arg != blockSize && arg != numSlots &&
          arg != numQHeads && arg != numKHeads && arg != numVHeads &&
          arg != hbDtype && arg != hcDtype)
        lsDtype = arg;
    }
    return lsMem && lsDtype && scaleVal;
  }

  void emit(CppEmitter &e) const {
    auto &os = e.ostream();
    auto nm = [&](Value v) { return e.getOrCreateName(v); };
    const bool isF32 = elemTy.isF32();
    const bool isF16 = elemTy.isF16();
    const char *cType = isF32 ? "float" : (isF16 ? "__half" : "__bang_bfloat16");
    const char *nramType = isF32 ? "float" : (isF16 ? "half" : "__bang_bfloat16");
    const char *toF32 = isF16 ? "__bang_half2float" : "__bang_bfloat162float";
    const char *fromF32 = isF16 ? "__bang_float2half" : "__bang_float2bfloat16";

    os << "{\n";
    os.indent();
    os << "const int32_t _lm_bs = " << nm(blockSize) << ";\n"
       << "const bool _lm_fast = (_lm_bs > 0 && _lm_bs <= 32) &&\n"
       << "    (" << nm(qStrideK) << " == 1 && " << nm(kStrideK) << " == 1 && "
       << nm(vStrideV) << " == 1 && " << nm(stKStride) << " == 1 && "
       << nm(outStrideV) << " == 1) &&\n"
       << "    (" << nm(qStrideT) << " > 0 && " << nm(qStrideT)
       << " <= 0x1fffffff && " << nm(kStrideT) << " > 0 && " << nm(kStrideT)
       << " <= 0x1fffffff) &&\n"
       << "    (" << nm(vStrideT) << " > 0 && " << nm(vStrideT)
       << " <= 0x1fffffff && " << nm(stVStride) << " > 0 && " << nm(stVStride)
       << " <= 0x1fffffff) &&\n"
       << "    (" << nm(outStrideT) << " > 0 && " << nm(outStrideT)
       << " <= 0x1fffffff) &&\n"
       << "    (" << nm(numQHeads) << " > 0 && " << nm(numKHeads) << " > 0 && "
       << nm(numVHeads) << " > 0) &&\n"
       << "    ((" << nm(numVHeads) << " % " << nm(numQHeads) << ") == 0 && ("
       << nm(numVHeads) << " % " << nm(numKHeads) << ") == 0);\n"
       << "if (_lm_fast) {\n";
    os.indent();
    os << "const int32_t _lm_v0 = (int32_t)taskIdX * 64;\n"
       << "const int32_t _lm_rtiles = (_lm_bs + 15) / 16;\n"
       << "const int32_t _lm_req = (int32_t)taskIdY / _lm_rtiles;\n"
       << "const int32_t _lm_rtile = (int32_t)taskIdY % _lm_rtiles;\n"
       << "const int32_t _lm_vh = (int32_t)taskIdZ;\n"
       << "const int32_t _lm_r0 = _lm_rtile * 16;\n"
       << "int32_t _lm_nr = _lm_bs - _lm_r0; if (_lm_nr > 16) _lm_nr = 16;\n"
       << "const int64_t _lm_row_base = (int64_t)_lm_req * (int64_t)_lm_bs;\n"
       << "const int64_t _lm_slot = (int64_t)" << nm(indicesMem)
       << "[_lm_req];\n"
       << cType << " *_lm_hout = " << nm(outMem) << " + _lm_row_base * "
       << nm(outStrideT) << " + (int64_t)_lm_vh * " << nm(outStrideH) << ";\n"
       << "__nram__ float _lm_qf[16 * 128], _lm_kf[64 * 128], _lm_stf[64 * 128];\n"
       << "__nram__ float _lm_vf[64 * 64], _lm_vt[64 * 64];\n"
       << "__nram__ float _lm_hist[16 * 64], _lm_sc[16 * 64], _lm_w[16 * 64], _lm_loc[16 * 64];\n"
       << "__nram__ float _lm_norm[64], _lm_pk[64], _lm_t0[64];\n"
       << "__wram__ float _lm_wb[123392];\n";
    if (!isF32)
      os << "__nram__ " << nramType << " _lm_pkbuf[64 * 128];\n";
    os << "if (_lm_slot < 0 || _lm_slot >= (int64_t)" << nm(numSlots) << ") {\n"
       << "  __bang_write_value(_lm_loc, (uint32_t)(_lm_nr * 64), 0.0f);\n";
    if (isF32)
      os << "  if (_lm_nr == 1) __memcpy(_lm_hout + (int64_t)_lm_r0 * "
         << nm(outStrideT) << " + _lm_v0, _lm_loc, 64 * sizeof(float), NRAM2GDRAM);\n"
         << "  else __memcpy(_lm_hout + (int64_t)_lm_r0 * " << nm(outStrideT)
         << " + _lm_v0, _lm_loc, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)("
         << nm(outStrideT)
         << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_lm_nr - 1));\n";
    else
      os << "  " << fromF32
         << "(_lm_pkbuf, _lm_loc, (uint32_t)(_lm_nr * 64));\n"
         << "  if (_lm_nr == 1) __memcpy(_lm_hout + (int64_t)_lm_r0 * "
         << nm(outStrideT) << " + _lm_v0, _lm_pkbuf, 64 * sizeof(" << nramType
         << "), NRAM2GDRAM);\n"
         << "  else __memcpy(_lm_hout + (int64_t)_lm_r0 * " << nm(outStrideT)
         << " + _lm_v0, _lm_pkbuf, 64 * sizeof(" << nramType
         << "), NRAM2GDRAM, (uint32_t)(" << nm(outStrideT)
         << " * (int64_t)sizeof(" << nramType << ")), 64 * sizeof(" << nramType
         << "), (uint32_t)(_lm_nr - 1));\n";
    os << "  return;\n"
       << "}\n"
       << "int8_t _lm_val[32];\n"
       << "int32_t _lm_vcnt = 0;\n"
       << "for (int32_t _i = 0; _i < _lm_bs; ++_i) {\n"
       << "  _lm_val[_i] = " << nm(validMem) << "[_lm_row_base + _i];\n"
       << "  if (_lm_val[_i] != 0) ++_lm_vcnt;\n"
       << "}\n"
       << "const float _lm_vbs = (_lm_vcnt > 1) ? (float)_lm_vcnt : 1.0f;\n"
       << "auto _lm_ld_sc = [&](const int8_t *_p, int32_t _dt) -> float {\n"
       << "  if (_dt == 10) return reinterpret_cast<const float *>(_p)[_lm_vh];\n"
       << "  if (_dt == 8) return (float)reinterpret_cast<const __half *>(_p)[_lm_vh];\n"
       << "  return (float)reinterpret_cast<const __bang_bfloat16 *>(_p)[_lm_vh];\n"
       << "};\n"
       << "const float _lm_ls = _lm_ld_sc(" << nm(lsMem) << ", " << nm(lsDtype)
       << ");\n"
       << "const float _lm_hb = _lm_ld_sc(" << nm(hbMem) << ", " << nm(hbDtype)
       << ") + _lm_ld_sc(" << nm(hcMem) << ", " << nm(hcDtype)
       << ") * __cn_scalar_log_f32(_lm_vbs / " << nm(refBsVal) << ");\n"
       << "const int32_t _lm_qh = _lm_vh / (" << nm(numVHeads) << " / "
       << nm(numQHeads) << ");\n"
       << "const int32_t _lm_kh = _lm_vh / (" << nm(numVHeads) << " / "
       << nm(numKHeads) << ");\n"
       << "if (_lm_nr < 16) __bang_write_value(_lm_qf + _lm_nr * 128, (uint32_t)((16 - _lm_nr) * 128), 0.0f);\n"
       << "__bang_write_value(_lm_kf + _lm_bs * 128, (uint32_t)((64 - _lm_bs) * 128), 0.0f);\n"
       << "__bang_write_value(_lm_vf + _lm_bs * 64, (uint32_t)((64 - _lm_bs) * 64), 0.0f);\n"
       << "const " << cType << " *_lm_qp = " << nm(qMem)
       << " + (_lm_row_base + _lm_r0) * " << nm(qStrideT)
       << " + (int64_t)_lm_qh * " << nm(qStrideH) << ";\n"
       << "const " << cType << " *_lm_kp = " << nm(kMem) << " + _lm_row_base * "
       << nm(kStrideT) << " + (int64_t)_lm_kh * " << nm(kStrideH) << ";\n"
       << "const " << cType << " *_lm_vp = " << nm(vMem) << " + _lm_row_base * "
       << nm(vStrideT) << " + (int64_t)_lm_vh * " << nm(vStrideH)
       << " + _lm_v0;\n";
    if (isF32) {
      os << "if (_lm_nr == 1) __memcpy(_lm_qf, _lm_qp, 128 * sizeof(float), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_qf, _lm_qp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)("
         << nm(qStrideT)
         << " * (int64_t)sizeof(float)), (uint32_t)(_lm_nr - 1));\n"
         << "if (_lm_bs == 1) __memcpy(_lm_kf, _lm_kp, 128 * sizeof(float), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_kf, _lm_kp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)("
         << nm(kStrideT)
         << " * (int64_t)sizeof(float)), (uint32_t)(_lm_bs - 1));\n"
         << "if (_lm_bs == 1) __memcpy(_lm_vf, _lm_vp, 64 * sizeof(float), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_vf, _lm_vp, 64 * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)("
         << nm(vStrideT)
         << " * (int64_t)sizeof(float)), (uint32_t)(_lm_bs - 1));\n";
    } else {
      os << "if (_lm_nr == 1) __memcpy(_lm_pkbuf, _lm_qp, 128 * sizeof("
         << nramType << "), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_pkbuf, _lm_qp, 128 * sizeof(" << nramType
         << "), GDRAM2NRAM, 128 * sizeof(" << nramType << "), (int32_t)("
         << nm(qStrideT) << " * (int64_t)sizeof(" << nramType
         << ")), (uint32_t)(_lm_nr - 1));\n"
         << toF32 << "(_lm_qf, _lm_pkbuf, (uint32_t)(_lm_nr * 128));\n"
         << "if (_lm_bs == 1) __memcpy(_lm_pkbuf, _lm_kp, 128 * sizeof("
         << nramType << "), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_pkbuf, _lm_kp, 128 * sizeof(" << nramType
         << "), GDRAM2NRAM, 128 * sizeof(" << nramType << "), (int32_t)("
         << nm(kStrideT) << " * (int64_t)sizeof(" << nramType
         << ")), (uint32_t)(_lm_bs - 1));\n"
         << toF32 << "(_lm_kf, _lm_pkbuf, (uint32_t)(_lm_bs * 128));\n"
         << "if (_lm_bs == 1) __memcpy(_lm_pkbuf, _lm_vp, 64 * sizeof("
         << nramType << "), GDRAM2NRAM);\n"
         << "else __memcpy(_lm_pkbuf, _lm_vp, 64 * sizeof(" << nramType
         << "), GDRAM2NRAM, 64 * sizeof(" << nramType << "), (int32_t)("
         << nm(vStrideT) << " * (int64_t)sizeof(" << nramType
         << ")), (uint32_t)(_lm_bs - 1));\n"
         << toF32 << "(_lm_vf, _lm_pkbuf, (uint32_t)(_lm_bs * 64));\n";
    }
    os << "__bang_mul(_lm_stf, _lm_qf, _lm_qf, (uint32_t)(_lm_nr * 128));\n"
       << "#if __BANG_ARCH__ >= 613\n"
       << "__bang_sum(_lm_norm, _lm_stf, (uint32_t)_lm_nr, 128);\n"
       << "#else\n"
       << "for (int32_t _r = 0; _r < _lm_nr; ++_r) _lm_norm[_r] = __bang_sum(_lm_stf + _r * 128, 128);\n"
       << "#endif\n"
       << "for (int32_t _r = 0; _r < _lm_nr; ++_r) {\n"
       << "  const float _nq = __cn_scalar_rsqrt_f32(_lm_norm[_r] + 1.0e-6f);\n"
       << "  __bang_mul_scalar(_lm_qf + _r * 128, _lm_qf + _r * 128, _nq, 128);\n"
       << "}\n"
       << "__bang_mul(_lm_stf, _lm_kf, _lm_kf, (uint32_t)(_lm_bs * 128));\n"
       << "#if __BANG_ARCH__ >= 613\n"
       << "__bang_sum(_lm_norm, _lm_stf, (uint32_t)_lm_bs, 128);\n"
       << "#else\n"
       << "for (int32_t _r = 0; _r < _lm_bs; ++_r) _lm_norm[_r] = __bang_sum(_lm_stf + _r * 128, 128);\n"
       << "#endif\n"
       << "for (int32_t _r = 0; _r < _lm_bs; ++_r) {\n"
       << "  const float _nk = __cn_scalar_rsqrt_f32(_lm_norm[_r] + 1.0e-6f);\n"
       << "  __bang_mul_scalar(_lm_kf + _r * 128, _lm_kf + _r * 128, _nk, 128);\n"
       << "}\n"
       << "const float *_lm_stp = " << nm(stateMem) << " + _lm_slot * "
       << nm(stSlotStride) << " + (int64_t)_lm_vh * " << nm(stHStride)
       << " + (int64_t)_lm_v0 * " << nm(stVStride) << ";\n"
       << "if (" << nm(stVStride)
       << " == 128) __memcpy(_lm_stf, _lm_stp, 64 * 128 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_lm_stf, _lm_stp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)("
       << nm(stVStride) << " * (int64_t)sizeof(float)), 63);\n";
    if (!isF32) {
      os << fromF32 << "(_lm_pkbuf, _lm_qf, (uint32_t)(_lm_nr * 128));\n"
         << toF32 << "(_lm_qf, _lm_pkbuf, (uint32_t)(_lm_nr * 128));\n"
         << fromF32 << "(_lm_pkbuf, _lm_kf, (uint32_t)(_lm_bs * 128));\n"
         << toF32 << "(_lm_kf, _lm_pkbuf, (uint32_t)(_lm_bs * 128));\n"
         << fromF32 << "(_lm_pkbuf, _lm_stf, 64 * 128);\n"
         << toF32 << "(_lm_stf, _lm_pkbuf, 64 * 128);\n";
    }
    os << "__bang_reshape_filter(_lm_wb, _lm_stf, 64, 1, 1, 128, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_lm_hist, _lm_qf, _lm_wb, 16, 128, 64);\n"
       << "__bang_reshape_filter(_lm_wb, _lm_kf, 64, 1, 1, 128, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_lm_sc, _lm_qf, _lm_wb, 16, 128, 64);\n"
       << "float _lm_gain[16];\n"
       << "__bang_write_value(_lm_w, 16 * 64, 0.0f);\n"
       << "__bang_mul_scalar(_lm_sc, _lm_sc, _lm_ls, (uint32_t)(_lm_nr * 64));\n"
       << "for (int32_t _r = 0; _r < _lm_nr; ++_r) {\n";
    os.indent();
    os << "float *_sr = _lm_sc + _r * 64;\n"
       << "float *_wr = _lm_w + _r * 64;\n"
       << "for (int32_t _j = 0; _j < _lm_bs; ++_j) if (_lm_val[_j] == 0) _sr[_j] = -3.4e38f;\n"
       << "for (int32_t _j = _lm_bs; _j < 64; ++_j) _sr[_j] = -3.4e38f;\n"
       << "__bang_argmax(_lm_pk, _sr, 64);\n"
       << "const float _rmax = (_lm_pk[0] > _lm_hb) ? _lm_pk[0] : _lm_hb;\n"
       << "const float _eh = __cn_scalar_exp_f32(_lm_hb - _rmax);\n"
       << "__bang_sub_scalar(_sr, _sr, _rmax, 64);\n"
       << "__bang_maximum_scalar(_sr, _sr, -80.0f, 64);\n"
       << "__bang_active_exp_less_0(_wr, _sr, 64);\n"
       << "for (int32_t _j = 0; _j < _lm_bs; ++_j) if (_lm_val[_j] == 0) _wr[_j] = 0.0f;\n"
       << "for (int32_t _j = _lm_bs; _j < 64; ++_j) _wr[_j] = 0.0f;\n"
       << "const float _den = __bang_sum(_wr, 64) + _eh;\n"
       << "const float _invd = 1.0f / _den;\n"
       << "__bang_mul_scalar(_wr, _wr, _invd, 64);\n"
       << "_lm_gain[_r] = " << nm(scaleVal) << " * (_eh * _invd);\n";
    os.unindent() << "}\n";
    if (!isF32) {
      os << fromF32 << "(_lm_pkbuf, _lm_w, (uint32_t)(_lm_nr * 64));\n"
         << toF32 << "(_lm_w, _lm_pkbuf, (uint32_t)(_lm_nr * 64));\n";
    }
    os << "__bang_transpose(_lm_vt, _lm_vf, 64, 64);\n"
       << "__bang_reshape_filter(_lm_wb, _lm_vt, 64, 1, 1, 64, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_lm_loc, _lm_w, _lm_wb, 16, 64, 64);\n"
       << "for (int32_t _r = 0; _r < _lm_nr; ++_r) {\n"
       << "  float *_or = _lm_loc + _r * 64;\n"
       << "  if (_lm_val[_lm_r0 + _r] == 0) {\n"
       << "    __bang_write_value(_or, 64, 0.0f);\n"
       << "  } else {\n"
       << "    __bang_mul_scalar(_lm_t0, _lm_hist + _r * 64, _lm_gain[_r], 64);\n"
       << "    __bang_add(_or, _or, _lm_t0, 64);\n"
       << "  }\n"
       << "}\n";
    if (isF32)
      os << "if (_lm_nr == 1) __memcpy(_lm_hout + (int64_t)_lm_r0 * "
         << nm(outStrideT)
         << " + _lm_v0, _lm_loc, 64 * sizeof(float), NRAM2GDRAM);\n"
         << "else __memcpy(_lm_hout + (int64_t)_lm_r0 * " << nm(outStrideT)
         << " + _lm_v0, _lm_loc, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)("
         << nm(outStrideT)
         << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_lm_nr - 1));\n";
    else
      os << fromF32 << "(_lm_pkbuf, _lm_loc, (uint32_t)(_lm_nr * 64));\n"
         << "if (_lm_nr == 1) __memcpy(_lm_hout + (int64_t)_lm_r0 * "
         << nm(outStrideT) << " + _lm_v0, _lm_pkbuf, 64 * sizeof(" << nramType
         << "), NRAM2GDRAM);\n"
         << "else __memcpy(_lm_hout + (int64_t)_lm_r0 * " << nm(outStrideT)
         << " + _lm_v0, _lm_pkbuf, 64 * sizeof(" << nramType
         << "), NRAM2GDRAM, (uint32_t)(" << nm(outStrideT)
         << " * (int64_t)sizeof(" << nramType << ")), 64 * sizeof(" << nramType
         << "), (uint32_t)(_lm_nr - 1));\n";
    os << "return;\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
  }
};

// CUDA threads lowered to a constant-trip loop with a tail guard. For
// independent lanes, stage unit-stride operands once per block, leaving
// gathers and scalar arithmetic in the original IR. Inputs may alias outputs
// at the same index, but must have no cross-lane dependences.
struct GuardedTile {
  Value base, limit, index;
  emitc::IfOp guard;
  int64_t width;
  SmallVector<Value> reads, writes;
  memref::LoadOp copy, broadcast;
  Value divisor;
  bool shift = false;

  // Recognize grouped reads at floor(index / groupSize). Affine lowering
  // expands floor division to select(x < 0, -1-q, q), with
  // q = (x < 0 ? -1-x : x) / groupSize. Block offsets are nonnegative.
  void matchBroadcast(memref::LoadOp read, scf::ForOp loop) {
    Value pos = strip(read.getIndices()[0]);
    if (!read.getType().isInteger(8) || broadcast)
      return;
    if (auto shr = pos.getDefiningOp<arith::ShRSIOp>()) {
      if (shr.getLhs() != index || !loop.isDefinedOutsideOfLoop(shr.getRhs()))
        return;
      divisor = shr.getRhs();
      shift = true;
    } else {
      auto sel = pos.getDefiningOp<arith::SelectOp>();
      if (!sel)
        return;
      auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      auto div = sel.getFalseValue().getDefiningOp<arith::DivSIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
          strip(cmp.getLhs()) != index || !matchPattern(cmp.getRhs(),m_Zero()) ||
          !div || !loop.isDefinedOutsideOfLoop(div.getRhs()))
        return;
      auto arg = div.getLhs().getDefiningOp<arith::SelectOp>();
      if (!arg || arg.getCondition() != sel.getCondition() ||
          strip(arg.getFalseValue()) != index)
        return;
      divisor = div.getRhs();
    }
    broadcast = read;
  }


  static Value strip(Value v) {
    while (Operation *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, emitc::CastOp, UnrealizedConversionCastOp>(
              op) ||
          op->getNumOperands() != 1)
        break;
      v = op->getOperand(0);
    }
    return v;
  }

  bool match(scf::ForOp loop) {
    APInt n;
    if (loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&n)) ||
        (width = n.getSExtValue()) < 2 || width > 1024)
      return false;
    for (auto &op : loop.getBody()->without_terminator()) {
      if (guard)
        return false;
      if (auto branch = dyn_cast<emitc::IfOp>(op))
        guard = branch;
      else if (!isa<arith::IndexCastOp, emitc::CastOp, arith::AddIOp,
                    arith::CmpIOp>(op))
        return false;
    }
    if (!guard || !guard.getElseRegion().empty())
      return false;
    auto cmp = guard->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
        !loop.isDefinedOutsideOfLoop(cmp.getRhs()))
      return false;
    limit = cmp.getRhs();
    index = cmp.getLhs();
    auto add = index.getDefiningOp<arith::AddIOp>();
    if (!add || !index.getType().isInteger(64) ||
        strip(add.getRhs()) != loop.getInductionVar() ||
        !loop.isDefinedOutsideOfLoop(add.getLhs()))
      return false;
    base = add.getLhs();

    for (auto &op : guard.getThenRegion().front().without_terminator()) {
      if (auto read = dyn_cast<memref::LoadOp>(op)) {
        if (read.getIndices().size() != 1 ||
            !loop.isDefinedOutsideOfLoop(read.getMemref()))
          return matchCopy(loop);
        if (strip(read.getIndices()[0]) == index)
          reads.push_back(read.getMemref());
        else
          matchBroadcast(read,loop);
      } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
        if (write.getIndices().size() != 1 ||
            strip(write.getIndices()[0]) != index ||
            !loop.isDefinedOutsideOfLoop(write.getMemRef()))
          return false;
        writes.push_back(write.getMemRef());
      } else if (isa<arith::AddIOp, emitc::IfOp, emitc::VariableOp>(op))
        return matchCopy(loop);
      else if (!isa<arith::IndexCastOp, emitc::CastOp, arith::CmpIOp,
                    arith::OrIOp, arith::SelectOp, arith::ShRSIOp,
                    arith::ExtFOp, arith::TruncFOp,
                    arith::DivUIOp, arith::DivSIOp, arith::SubIOp>(op))
        return false;
    }
    for (auto read : guard.getThenRegion().getOps<memref::LoadOp>())
      if (strip(read.getIndices()[0]) != index &&
          (llvm::is_contained(reads, read.getMemref()) ||
           llvm::is_contained(writes, read.getMemref())))
        return false;
    if (reads.empty() || writes.empty() || reads.size() + writes.size() > 8)
      return false;
    for (Value v : llvm::concat<Value>(reads, writes)) {
      auto type = cast<MemRefType>(v.getType());
      if (!type.getLayout().isIdentity() ||
          !type.getElementType().isIntOrFloat() ||
          type.getElementTypeBitWidth() > 64)
        return false;
    }
    return true;
  }

  // A uniform predicate selects one of two contiguous source pointers.
  // Both arms must advance by exactly the same lane offset as all stores.
  bool matchCopy(scf::ForOp loop) {
    Value offset, ptr, predicate;
    unsigned stores = 0, arms = 0;
    for (Operation &op : guard.getThenRegion().front().without_terminator()) {
      if (auto add = dyn_cast<arith::AddIOp>(op)) {
        if (offset || add.getRhs() != index ||
            !loop.isDefinedOutsideOfLoop(add.getLhs()))
          return false;
        offset = add;
      } else if (auto read = dyn_cast<memref::LoadOp>(op)) {
        if (read.getIndices().size() != 1)
          return false;
        if (read.getMemref() == ptr) {
          if (copy || arms != 2 ||
              !matchPattern(read.getIndices()[0], m_Zero()))
            return false;
          copy = read;
        } else if (!loop.isDefinedOutsideOfLoop(read.getIndices()[0]) ||
                   !loop.isDefinedOutsideOfLoop(read.getMemref()))
          return false;
      } else if (auto var = dyn_cast<emitc::VariableOp>(op)) {
        if (ptr || !isa<MemRefType>(var.getType()))
          return false;
        ptr = var;
      } else if (auto branch = dyn_cast<emitc::IfOp>(op)) {
        if (copy) {
          if (branch->getOperand(0) != predicate ||
              !branch.getElseRegion().empty())
            return false;
          continue;
        }
        if (predicate || !ptr || !offset || branch.getElseRegion().empty())
          return false;
        predicate = branch->getOperand(0);
        auto cmp = predicate.getDefiningOp<arith::CmpIOp>();
        if (!cmp)
          return false;
        for (Value val : cmp->getOperands())
          if (!loop.isDefinedOutsideOfLoop(strip(val)) &&
              !strip(val).getDefiningOp<memref::LoadOp>())
            return false;
        for (Region &r : branch->getRegions()) {
          auto assign = dyn_cast_if_present<emitc::AssignOp>(
              r.front().getTerminator()->getPrevNode());
          if (!assign || assign.getVar() != ptr)
            return false;
          auto gep = strip(assign.getValue()).getDefiningOp<LLVM::GEPOp>();
          if (!gep || gep->getNumOperands() != 2 ||
              gep.getRawConstantIndices().size() != 1 ||
              !loop.isDefinedOutsideOfLoop(gep.getBase()) ||
              gep.getElemType() !=
                  cast<MemRefType>(ptr.getType()).getElementType() ||
              strip(gep->getOperand(1)) != offset)
            return false;
          ++arms;
        }
      } else if (!isa<emitc::CastOp, arith::IndexCastOp, arith::CmpIOp,
                      memref::StoreOp>(op))
        return false;
    }
    if (!copy || !isa<FloatType>(copy.getType()))
      return false;
    auto valid = guard.walk([&](Operation *op) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        if (store.getValue() != copy || store.getIndices().size() != 1 ||
            strip(store.getIndices()[0]) != offset ||
            !loop.isDefinedOutsideOfLoop(store.getMemRef()) ||
            !store.getMemRefType().getLayout().isIdentity())
          return WalkResult::interrupt();
        ++stores;
      } else if (op->getBlock() != &guard.getThenRegion().front() &&
                 op != guard &&
                 !isa<emitc::AssignOp, emitc::YieldOp, arith::IndexCastOp,
                      UnrealizedConversionCastOp, LLVM::GEPOp>(op))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return !valid.wasInterrupted() && stores &&
           llvm::range_size(copy->getUsers()) == stores;
  }

  // Lower a disjunction of integer comparisons to a byte mask. All operands
  // were staged before the first store, so an accompanying snapshot can read
  // the old tile even when the destination is one of the compared arrays.
  bool emitMask(CppEmitter &e, scf::ForOp loop) {
    if (broadcast || width % 64 || reads.size() != 2 || writes.size() != 2 ||
        writes[0] == writes[1])
      return false;
    Block &body = guard.getThenRegion().front();
    auto stores = body.getOps<memref::StoreOp>();
    auto mask = *stores.begin(), snapshot = *std::next(stores.begin());
    auto src = snapshot.getValue().getDefiningOp<memref::LoadOp>();
    auto byte = mask.getValue().getDefiningOp<emitc::CastOp>();
    if (!src || src->getBlock() != &body || !byte ||
        !mask.getValue().getType().isInteger(8) ||
        !byte->getOperand(0).getType().isInteger(1))
      return false;
    auto pair = byte->getOperand(0).getDefiningOp<arith::OrIOp>();
    if (!pair)
      return false;
    auto first = pair.getLhs().getDefiningOp<arith::OrIOp>();
    if (!first || !loop.isDefinedOutsideOfLoop(first.getLhs()))
      return false;
    auto a = first.getRhs().getDefiningOp<arith::CmpIOp>();
    auto b = pair.getRhs().getDefiningOp<arith::CmpIOp>();
    if (!a || !b || a.getLhs().getType() != b.getLhs().getType())
      return false;
    Type ty = a.getLhs().getType();
    if (!ty.isInteger(32) && !ty.isInteger(64))
      return false;
    for (auto cmp : {a, b}) {
      auto read = cmp.getLhs().getDefiningOp<memref::LoadOp>();
      if (cmp.getPredicate() != arith::CmpIPredicate::eq || !read ||
          read->getBlock() != &body || !read->isBeforeInBlock(mask) ||
          !loop.isDefinedOutsideOfLoop(cmp.getRhs()))
        return false;
    }
    if (!src->isBeforeInBlock(mask) ||
        llvm::any_of(body.without_terminator(), [&](Operation &op) {
          return &op != mask && &op != snapshot && &op != byte && &op != pair &&
                 &op != first && &op != a && &op != b &&
                 !isa<memref::LoadOp>(op);
        }))
      return false;
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto input = [&](arith::CmpIOp c) {
      return name(c.getLhs().getDefiningOp<memref::LoadOp>().getMemref());
    };
    auto dst = name(mask.getMemRef());
    os << "(void)tileBase;\nif (" << name(first.getLhs()) << ") {\n";
    os.indent() << "__bang_write_value(tile_" << dst << ", " << width
                << ", (int8_t)1);\n";
    os.unindent() << "} else {\n";
    os.indent() << "__nram__ " << (ty.isInteger(32) ? "int32_t" : "int64_t")
                << " left[" << width << "], right[" << width << "];\n"
                << "__bang_eq_scalar(left, tile_" << input(a) << ", "
                << name(a.getRhs()) << ", " << width << ");\n"
                << "__bang_eq_scalar(right, tile_" << input(b) << ", "
                << name(b.getRhs()) << ", " << width << ");\n"
                << "__bang_bor(left, left, right, " << width << ");\n"
                << "__memcpy(tile_" << dst
                << ", left, 1, NRAM2NRAM, 1, sizeof(left[0]), lanes - 1);\n";
    os.unindent() << "}\n";
    if (snapshot.getMemRef() != src.getMemref())
      os << "__memcpy(tile_" << name(snapshot.getMemRef()) << ", tile_"
         << name(src.getMemref()) << ", lanes * sizeof(*"
         << name(src.getMemref()) << "), NRAM2NRAM);\n";
    return true;
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp loop) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    os << "if (" << name(base) << " < " << name(limit) << ") {\n";
    os.indent();
    os << "(void)" << name(loop.getLowerBound()) << "; (void)"
       << name(loop.getStep()) << "; (void)" << name(loop.getUpperBound())
       << ";\n";
    os << "size_t remain = " << name(limit) << " - " << name(base)
       << ";\nsize_t lanes = remain < " << width << " ? remain : " << width
       << ";\n";
    if (copy) {
      e.createValueName(loop.getInductionVar(), "0");
      e.tileCopy = copy;
      for (Operation &op : loop.getBody()->without_terminator())
        if (failed(e.emitOperation(op, true)))
          return failure();
      e.tileCopy = nullptr;
    } else {
      os << "size_t tileBase = " << name(base) << ";\n";
      for (Value v : llvm::concat<Value>(reads, writes)) {
        if (!e.tileBuffers.insert(v).second)
          continue;
        os << "__nram__ ";
        if (failed(e.emitType(loop.getLoc(),
                              cast<MemRefType>(v.getType()).getElementType())))
          return failure();
        os << " tile_" << name(v) << "[" << width << "];\n";
      }
      for (Value v : reads)
        os << "__memcpy(tile_" << name(v) << ", " << name(v) << " + "
           << name(base) << ", lanes * sizeof(*" << name(v)
           << "), GDRAM2NRAM);\n";
      if (broadcast) {
        StringRef op = shift ? " >> " : " / ";
        os << "__nram__ int8_t broadcast[" << width << "];\n"
           << "size_t firstGroup = tileBase" << op << name(divisor) << ";\n"
           << "size_t lastGroup = (tileBase + lanes - 1)" << op << name(divisor) << ";\n"
           << "__memcpy(broadcast, " << name(broadcast.getMemref())
           << " + firstGroup, lastGroup - firstGroup + 1, GDRAM2NRAM);\n";
        e.broadcastRead = broadcast;
      }
      // Replace an isolated widening/narrowing map by one vector conversion.
      // The padded tail stays within the NRAM buffers and is never stored.
      StringRef convert, widen;
      if (width % 64 == 0 && reads.size() == 1 && writes.size() == 1 &&
          !broadcast) {
        auto &body = guard.getThenRegion().front();
        auto store = dyn_cast<memref::StoreOp>(body.getTerminator()->getPrevNode());
        auto *cast = store ? store.getValue().getDefiningOp() : nullptr;
        if (cast && isa<arith::ExtFOp, arith::TruncFOp>(cast) &&
            cast->getBlock() == &body) {
          Value source = cast->getOperand(0);
          auto ext = source.getDefiningOp<arith::ExtFOp>();
          if (ext && ext->getBlock() == &body && source.getType().isF32())
            source = ext.getIn();
          auto load = source.getDefiningOp<memref::LoadOp>();
          if (load && load->getBlock() == &body) {
            auto in = load.getType(), out = store.getValue().getType();
            if (in.isF32() && out.isF16()) convert = "__bang_float2half";
            if (in.isF32() && out.isBF16()) convert = "__bang_float2bfloat16";
            if (ext && in.isF16() && out.isBF16()) {
              widen = "__bang_half2float";
              convert = "__bang_float2bfloat16";
            }
            if (ext && in.isBF16() && out.isF16()) {
              widen = "__bang_bfloat162float";
              convert = "__bang_float2half";
            }
            if (in.isF16() && out.isF32()) convert = "__bang_half2float";
            if (in.isBF16() && out.isF32()) convert = "__bang_bfloat162float";
          }
        }
      }
      if (!convert.empty()) {
        os << "(void)tileBase;\nsize_t padded = (lanes + 63) / 64 * 64;\n";
        if (!widen.empty()) {
          os << "__nram__ float expanded[" << width << "];\n"
             << widen << "(expanded, "
             << (widen == "__bang_half2float" ? "(half*)" : "")
             << "tile_" << name(reads.front()) << ", padded);\n";
        }
        os << convert << "("
           << (convert == "__bang_float2half" ? "(half*)" : "")
           << "tile_" << name(writes.front()) << ", ";
        if (widen.empty())
          os << (convert == "__bang_half2float" ? "(half*)" : "")
             << "tile_" << name(reads.front());
        else
          os << "expanded";
        os << ", padded);\n";
      } else if (!emitMask(e, loop)) {
        e.createValueName(loop.getInductionVar(), "lane");
        os << "for (size_t lane=0; lane<lanes; ++lane) {\n";
        os.indent();
        for (Operation &op : loop.getBody()->without_terminator())
          if (failed(e.emitOperation(op, true)))
            return failure();
        os.unindent() << "}\n";
      }
      for (Value v : writes)
        os << "__memcpy(" << name(v) << " + " << name(base) << ", tile_"
           << name(v) << ", lanes * sizeof(*" << name(v) << "), NRAM2GDRAM);\n";
      e.tileBuffers.clear();
      e.broadcastRead = nullptr;
    }
    os.unindent() << "}\n";
    return success();
  }
};

// A grid-stride byte map selects a pointer on either side of a split.
// Version only the unit-stride, zero-origin case. The original loop still
// handles other launch geometries. As with GuardedTile, lanes are independent.
struct SplitCopy {
  Value src[2], dst, split, stride, start;

  static Value strip(Value v) {
    while (auto *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, UnrealizedConversionCastOp>(op) ||
          op->getNumOperands() != 1)
        break;
      v = op->getOperand(0);
    }
    return v;
  }

  bool match(scf::ForOp loop) {
    if (loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return false;
    auto outside = [&](Value v) { return loop.isDefinedOutsideOfLoop(v); };
    auto buffer = [&](Value v) {
      auto t = dyn_cast<MemRefType>(v.getType());
      return t && outside(v) && t.getRank() == 1 &&
             t.getElementType().isInteger(8) && t.getLayout().isIdentity();
    };
    emitc::IfOp branch;
    memref::StoreOp store;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto b = dyn_cast<emitc::IfOp>(op)) {
        if (branch || b.getElseRegion().empty())
          return false;
        branch = b;
      } else if (auto s = dyn_cast<memref::StoreOp>(op)) {
        if (store || !buffer(s.getMemRef()))
          return false;
        store = s;
      } else if (!isa<arith::AddIOp, arith::MulIOp, arith::IndexCastOp,
                      UnrealizedConversionCastOp, arith::CmpIOp,
                      emitc::VariableOp, memref::LoadOp>(op))
        return false;
    }
    if (!branch || !store)
      return false;
    auto read = store.getValue().getDefiningOp<memref::LoadOp>();
    auto cmp = branch->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!read || read->getBlock() != loop.getBody() ||
        !branch->isBeforeInBlock(read) || read.getIndices().size() != 1 ||
        !matchPattern(read.getIndices()[0], m_Zero()) ||
        !read.getMemref().getDefiningOp<emitc::VariableOp>() || !cmp ||
        cmp.getPredicate() != arith::CmpIPredicate::ult ||
        !cmp.getLhs().getType().isInteger(64) || !outside(cmp.getRhs()))
      return false;
    dst = store.getMemRef();
    split = cmp.getRhs();
    auto pos = strip(cmp.getLhs()).getDefiningOp<arith::AddIOp>();
    auto target = store.getIndices()[0].getDefiningOp<arith::AddIOp>();
    if (!pos || !target || !outside(pos.getLhs()) ||
        target.getLhs() != pos.getRhs() || target.getRhs() != pos.getLhs())
      return false;
    auto mul = pos.getRhs().getDefiningOp<arith::MulIOp>();
    if (!mul || mul.getLhs() != loop.getInductionVar() ||
        !outside(mul.getRhs()))
      return false;
    start = pos.getLhs();
    stride = mul.getRhs();
    for (unsigned i = 0; i < 2; ++i) {
      for (Operation &op : branch->getRegion(i).front().without_terminator()) {
        if (isa<arith::IndexCastOp, UnrealizedConversionCastOp, LLVM::GEPOp,
                arith::SubIOp>(op))
          continue;
        auto assign = dyn_cast<emitc::AssignOp>(op);
        if (!assign || src[i] || assign.getVar() != read.getMemref())
          return false;
        auto gep = strip(assign.getValue()).getDefiningOp<LLVM::GEPOp>();
        if (!gep || !gep.getElemType() || !gep.getElemType()->isInteger(8) ||
            gep->getNumOperands() != 2 || gep.getRawConstantIndices().size() != 1)
          return false;
        src[i] = strip(gep.getBase());
        if (!buffer(src[i]))
          return false;
        Value offset = strip(gep->getOperand(1));
        if (i) {
          auto sub = offset.getDefiningOp<arith::SubIOp>();
          if (!sub || sub.getRhs() != split)
            return false;
          offset = strip(sub.getLhs());
        }
        if (offset != pos.getResult())
          return false;
      }
      if (!src[i])
        return false;
    }
    return true;
  }

  void emit(CppEmitter &e, scf::ForOp loop) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    os << "if (" << name(start) << " == 0 && " << name(stride) << " == 1) {\n";
    os.indent();
    os << "__nram__ int8_t tile[8192];\n"
       << "size_t total = " << name(loop.getUpperBound()) << ";\n"
       << "size_t cut = (size_t)" << name(split) << " < total ? (size_t)"
       << name(split) << " : total;\n";
    for (unsigned i = 0; i < 2; ++i) {
      os << "for (size_t off = 0, left = " << (i ? "total - cut" : "cut")
         << "; left;) {\n";
      os.indent();
      os << "size_t n = left < sizeof(tile) ? left : sizeof(tile);\n"
         << "__memcpy(tile, " << name(src[i]) << " + off, n, GDRAM2NRAM);\n"
         << "__memcpy(" << name(dst) << (i ? " + cut" : "")
         << " + off, tile, n, NRAM2GDRAM);\n"
         << "off += n; left -= n;\n";
      os.unindent() << "}\n";
    }
    os.unindent() << "} else {\n";
    os.indent();
  }
};
} // namespace

// A rectangular copy maps a linear grid-stride index to two offsets and
// selects the source or a uniform fill. Peel the innermost axis only if
// both strides are one. Decode the outer axes once per row.
struct RectangularCopy {
  scf::WhileOp decode;
  Value src, dst, fill, count, start, step, extent, length, left, inStride,
      outStride;
  static Value array(Value v, Value axis) {
    auto load = v.getDefiningOp<LLVM::LoadOp>();
    if (!load || load.getVolatile_() || !v.getType().isInteger(64))
      return {};
    auto gep = load->getOperand(0).getDefiningOp<LLVM::GEPOp>();
    if (!gep || gep->getNumOperands() != 2 || gep->getOperand(1) != axis ||
        gep.getRawConstantIndices().size() != 1 || !gep.getElemType() ||
        !gep.getElemType()->isInteger(64))
      return {};
    return gep.getBase();
  }
  static Value assigned(Region &r, Value var) {
    if (!llvm::hasSingleElement(r))
      return {};
    auto a = dyn_cast_or_null<emitc::AssignOp>(r.front().back().getPrevNode());
    return a && a.getVar() == var ? a.getValue() : Value();
  }
  bool match(scf::ForOp loop) {
    auto &body = *loop.getBody();
    if (loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()) ||
        body.getOperations().size() != 11)
      return false;
    auto store = dyn_cast<memref::StoreOp>(body.back().getPrevNode());
    if (!store || store.getIndices().size() != 1)
      return false;
    auto read = store.getValue().getDefiningOp<memref::LoadOp>();
    if (!read || read.getIndices().size() != 1 ||
        !matchPattern(read.getIndices()[0], m_Zero()))
      return false;
    auto choose = dyn_cast_or_null<emitc::IfOp>(read->getPrevNode());
    if (!choose || !read.getMemref().getDefiningOp<emitc::VariableOp>())
      return false;
    auto valid = choose->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!valid || valid.getPredicate() != arith::CmpIPredicate::ne ||
        !matchPattern(valid.getRhs(), m_Zero()))
      return false;
    decode = valid.getLhs().getDefiningOp<scf::WhileOp>();
    if (!decode || decode->getBlock() != &body || decode.getNumResults() != 5 ||
        decode.getNumOperands() != 5 || valid.getLhs() != decode.getResult(0) ||
        SplitCopy::strip(store.getIndices()[0]) != decode.getResult(1) ||
        !matchPattern(decode.getOperand(1), m_One()) ||
        !matchPattern(decode.getOperand(2), m_Zero()) ||
        !matchPattern(decode.getOperand(3), m_Zero()))
      return false;
    auto ptr = assigned(choose.getThenRegion(), read.getMemref());
    fill = assigned(choose.getElseRegion(), read.getMemref());
    if (!ptr || !fill || !loop.isDefinedOutsideOfLoop(fill))
      return false;
    auto gep = SplitCopy::strip(ptr).getDefiningOp<LLVM::GEPOp>();
    if (!gep || gep->getNumOperands() != 2 ||
        gep.getRawConstantIndices().size() != 1 ||
        SplitCopy::strip(gep->getOperand(1)) != decode.getResult(2))
      return false;
    src = SplitCopy::strip(gep.getBase());
    dst = store.getMemRef();
    Type t = read.getType();
    if (!t.isF32() && !t.isF16() && !t.isBF16())
      return false;
    for (auto v : {src, dst, fill}) {
      auto ty = dyn_cast<MemRefType>(v.getType());
      if (!ty || ty.getRank() != 1 || ty.getElementType() != t ||
          !ty.getLayout().isIdentity() || !loop.isDefinedOutsideOfLoop(v))
        return false;
    }
    auto pos =
        SplitCopy::strip(decode.getOperand(4)).getDefiningOp<arith::AddIOp>();
    if (!pos)
      return false;
    auto mul = pos.getRhs().getDefiningOp<arith::MulIOp>();
    if (!mul || mul.getLhs() != loop.getInductionVar())
      return false;
    start = pos.getLhs();
    step = mul.getRhs();
    auto div = loop.getUpperBound().getDefiningOp<arith::DivUIOp>();
    if (!div || div.getRhs() != step)
      return false;
    auto sum = div.getLhs().getDefiningOp<arith::AddIOp>();
    if (!sum)
      return false;
    auto extra = sum.getLhs().getDefiningOp<arith::SubIOp>();
    auto diff = sum.getRhs().getDefiningOp<arith::SubIOp>();
    if (!extra || !diff || extra.getLhs() != step ||
        !matchPattern(extra.getRhs(), m_One()) || diff.getRhs() != start)
      return false;
    count = diff.getLhs();
    auto &before = decode.getBefore().front();
    auto cond = cast<scf::ConditionOp>(before.back());
    auto guard = dyn_cast<emitc::IfOp>(before.back().getPrevNode());
    auto test = cond.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!test || test.getLhs() != before.getArgument(0) ||
        !matchPattern(test.getRhs(), m_Zero()) ||
        test.getPredicate() != arith::CmpIPredicate::sgt || !guard ||
        guard->getOperand(0) != test ||
        !decode.getOperand(0).getType().isInteger(64) ||
        !loop.isDefinedOutsideOfLoop(decode.getOperand(0)))
      return false;
    auto &yes = guard.getThenRegion().front();
    auto *last = yes.back().getPrevNode();
    Value updates[4];
    for (int i = 3; i >= 0; --i) {
      auto a = dyn_cast_or_null<emitc::AssignOp>(last);
      if (!a || a.getVar() != cond.getArgs()[i])
        return false;
      updates[i] = a.getValue();
      last = last->getPrevNode();
    }
    auto q = updates[3].getDefiningOp<arith::DivUIOp>();
    auto out = updates[1].getDefiningOp<arith::AddIOp>();
    auto keep = updates[0].getDefiningOp<arith::SelectOp>();
    auto skip = dyn_cast_or_null<emitc::IfOp>(last);
    if (!q || !q->hasAttr("cvmcc.index_div") ||
        q.getLhs() != before.getArgument(4) || !out ||
        out.getLhs() != before.getArgument(2) || !keep || !skip ||
        !matchPattern(keep.getTrueValue(), m_Zero()) ||
        keep.getFalseValue() != before.getArgument(1) ||
        skip->getOperand(0) != keep.getCondition() ||
        assigned(skip.getThenRegion(), updates[2]) != before.getArgument(3))
      return false;
    auto input = assigned(skip.getElseRegion(), updates[2]);
    if (!input)
      return false;
    auto in = input.getDefiningOp<arith::AddIOp>();
    if (!in || in.getLhs() != before.getArgument(3))
      return false;
    auto om = out.getRhs().getDefiningOp<arith::MulIOp>();
    auto im = in.getRhs().getDefiningOp<arith::MulIOp>();
    if (!im || !om)
      return false;
    auto coord = om.getLhs().getDefiningOp<arith::SubIOp>();
    auto relative = im.getLhs().getDefiningOp<arith::SubIOp>();
    if (!coord || !relative || relative.getLhs() != coord ||
        coord.getLhs() != q.getLhs())
      return false;
    auto product = coord.getRhs().getDefiningOp<arith::MulIOp>();
    if (!product || product.getLhs() != q || product.getRhs() != q.getRhs())
      return false;
    auto bounds = dyn_cast_or_null<emitc::IfOp>(keep->getPrevNode());
    if (!bounds)
      return false;
    auto low = bounds->getOperand(0).getDefiningOp<arith::CmpIOp>();
    auto highValue = assigned(bounds.getElseRegion(), keep.getCondition());
    auto negative = assigned(bounds.getThenRegion(), keep.getCondition());
    if (!low || !negative || !matchPattern(negative, m_One()) || !highValue ||
        low.getPredicate() != arith::CmpIPredicate::slt ||
        low.getLhs() != relative || !matchPattern(low.getRhs(), m_Zero()))
      return false;
    auto high = highValue.getDefiningOp<arith::CmpIOp>();
    if (!high || high.getPredicate() != arith::CmpIPredicate::sge ||
        high.getLhs() != relative)
      return false;
    auto axis = dyn_cast<arith::IndexCastOp>(yes.front().getNextNode());
    if (!axis)
      return false;
    auto dec = SplitCopy::strip(axis.getIn()).getDefiningOp<arith::AddIOp>();
    APInt delta;
    if (!dec || dec.getLhs() != before.getArgument(0) ||
        !matchPattern(dec.getRhs(), m_ConstantInt(&delta)) ||
        !delta.isAllOnes())
      return false;
    // The recurrence must consume each axis exactly once. No effects
    // beyond the local selects and final point store may be coalesced.
    auto &after = decode.getAfter().front();
    auto yield = cast<scf::YieldOp>(after.back());
    auto next = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
    if (!next || next.getLhs() != after.getArgument(4) ||
        next.getRhs() != dec.getRhs() ||
        cond.getArgs()[4] != before.getArgument(0) ||
        guard.getElseRegion().empty() ||
        guard.getElseRegion().front().getOperations().size() != 5)
      return false;
    unsigned j = 0;
    for (auto &op : guard.getElseRegion().front().without_terminator()) {
      auto a = dyn_cast<emitc::AssignOp>(op);
      if (!a || a.getVar() != cond.getArgs()[j] ||
          a.getValue() != before.getArgument(j + 1) ||
          yield.getOperand(j + 1) != after.getArgument(j))
        return false;
      ++j;
    }
    auto effects = loop.getBody()->walk([&](Operation *op) {
      if (op == store || op == read ||
          isa<scf::ConditionOp, scf::YieldOp, scf::WhileOp, emitc::IfOp,
              emitc::VariableOp, emitc::YieldOp, UnrealizedConversionCastOp,
              LLVM::GEPOp, arith::IndexCastOp, arith::AddIOp, arith::MulIOp,
              arith::SubIOp, arith::DivUIOp, arith::SelectOp, arith::CmpIOp>(
              op))
        return WalkResult::advance();
      if (auto ld = dyn_cast<LLVM::LoadOp>(op))
        if (!ld.getVolatile_() &&
            ld.getOrdering() == LLVM::AtomicOrdering::not_atomic)
          return WalkResult::advance();
      if (auto a = dyn_cast<emitc::AssignOp>(op))
        if (a.getVar().getDefiningOp<emitc::VariableOp>() &&
            !loop.isDefinedOutsideOfLoop(a.getVar()))
          return WalkResult::advance();
      return WalkResult::interrupt();
    });
    if (effects.wasInterrupted())
      return false;
    extent = array(q.getRhs(), axis);
    length = array(high.getRhs(), axis);
    left = array(relative.getRhs(), axis);
    inStride = array(im.getRhs(), axis);
    outStride = array(om.getRhs(), axis);
    for (auto v : {extent, length, left, inStride, outStride})
      if (!v || !loop.isDefinedOutsideOfLoop(v))
        return false;
    return true;
  }
  LogicalResult emit(CppEmitter &e) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto rank = name(decode.getOperand(0));
    os << "const int axis = (int)" << rank << " - 1;\n";
    auto field = [&](Value v) { os << "((int64_t*)" << name(v) << ")[axis]"; };
    os << "if (axis >= 0 && ";
    field(inStride);
    os << " == 1 && ";
    field(outStride);
    os << " == 1 && ";
    field(extent);
    os << " > 0 && ";
    field(length);
    os << " > 0) {\n";
    os.indent();
    CppEmitter::Scope scope(e);
    os << "const size_t cols = ";
    field(extent);
    os << ", span = ";
    field(length);
    os << ", left = ";
    field(left);
    os << ";\n";
    // Assign rows to tasks and decode only the outer coordinates. The
    // leading coordinate is already the quotient, so it needs no division.
    auto arrayName = [&](Value v) {
      return "((const int64_t*)" + name(v).str() + ")";
    };
    os << "for (size_t row = " << name(start) << "; row * cols < "
       << name(count) << "; row += " << name(step) << ") {\n";
    os.indent();
    os << "size_t remaining = row;\n"
       << "int64_t source = 0, target = 0;\n"
       << "bool inside = true;\n"
       << "for (int d = axis - 1; d >= 0; --d) {\n"
       << "  int64_t coord = remaining;\n"
       << "  if (d) {\n"
       << "    size_t width = " << arrayName(extent) << "[d];\n"
       << "    remaining = (remaining | width) <= 0xffffffffULL ? "
          "(uint32_t)remaining / (uint32_t)width : remaining / width;\n"
       << "    coord -= remaining * width;\n"
       << "  }\n"
       << "  target += coord * " << arrayName(outStride) << "[d];\n"
       << "  coord -= " << arrayName(left) << "[d];\n"
       << "  if (coord < 0 || coord >= " << arrayName(length)
       << "[d]) inside = false;\n"
       << "  else source += coord * " << arrayName(inStride) << "[d];\n"
       << "}\n"
       << "for (size_t begin = 0; begin < cols; begin += 8192) {\n";
    os.indent();
    os << "size_t end = begin + 8192 < cols ? begin + 8192 : cols;\n";
    os << "size_t first = begin > left ? begin : left;\n"
       << "size_t last = end < left + span ? end : left + span;\n"
       << "size_t valid = inside"
       << " && last > first ? last - first : 0;\n"
       << "auto dest = " << name(dst) << " + target + begin;\n"
       << "size_t size = end - begin;\n";
    auto bits = cast<MemRefType>(src.getType()).getElementType().isF32()
                    ? "int32_t"
                    : "int16_t";
    os << "__nram__ " << bits << " tile[8192];\n"
       << "if (valid != size) {\n  " << bits
       << " bits; __builtin_memcpy(&bits, " << name(fill)
       << ", sizeof(bits));\n"
       << "  __bang_write_value(tile, (size + 63) & ~63UL, bits);\n}\n"
       << "if (valid) __memcpy(tile + (first - begin), " << name(src) << " + "
       << "source + (first - left), valid * sizeof(*tile), GDRAM2NRAM);\n"
       << "__memcpy(dest, tile, size * sizeof(*tile), NRAM2GDRAM);\n";
    os.unindent() << "}\n";
    os.unindent() << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// A distributed CUDA grid-stride loop visits lane + iteration * lanes.
// Recognize its complete row so DMA can stage the inputs and outputs while
// preserving scalar arithmetic, rounding and per-lane accumulator order.
struct StripedRow {
  Value base, count, input, output;
  static bool fromLane(Value v, Value lane) {
    while (v != lane) {
      auto *op = v.getDefiningOp();
      if (!isa_and_nonnull<arith::IndexCastOp, emitc::CastOp>(op) ||
          !(v.getType().isIndex() || v.getType().isInteger(32) ||
            v.getType().isInteger(64)))
        return false;
      v = op->getOperand(0);
    }
    return true;
  }

  bool match(scf::ForOp outer) {
    APInt n;
    if (outer.getNumResults() ||
        !matchPattern(outer.getLowerBound(), m_Zero()) ||
        !matchPattern(outer.getStep(), m_One()) ||
        !matchPattern(outer.getUpperBound(), m_ConstantInt(&n)) ||
        !n.isStrictlyPositive() || n.getZExtValue() > 1024)
      return false;
    auto loops = outer.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return false;
    auto inner = *loops.begin();
    if (!matchPattern(inner.getLowerBound(), m_Zero()) ||
        !matchPattern(inner.getStep(), m_One()))
      return false;
    auto div = inner.getUpperBound().getDefiningOp<arith::DivUIOp>();
    if (!div)
      return false;
    auto add = div.getLhs().getDefiningOp<arith::AddIOp>();
    if (!add)
      return false;
    auto pad = add.getLhs().getDefiningOp<arith::SubIOp>();
    auto diff = add.getRhs().getDefiningOp<arith::SubIOp>();
    if (!pad || !diff || pad.getLhs() != div.getRhs() ||
        !matchPattern(pad.getRhs(), m_One()) ||
        !fromLane(diff.getRhs(), outer.getInductionVar()) ||
        !outer.isDefinedOutsideOfLoop(diff.getLhs()))
      return false;
    count = diff.getLhs();
    Value step = div.getRhs();
    while (isa_and_nonnull<arith::IndexCastOp, emitc::CastOp>(
        step.getDefiningOp())) {
      if (!step.getType().isIndex() && !step.getType().isInteger(64) &&
          !step.getType().isInteger(32))
        return false;
      step = step.getDefiningOp()->getOperand(0);
    }
    APInt stride;
    if (!matchPattern(step, m_ConstantInt(&stride)) ||
        stride.getZExtValue() != n.getZExtValue())
      return false;
    auto reads = inner.getBody()->getOps<memref::LoadOp>();
    if (!llvm::hasSingleElement(reads))
      return false;
    auto read = *reads.begin();
    input = read.getMemref();
    if (read.getIndices().size() != 1)
      return false;
    Value index = read.getIndices()[0];
    auto offset = index.getDefiningOp<arith::AddIOp>();
    if (!offset || !outer.isDefinedOutsideOfLoop(offset.getRhs()))
      return false;
    base = offset.getRhs();
    auto pos = offset.getLhs().getDefiningOp<arith::AddIOp>();
    if (!pos || pos.getRhs() != diff.getRhs())
      return false;
    auto mul = pos.getLhs().getDefiningOp<arith::MulIOp>();
    if (!mul || mul.getLhs() != inner.getInductionVar() ||
        mul.getRhs() != div.getRhs())
      return false;
    Operation *write = nullptr;
    for (auto store : inner.getBody()->getOps<memref::StoreOp>()) {
      if (output || store.getIndices().size() != 1 ||
          store.getIndices()[0] != index)
        return false;
      output = store.getMemref();
      write = store;
    }
    for (Value v : {input, output}) {
      if (!v)
        continue;
      auto t = cast<MemRefType>(v.getType());
      if (!outer.isDefinedOutsideOfLoop(v) || !t.getLayout().isIdentity() ||
          t.getMemorySpaceAsInt() || !t.getElementType().isIntOrFloat() ||
          t.getElementTypeBitWidth() < 8 || t.getElementTypeBitWidth() > 32)
        return false;
      for (auto *use : v.getUsers())
        if (outer->isAncestor(use) &&
            use != (v == input ? read.getOperation() : write))
          return false;
    }
    return input != output;
  }

  // A striped absolute maximum is a column reduction on a row-major
  // panel. Keep the original lane order, including the zero initial value.
  Value absMaximum(scf::ForOp loop, scf::ForOp inner, Value x, unsigned width) {
    if (output || width % 64 || inner.getNumResults() != 1 ||
        !matchPattern(inner.getInitArgs().front(), m_AnyZeroFloat()))
      return {};
    auto stores = loop.getBody()->getOps<memref::StoreOp>();
    if (!llvm::hasSingleElement(stores))
      return {};
    auto store = *stores.begin();
    if (store.getValue() != inner.getResult(0) ||
        store.getIndices().size() != 1 ||
        store.getIndices()[0] != loop.getInductionVar() ||
        !loop.isDefinedOutsideOfLoop(store.getMemref()) ||
        !store.getValue().getType().isF32())
      return {};
    auto t = cast<MemRefType>(store.getMemref().getType());
    if (t.getMemorySpaceAsInt() != 5 || !t.getLayout().isIdentity())
      return {};
    auto max = inner.getBody()
                   ->getTerminator()
                   ->getOperand(0)
                   .getDefiningOp<arith::MaxNumFOp>();
    if (!max || max.getLhs() != inner.getRegionIterArgs().front())
      return {};
    auto abs = max.getRhs().getDefiningOp<emitc::CallOp>();
    if (!abs || abs.getCallee() != "__cn_scalar_abs_f32" ||
        abs->getNumOperands() != 1 || abs->getOperand(0) != x)
      return {};
    for (auto &op : loop.getBody()->without_terminator())
      if (&op != inner && &op != store &&
          !isa<arith::IndexCastOp, emitc::CastOp, arith::SubIOp, arith::AddIOp,
               arith::DivUIOp>(op))
        return {};
    for (auto &op : inner.getBody()->without_terminator())
      if (&op != abs && !isa<memref::LoadOp, arith::ExtFOp, arith::AddIOp,
                             arith::MulIOp, arith::MaxNumFOp>(op))
        return {};
    return store.getMemref();
  }

  // Match a signed round-half-away-from-zero followed by a symmetric
  // clamp. Only replace the element loop. The outer lane-zero store
  // (e.g. the scale) and the scalar fallback keep their original code.
  static Value roundedScale(scf::ForOp inner, Value x) {
    if (inner.getNumResults())
      return {};
    auto constant = [](Value v, int64_t c) {
      APInt a;
      return matchPattern(v, m_ConstantInt(&a)) && a.getSExtValue() == c;
    };
    auto branches = inner.getBody()->getOps<emitc::IfOp>();
    auto it = branches.begin();
    if (it == branches.end())
      return {};
    auto sign = *it++;
    if (it == branches.end())
      return {};
    auto clamp = *it++;
    if (it != branches.end())
      return {};
    auto ge = sign->getOperand(0).getDefiningOp<arith::CmpFOp>();
    if (!ge || ge.getPredicate() != arith::CmpFPredicate::OGE ||
        !matchPattern(ge.getRhs(), m_AnyZeroFloat()))
      return {};
    auto mul = ge.getLhs().getDefiningOp<emitc::MulOp>();
    if (!mul || mul->getOperand(0) != x ||
        !inner.isDefinedOutsideOfLoop(mul->getOperand(1)))
      return {};
    auto assigned = [](emitc::IfOp branch, unsigned side) -> emitc::AssignOp {
      auto &r = branch->getRegion(side);
      if (!llvm::hasSingleElement(r))
        return {};
      return dyn_cast_or_null<emitc::AssignOp>(r.front().back().getPrevNode());
    };
    auto pos = assigned(sign, 0), neg = assigned(sign, 1);
    auto hi = assigned(clamp, 0), lo = assigned(clamp, 1);
    if (!pos || !neg || !hi || !lo || pos.getVar() != neg.getVar() ||
        hi.getVar() != lo.getVar() || !constant(hi.getValue(), 127))
      return {};
    auto sub = neg.getValue().getDefiningOp<arith::SubIOp>();
    if (!sub || !matchPattern(sub.getLhs(), m_Zero()))
      return {};
    for (Value v : {pos.getValue(), sub.getRhs()}) {
      auto cvt = v.getDefiningOp<emitc::CastOp>();
      if (!cvt || !v.getType().isInteger(32))
        return {};
      auto floor = cvt->getOperand(0).getDefiningOp<func::CallOp>();
      if (!floor || floor.getCallee() != "__nv_floorf" ||
          floor->getNumOperands() != 1)
        return {};
      auto add = floor->getOperand(0).getDefiningOp<emitc::AddOp>();
      if (!add)
        return {};
      auto half = add->getOperand(1).getDefiningOp<arith::ConstantOp>();
      if (!half || !isa<FloatAttr>(half.getValue()) ||
          cast<FloatAttr>(half.getValue()).getValueAsDouble() != 0.5)
        return {};
      auto abs = add->getOperand(0).getDefiningOp<emitc::CallOp>();
      if (!abs || abs.getCallee() != "__cn_scalar_abs_f32" ||
          abs->getNumOperands() != 1 || abs->getOperand(0) != ge.getLhs())
        return {};
    }
    auto gt = clamp->getOperand(0).getDefiningOp<arith::CmpIOp>();
    auto sel = lo.getValue().getDefiningOp<arith::SelectOp>();
    if (!gt || gt.getPredicate() != arith::CmpIPredicate::sgt ||
        gt.getLhs() != pos.getVar() || gt.getRhs() != hi.getValue() || !sel ||
        sel.getFalseValue() != pos.getVar() ||
        !constant(sel.getTrueValue(), -127))
      return {};
    auto lt = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!lt || lt.getPredicate() != arith::CmpIPredicate::slt ||
        lt.getLhs() != pos.getVar() || lt.getRhs() != sel.getTrueValue())
      return {};
    auto store = *inner.getBody()->getOps<memref::StoreOp>().begin();
    auto castOut = store.getValue().getDefiningOp<emitc::CastOp>();
    if (!castOut || castOut->getOperand(0) != hi.getVar() ||
        !store.getValue().getType().isInteger(8))
      return {};
    auto bad = inner.walk([&](Operation *op) {
      if (op == inner || op == sign || op == clamp || op == store ||
          op == pos || op == neg || op == hi || op == lo ||
          isa<emitc::VariableOp, memref::LoadOp, scf::YieldOp, emitc::YieldOp>(
              op))
        return WalkResult::advance();
      if (auto call = dyn_cast<func::CallOp>(op))
        return call.getCallee() == "__nv_floorf" ? WalkResult::advance()
                                                 : WalkResult::interrupt();
      if (auto call = dyn_cast<emitc::CallOp>(op))
        return call.getCallee() == "__cn_scalar_abs_f32"
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      return isa<arith::AddIOp, arith::MulIOp, arith::ExtFOp, emitc::MulOp,
                 arith::CmpFOp, emitc::AddOp, emitc::CastOp, arith::SubIOp,
                 arith::CmpIOp, arith::SelectOp>(op)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    });
    return bad.wasInterrupted() ? Value() : mul->getOperand(1);
  }

  bool vectorize(CppEmitter &e, scf::ForOp loop) {
    auto enabled = std::getenv("CUDA2BANG_VECTORIZE_STRIPES");
    if (!enabled || StringRef(enabled) != "1")
      return false;
    auto inner = *loop.getBody()->getOps<scf::ForOp>().begin();
    auto load = *inner.getBody()->getOps<memref::LoadOp>().begin();
    Value x = load.getResult();
    Type t = x.getType();
    if (t.isF16() || t.isBF16()) {
      if (!x.hasOneUse() || !isa<arith::ExtFOp>(*x.getUsers().begin()))
        return false;
      x = (*x.getUsers().begin())->getResult(0);
    }
    if (!x.getType().isF32())
      return false;
    APInt n;
    if (!matchPattern(loop.getUpperBound(), m_ConstantInt(&n)))
      return false;
    unsigned width = n.getZExtValue();
    auto dst = absMaximum(loop, inner, x, width);
    Value scale;
    memref::StoreOp extra;
    if (!dst) {
      if (!output || !(scale = roundedScale(inner, x)) ||
          !loop.isDefinedOutsideOfLoop(scale))
        return false;
      for (auto &op : loop.getBody()->without_terminator()) {
        if (&op == inner)
          continue;
        if (auto guard = dyn_cast<emitc::IfOp>(op)) {
          auto cmp = guard->getOperand(0).getDefiningOp<arith::CmpIOp>();
          if (extra || !cmp || cmp.getPredicate() != arith::CmpIPredicate::eq ||
              cmp.getLhs() != loop.getInductionVar() ||
              !matchPattern(cmp.getRhs(), m_Zero()) ||
              !guard->getRegion(1).empty() ||
              !llvm::hasSingleElement(guard->getRegion(0)) ||
              !llvm::hasSingleElement(
                  guard->getRegion(0).front().without_terminator()))
            return false;
          extra =
              dyn_cast<memref::StoreOp>(guard->getRegion(0).front().front());
          if (!extra || extra.getIndices().size() != 1 ||
              !llvm::all_of(extra->getOperands(), [&](Value v) {
                return loop.isDefinedOutsideOfLoop(v);
              }))
            return false;
        } else if (!isa<arith::IndexCastOp, emitc::CastOp, arith::SubIOp,
                        arith::AddIOp, arith::DivUIOp, arith::CmpIOp>(op))
          return false;
      }
    }
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    os << "unsigned padded = (" << name(count) << " + 63) / 64 * 64;\n";
    os << "__nram__ float tmp[4096];\n";
    if (t.isF32())
      os << "float *row = tile_" << name(input) << ";\n";
    else {
      os << "__nram__ float row[4096];\n";
      os << (t.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
         << "(row, " << (t.isF16() ? "(half*)" : "") << "tile_" << name(input)
         << ", padded);\n";
    }
    if (dst) {
      os << "__bang_abs(tmp, row, padded);\n"
         << "__bang_write_value(" << name(dst) << ", " << width << ", 0.f);\n"
         << "for (unsigned i = 0; i < padded; i += " << width << ")\n"
         << "  __bang_maximum(" << name(dst) << ", " << name(dst)
         << ", tmp+i, padded-i < " << width << " ? padded-i : " << width
         << ");\n";
    } else {
      if (extra)
        os << name(extra.getMemref()) << "[" << name(extra.getIndices()[0])
           << "] = " << name(extra.getValue()) << ";\n";
      os << "__bang_mul_scalar(row, row, " << name(scale) << ", padded);\n"
         << "__bang_ge_scalar(tmp, row, 0.f, padded);\n"
         << "__bang_sub_scalar(tmp, tmp, 0.5f, padded);\n"
         << "__bang_add(row, row, tmp, padded);\n"
         << "__bang_maximum_scalar(row, row, -127.f, padded);\n"
         << "__bang_minimum_scalar(row, row, 127.f, padded);\n"
         << "__bang_float2int8_tz(tile_" << name(output)
         << ", row, padded, 0);\n";
    }
    return true;
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp loop) {
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    os << "if (" << name(count) << " && " << name(count) << " <= 4096) {\n";
    os.indent();
    {
      CppEmitter::Scope scope(e);
      os << "size_t tileBase = " << name(base) << ";\n";
      for (Value v : {input, output}) {
        if (!v)
          continue;
        e.tileBuffers.insert(v);
        os << "__nram__ ";
        if (failed(e.emitType(loop.getLoc(),
                              cast<MemRefType>(v.getType()).getElementType())))
          return failure();
        os << " tile_" << name(v) << "[4096];\n";
      }
      // __bang_write_value chooses the element size from its last argument.
      // Clear only the last partial vector of the typed input buffer.
      const char *vectors = std::getenv("CUDA2BANG_VECTORIZE_STRIPES");
      if (vectors && StringRef(vectors) == "1")
        os << "if (" << name(count) << " % 64) __bang_write_value(tile_"
           << name(input) << " + (" << name(count)
           << " / 64) * 64, 64 * sizeof(*" << name(input) << "), (int8_t)0);\n";
      os << "__memcpy(tile_" << name(input) << ", " << name(input)
         << " + tileBase, " << name(count) << " * sizeof(*" << name(input)
         << "), GDRAM2NRAM);\n";
      if (!vectorize(e, loop) && failed(e.emitOperation(*loop, false)))
        return failure();
      if (output)
        os << "__memcpy(" << name(output) << " + tileBase, tile_"
           << name(output) << ", " << name(count) << " * sizeof(*"
           << name(output) << "), NRAM2GDRAM);\n";
      e.tileBuffers.clear();
    }
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// Coalesce a normalized grid-stride loop of disjoint copies into rows.
// The launcher opts in to independent iterations, positive shape divisors
// and a linear extent representable in signed 64 bits. Keep the original
// address computations (including indirect row selection) once per row.
struct GridRowCopy {
  Value extent, columns;
  llvm::DenseSet<Value> linear, varying;
  llvm::DenseMap<Value, Value> strides;
  llvm::DenseSet<Operation *> payload;
  SmallVector<memref::StoreOp> copies;

  static Value strip(Value v) {
    while (auto *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, emitc::CastOp, UnrealizedConversionCastOp>(
              op) ||
          op->getNumOperands() != 1 ||
          !(v.getType().isIndex() || v.getType().isInteger(64) ||
            v.getType().isInteger(32)))
        break;
      v = op->getOperand(0);
    }
    return v;
  }

  bool match(scf::ForOp loop) {
    if (loop.getNumResults() || !matchPattern(loop.getLowerBound(), m_Zero()) ||
        !matchPattern(loop.getStep(), m_One()))
      return false;
    // ceil((extent - taskIdX) / taskDimX).
    auto div = loop.getUpperBound().getDefiningOp<arith::DivUIOp>();
    if (!div)
      return false;
    auto sum = div.getLhs().getDefiningOp<arith::AddIOp>();
    if (!sum)
      return false;
    auto round = sum.getLhs().getDefiningOp<arith::SubIOp>();
    auto left = sum.getRhs().getDefiningOp<arith::SubIOp>();
    if (!round || !left || !matchPattern(round.getRhs(), m_One()) ||
        round.getLhs() != div.getRhs())
      return false;
    Value step = div.getRhs(), base = left.getRhs();
    auto id = strip(base).getDefiningOp<npu::BlockIdOp>();
    auto dim = strip(step).getDefiningOp<npu::BlockNumOp>();
    if (!id || !dim || id.getDimension() != "X" || dim.getDimension() != "X")
      return false;
    extent = left.getLhs();
    Value iv = loop.getInductionVar();
    llvm::DenseSet<Value> scaled, negative;
    APInt minusOne;
    varying.insert(iv);
    for (auto &op : loop.getBody()->without_terminator()) {
      if (auto store = dyn_cast<memref::StoreOp>(op)) {
        auto read = store.getValue().getDefiningOp<memref::LoadOp>();
        if (!read || read->getBlock() != loop.getBody() ||
            !store.getValue().hasOneUse() || read.getIndices().size() != 1 ||
            store.getIndices().size() != 1 ||
            !strides.count(read.getIndices()[0]) ||
            !strides.count(store.getIndices()[0]))
          return false;
        for (Value mem : {Value(read.getMemref()), Value(store.getMemRef())}) {
          auto type = cast<MemRefType>(mem.getType());
          if (!isa<BlockArgument>(mem) || !type.getLayout().isIdentity() ||
              !type.getElementType().isIntOrFloat() ||
              type.getElementTypeBitWidth() < 8 ||
              type.getElementTypeBitWidth() > 64)
            return false;
        }
        payload.insert(read);
        copies.push_back(store);
        continue;
      }
      if (!isa<arith::AddIOp, arith::MulIOp, arith::SubIOp, arith::DivUIOp,
               arith::DivSIOp, arith::RemUIOp, arith::IndexCastOp,
               arith::ExtSIOp, arith::CmpIOp, arith::SelectOp, emitc::CastOp,
               memref::LoadOp>(op))
        return false;
      if (llvm::none_of(op.getOperands(),
                        [&](Value v) { return varying.count(v); }))
        continue;
      Value x = op.getOperand(0), result = op.getResult(0);
      Value y = op.getNumOperands() > 1 ? op.getOperand(1) : Value();
      if (isa<arith::MulIOp>(op) && x == iv && y == step)
        scaled.insert(result);
      else if (isa<arith::AddIOp>(op) && ((x == base && scaled.count(y)) ||
                                          (y == base && scaled.count(x))))
        linear.insert(result);
      else if (FloatTile::indexIdentity(&op) && linear.count(x))
        linear.insert(result);
      else if (isa<arith::RemUIOp, arith::DivUIOp, arith::DivSIOp>(op) &&
               linear.count(x) && loop.isDefinedOutsideOfLoop(y)) {
        auto underlying = [](Value v) {
          if (FloatTile::indexIdentity(v.getDefiningOp()))
            return v.getDefiningOp()->getOperand(0);
          return v;
        };
        if (columns && underlying(columns) != underlying(y))
          return false;
        columns = y;
        if (!isa<arith::RemUIOp>(op))
          continue;
      } else if (auto cmp = dyn_cast<arith::CmpIOp>(op);
                 cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
                 linear.count(x) && matchPattern(y, m_Zero())) {
        // The linear coordinate is nonnegative throughout the row.
        negative.insert(result);
        continue;
      } else if (isa<arith::SubIOp>(op) && linear.count(y) &&
                 matchPattern(x, m_ConstantInt(&minusOne)) &&
                 minusOne.isAllOnes()) {
        // The complemented numerator in lowered floor division.
      } else if (isa<arith::SelectOp>(op) && negative.count(x) &&
                 linear.count(op.getOperand(2)))
        linear.insert(result);
      else if (isa<arith::MulIOp>(op) && x.getDefiningOp<arith::RemUIOp>() &&
               varying.count(x) && !varying.count(y))
        strides[result] = y;
      else if (isa<arith::AddIOp>(op) && !varying.count(x) && strides.count(y))
        strides[result] = strides.lookup(y);
      else if (FloatTile::indexIdentity(&op) && strides.count(x))
        strides[result] = strides.lookup(x);
      else if (isa<memref::LoadOp>(op) && op.getNumOperands() == 2 &&
               strides.count(op.getOperand(1))) {
        if (!result.hasOneUse() ||
            !isa<memref::StoreOp>(*result.getUsers().begin()))
          return false;
      } else
        return false;
      varying.insert(result);
    }
    return columns && !copies.empty() && copies.size() <= 8;
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp loop) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    os << "(void)" << name(loop.getUpperBound()) << ";\n"
       << "const size_t cols = " << name(columns) << ";\n"
       << "for (size_t row = taskIdX; cols && row < (" << name(extent)
       << " + cols - 1) / cols; row += taskDimX) {\n";
    os.indent();
    os << "const size_t rowBase = row * cols;\n"
       << "const size_t left = " << name(extent) << " - rowBase;\n"
       << "const size_t valid = left < cols ? left : cols;\n";

    for (auto &op : loop.getBody()->without_terminator()) {
      if (payload.count(&op))
        continue;
      if (isa<arith::MulIOp>(op) && op.getOperand(0) == loop.getInductionVar())
        continue;
      if (isa<arith::AddIOp>(op) && linear.count(op.getResult(0))) {
        e.createValueName(op.getResult(0), "rowBase");
        continue;
      }
      auto write = dyn_cast<memref::StoreOp>(op);
      if (!write) {
        if (failed(e.emitOperation(op, true)))
          return failure();
        continue;
      }
      auto read = write.getValue().getDefiningOp<memref::LoadOp>();
      auto src = name(read.getMemref()), dst = name(write.getMemRef());
      Value a = read.getIndices()[0], b = write.getIndices()[0];
      auto sa = name(strides.lookup(a)), sb = name(strides.lookup(b));
      os << "for (size_t j = 0; j < valid; j += 4096) {\n";
      os.indent();
      os << "size_t n = valid - j < 4096 ? valid - j : 4096;\n"
         << "auto *src = " << src << " + " << name(a) << " + j * " << sa
         << ";\n"
         << "auto *dst = " << dst << " + " << name(b) << " + j * " << sb
         << ";\n"
         << "if (" << sa << " == 1 && " << sb << " == 1) {\n"
         << "  __nram__ uint8_t bytes[4096 * sizeof(*src)];\n"
         << "  __memcpy(bytes, src, n * sizeof(*src), GDRAM2NRAM);\n"
         << "  __memcpy(dst, bytes, n * sizeof(*dst), NRAM2GDRAM);\n"
         << "} else {\n  for (size_t k = 0; k < n; ++k) dst[k * " << sb
         << "] = src[k * " << sa << "];\n}\n";
      os.unindent() << "}\n";
    }
    os.unindent() << "}\n";
    return success();
  }
};

// A flattened grid-stride map may still contain a general rank loop.
// Specialize its one-axis case at run time and stage the independent lanes.
// The pointwise body is emitted unchanged, including branches and narrow
// intermediates. The caller guarantees disjoint buffers or exact in-place.
struct LinearMap {
  memref::LoadOp read;
  memref::StoreOp write;
  Value rank, extent, src, dst, first, step, size;
  bool match(scf::ForOp outer) {
    if (outer.getNumResults() ||
        !matchPattern(outer.getLowerBound(), m_Zero()) ||
        !matchPattern(outer.getStep(), m_One()))
      return false;
    auto loops = outer.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return false;
    auto axes = *loops.begin();
    if (axes.getNumResults() != 3 ||
        !matchPattern(axes.getLowerBound(), m_One()) ||
        !matchPattern(axes.getStep(), m_One()) ||
        !matchPattern(axes.getInitArgs()[0], m_Zero()) ||
        !matchPattern(axes.getInitArgs()[1], m_Zero()))
      return false;
    auto strip = GridRowCopy::strip;
    auto end = strip(axes.getUpperBound()).getDefiningOp<arith::AddIOp>();
    if (!end || !matchPattern(end.getRhs(), m_One()) ||
        !outer.isDefinedOutsideOfLoop(end.getLhs()))
      return false;
    rank = end.getLhs();
    auto idx = strip(axes.getInitArgs()[2]).getDefiningOp<arith::AddIOp>();
    if (!idx || !outer.isDefinedOutsideOfLoop(idx.getLhs()))
      return false;
    auto product = idx.getRhs().getDefiningOp<arith::MulIOp>();
    if (!product || product.getLhs() != outer.getInductionVar() ||
        !outer.isDefinedOutsideOfLoop(product.getRhs()))
      return false;
    first = idx.getLhs();
    step = product.getRhs();
    // The trip count must cover [0, size) once over the X grid.
    auto trip = outer.getUpperBound().getDefiningOp<arith::DivUIOp>();
    if (!trip || trip.getRhs() != step)
      return false;
    auto span = trip.getLhs().getDefiningOp<arith::AddIOp>();
    if (!span)
      return false;
    auto pad = span.getLhs().getDefiningOp<arith::SubIOp>();
    auto left = span.getRhs().getDefiningOp<arith::SubIOp>();
    if (!pad || pad.getLhs() != step || !matchPattern(pad.getRhs(), m_One()) ||
        !left || left.getRhs() != first ||
        !outer.isDefinedOutsideOfLoop(left.getLhs()))
      return false;
    auto block = strip(first).getDefiningOp<arith::MulIOp>();
    auto grid = strip(step).getDefiningOp<arith::MulIOp>();
    if (!block || !grid || !matchPattern(strip(block.getRhs()), m_One()) ||
        !matchPattern(strip(grid.getLhs()), m_One()))
      return false;
    auto id = strip(block.getLhs()).getDefiningOp<npu::BlockIdOp>();
    auto dim = strip(grid.getRhs()).getDefiningOp<npu::BlockNumOp>();
    if (!id || !dim || id.getDimension() != "X" || dim.getDimension() != "X")
      return false;
    size = left.getLhs();
    auto arg = axes.getRegionIterArgs();
    auto result = axes.getBody()->getTerminator()->getOperands();
    auto div = result[2].getDefiningOp<arith::DivUIOp>();
    if (!div || div.getLhs() != arg[2] || !div->hasAttr("cvmcc.index_div"))
      return false;
    Value axis;
    auto field = [&](Value v) -> Value {
      auto load = v.getDefiningOp<LLVM::LoadOp>();
      if (!load || load.getVolatile_() || !v.getType().isInteger(64))
        return {};
      auto addr = load.getAddr().getDefiningOp<LLVM::GEPOp>();
      if (!addr || addr->getNumOperands() != 2 ||
          addr.getRawConstantIndices().size() != 1 || !addr.getElemType() ||
          !addr.getElemType()->isInteger(64) ||
          !outer.isDefinedOutsideOfLoop(addr.getBase()))
        return {};
      if (!axis)
        axis = addr->getOperand(1);
      return axis == addr->getOperand(1) ? addr.getBase() : Value();
    };
    extent = field(div.getRhs());
    if (!extent)
      return false;
    auto dec = axis.getDefiningOp<arith::AddIOp>();
    APInt n;
    if (!dec || !matchPattern(dec.getRhs(), m_ConstantInt(&n)) ||
        !n.isAllOnes())
      return false;
    auto rev = strip(dec.getLhs()).getDefiningOp<arith::SubIOp>();
    if (!rev || strip(rev.getLhs()) != rank)
      return false;
    auto pos = rev.getRhs().getDefiningOp<arith::SubIOp>();
    if (!pos || pos.getLhs() != axes.getInductionVar() ||
        !matchPattern(pos.getRhs(), m_One()))
      return false;
    // Both offsets must use (linear - quotient * extent) * stride[axis].
    auto pitch = [&](unsigned i) -> Value {
      auto sum = result[i].getDefiningOp<arith::AddIOp>();
      if (!sum || sum.getLhs() != arg[i])
        return {};
      auto mul = sum.getRhs().getDefiningOp<arith::MulIOp>();
      if (!mul)
        return {};
      auto rem = mul.getLhs().getDefiningOp<arith::SubIOp>();
      if (!rem || rem.getLhs() != arg[2])
        return {};
      auto base = rem.getRhs().getDefiningOp<arith::MulIOp>();
      if (!base || base.getLhs() != div || base.getRhs() != div.getRhs())
        return {};
      return field(mul.getRhs());
    };
    auto accesses = outer.getBody()->getOps<memref::LoadOp>();
    if (!llvm::hasSingleElement(accesses))
      return false;
    read = *accesses.begin();
    write = dyn_cast_or_null<memref::StoreOp>(
        outer.getBody()->getTerminator()->getPrevNode());
    if (!write || read.getIndices().size() != 1 ||
        write.getIndices().size() != 1 ||
        !read.getMemRefType().getLayout().isIdentity() ||
        !write.getMemRefType().getLayout().isIdentity() ||
        !outer.isDefinedOutsideOfLoop(read.getMemref()) ||
        !outer.isDefinedOutsideOfLoop(write.getMemRef()) ||
        !isa<FloatType>(read.getType()) ||
        read.getType() != write.getValue().getType() ||
        strip(read.getIndices()[0]) != axes.getResult(1) ||
        strip(write.getIndices()[0]) != axes.getResult(0))
      return false;
    src = pitch(1);
    dst = pitch(0);
    if (!src || !dst)
      return false;
    auto invalid = outer.walk([&](Operation *op) {
      if (op == outer || op == axes || op == read || op == write)
        return WalkResult::advance();
      if (auto load = dyn_cast<LLVM::LoadOp>(op))
        return axes->isAncestor(op) && !load.getVolatile_()
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      if (auto assign = dyn_cast<emitc::AssignOp>(op))
        if (outer.isDefinedOutsideOfLoop(assign.getVar()))
          return WalkResult::interrupt();
      if (auto call = dyn_cast<emitc::CallOp>(op)) {
        if (call.getCallee() != "-" &&
            call.getCallee() != "__cn_scalar_exp_f32")
          return WalkResult::interrupt();
      } else if (!isa<emitc::IfOp, emitc::AssignOp, emitc::VariableOp,
                      emitc::YieldOp, emitc::MulOp, emitc::DivOp, emitc::AddOp,
                      emitc::SubOp, scf::YieldOp, arith::IndexCastOp,
                      arith::AddIOp, arith::SubIOp, arith::MulIOp,
                      arith::DivUIOp, LLVM::GEPOp, arith::CmpFOp, arith::ExtFOp,
                      arith::TruncFOp>(op))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (invalid.wasInterrupted())
      return false;
    // The staged computation must depend only on its input and invariants.
    llvm::DenseSet<Value> allowed{read.getResult()};
    for (auto *op = read->getNextNode(); op != write; op = op->getNextNode()) {
      auto bad = op->walk<WalkOrder::PreOrder>([&](Operation *nested) {
        for (Value v : nested->getOperands())
          if (!allowed.contains(v) && !outer.isDefinedOutsideOfLoop(v))
            return WalkResult::interrupt();
        if (auto a = dyn_cast<emitc::AssignOp>(nested))
          if (!allowed.contains(a.getVar()))
            return WalkResult::interrupt();
        allowed.insert(nested->result_begin(), nested->result_end());
        return WalkResult::advance();
      });
      if (bad.wasInterrupted())
        return false;
    }
    return allowed.contains(write.getValue());
  }

  LogicalResult emit(CppEmitter &e, scf::ForOp outer) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto a = name(read.getMemref()), b = name(write.getMemRef());
    os << "size_t span=0, inStep=0, outStep=0;\n"
       << "if (" << name(rank) << " == 1) {\n";
    os.indent() << "__builtin_memcpy(&span, " << name(extent) << ", 8);\n"
                << "__builtin_memcpy(&inStep, " << name(src) << ", 8);\n"
                << "__builtin_memcpy(&outStep, " << name(dst) << ", 8);\n";
    os.unindent() << "}\n";
    os << "if (" << name(first) << " == taskIdX && " << name(step)
       << " == taskDimX && span == " << name(size)
       << " && span <= 0xffffffffULL && span && inStep && outStep && "
          "inStep <= 0x7fffffff / sizeof(*"
       << a
       << ") && "
          "outStep <= 0x7fffffff / sizeof(*"
       << b << ")) {\n";
    // Repartition the same indices into contiguous runs for burst DMA.
    os.indent() << "uint32_t chunk = ((uint32_t)span - 1) / taskDimX + 1;\n"
                << "size_t start = (size_t)chunk * taskIdX;\n"
                << "size_t count = start >= span ? 0 : "
                   "(span-start < chunk ? span-start : chunk);\n";
    os << "__nram__ ";
    if (failed(e.emitType(outer.getLoc(), read.getType())))
      return failure();
    os << " tile[1024];\nfor (size_t off=0; off<count; off+=1024) {\n";
    os.indent()
        << "size_t lanes = count-off < 1024 ? count-off : 1024;\n"
        << "size_t base = start + off;\n"
        << "if (inStep==1) __memcpy(tile, " << a
        << " + base, lanes*sizeof(tile[0]), GDRAM2NRAM);\n"
        << "else __memcpy(tile, " << a
        << " + base*inStep, sizeof(tile[0]), "
           "GDRAM2NRAM, sizeof(tile[0]), sizeof(tile[0])*inStep, lanes-1);\n"
        << "for (size_t lane=0; lane<lanes; ++lane) {\n";
    os.indent();
    e.createValueName(read.getResult(), "tile[lane]");
    for (Operation *op = read->getNextNode(); op != write;
         op = op->getNextNode())
      if (failed(e.emitOperation(*op, true)))
        return failure();
    os << "tile[lane] = " << name(write.getValue()) << ";\n";
    os.unindent() << "}\n";
    os << "if (outStep==1) __memcpy(" << b
       << " + base, tile, lanes*sizeof(tile[0]), NRAM2GDRAM);\n"
       << "else __memcpy(" << b
       << " + base*outStep, tile, sizeof(tile[0]), "
          "NRAM2GDRAM, sizeof(tile[0])*outStep, sizeof(tile[0]), lanes-1);\n";
    os.unindent() << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// Match the reduction and its scalar epilogue. The launcher projects the
// address calculation onto two affine strides only for regular layouts.
// A zero row count disables the projection and keeps the descriptor path.
static bool matchColumnSum(gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 4 || !fn.getArgument(3).getType().isInteger(64))
    return false;
  auto input = fn.getArgument(0), output = fn.getArgument(1);
  for (auto v : {input, output}) {
    auto t = dyn_cast<MemRefType>(v.getType());
    if (!t || t.getRank() != 1 || !t.getLayout().isIdentity() || !v.hasOneUse())
      return false;
  }
  auto read = dyn_cast<memref::LoadOp>(*input.getUsers().begin());
  auto write = dyn_cast<memref::StoreOp>(*output.getUsers().begin());
  if (!read || !write || read.getType() != write.getValue().getType())
    return false;
  auto inner = dyn_cast<scf::ForOp>(read->getParentOp());
  auto outer = dyn_cast<scf::ForOp>(write->getParentOp());
  if (!inner || !outer || !outer->isAncestor(inner) || outer.getNumResults() ||
      !matchPattern(inner.getLowerBound(), m_Zero()) ||
      !matchPattern(inner.getStep(), m_One()) || inner.getNumResults() != 1 ||
      !inner.getResult(0).getType().isF32() ||
      !matchPattern(inner.getInitArgs().front(), m_AnyZeroFloat()))
    return false;
  // Verify unit CUDA block size, full grid-stride coverage and one
  // strided load per reduction step. The descriptor supplies the base.
  auto gridValue = [](Value v) {
    v = GridRowCopy::strip(v);
    if (auto mul = v.getDefiningOp<arith::MulIOp>())
      if (matchPattern(GridRowCopy::strip(mul.getRhs()), m_One()))
        v = GridRowCopy::strip(mul.getLhs());
    return v;
  };
  if (!matchPattern(outer.getLowerBound(), m_Zero()) ||
      !matchPattern(outer.getStep(), m_One()))
    return false;
  auto trip = outer.getUpperBound().getDefiningOp<arith::DivUIOp>();
  auto out = write.getIndices()[0].getDefiningOp<arith::AddIOp>();
  if (!trip || !out)
    return false;
  auto off = out.getLhs().getDefiningOp<arith::MulIOp>();
  auto dim = gridValue(trip.getRhs()).getDefiningOp<npu::BlockNumOp>();
  auto id = gridValue(out.getRhs()).getDefiningOp<npu::BlockIdOp>();
  if (!off || off.getLhs() != outer.getInductionVar() ||
      off.getRhs() != trip.getRhs() || !dim || !id ||
      dim.getDimension() != "X" || id.getDimension() != "X")
    return false;
  auto span = trip.getLhs().getDefiningOp<arith::AddIOp>();
  if (!span)
    return false;
  auto pad = span.getLhs().getDefiningOp<arith::SubIOp>();
  auto left = span.getRhs().getDefiningOp<arith::SubIOp>();
  if (!pad || !left || pad.getLhs() != trip.getRhs() ||
      !matchPattern(pad.getRhs(), m_One()) ||
      GridRowCopy::strip(left.getLhs()) != fn.getArgument(3) ||
      left.getRhs() != out.getRhs())
    return false;
  auto src =
      GridRowCopy::strip(read.getIndices()[0]).getDefiningOp<arith::AddIOp>();
  if (!src || !inner.isDefinedOutsideOfLoop(src.getLhs()))
    return false;
  auto step = src.getRhs().getDefiningOp<arith::MulIOp>();
  if (!step || GridRowCopy::strip(step.getLhs()) != inner.getInductionVar() ||
      !inner.isDefinedOutsideOfLoop(step.getRhs()))
    return false;
  auto guard = dyn_cast<emitc::IfOp>(inner->getParentOp());
  if (!guard || guard->getParentOp() != outer || guard.getElseRegion().empty())
    return false;
  auto cond = guard->getOperand(0).getDefiningOp<arith::CmpIOp>();
  if (!cond || cond.getPredicate() != arith::CmpIPredicate::sgt ||
      cond.getLhs() != inner.getUpperBound() ||
      !matchPattern(cond.getRhs(), m_Zero()))
    return false;
  auto add = inner.getBody()
                 ->getTerminator()
                 ->getOperand(0)
                 .getDefiningOp<emitc::AddOp>();
  if (!add || add->getOperand(0) != inner.getRegionIterArgs()[0])
    return false;
  Value x = add->getOperand(1), y = write.getValue();
  if (!read.getType().isF32()) {
    if (!read.getType().isF16() && !read.getType().isBF16())
      return false;
    auto ext = x.getDefiningOp<arith::ExtFOp>();
    auto trunc = y.getDefiningOp<arith::TruncFOp>();
    if (!ext || !trunc)
      return false;
    x = ext.getIn();
    y = trunc.getIn();
  }
  if (x != read.getResult())
    return false;
  auto yes = dyn_cast_or_null<emitc::AssignOp>(inner->getNextNode());
  auto no = dyn_cast_or_null<emitc::AssignOp>(
      guard.getElseRegion().front().getTerminator()->getPrevNode());
  if (!yes || !no || yes.getVar() != y || no.getVar() != y ||
      yes.getValue() != inner.getResult(0) ||
      !matchPattern(no.getValue(), m_AnyZeroFloat()))
    return false;
  // No other observable effects can be skipped by the projected path.
  auto check = fn.walk([&](Operation *op) {
    if (auto load = dyn_cast<LLVM::LoadOp>(op))
      return load.getVolatile_() ? WalkResult::interrupt()
                                 : WalkResult::advance();
    if (auto assign = dyn_cast<emitc::AssignOp>(op))
      if (assign.getVar() == y && op != yes && op != no)
        return WalkResult::interrupt();
    if (op == fn || op == read || op == write ||
        isa<gpu::ReturnOp, scf::ForOp, scf::YieldOp, emitc::IfOp,
            emitc::YieldOp, emitc::VariableOp, emitc::AssignOp, emitc::CastOp,
            emitc::AddOp, npu::AllocaOp, npu::BlockIdOp, npu::BlockNumOp,
            UnrealizedConversionCastOp>(op))
      return WalkResult::advance();
    if (auto store = dyn_cast<memref::StoreOp>(op))
      return store.getValue() == fn.getArgument(2) && !outer->isAncestor(op)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    return isMemoryEffectFree(op) ? WalkResult::advance()
                                  : WalkResult::interrupt();
  });
  return !check.wasInterrupted();
}

static void emitColumnSum(CppEmitter &e, gpu::GPUFuncOp fn) {
  auto name = [&](unsigned i) { return e.getOrCreateName(fn.getArgument(i)); };
  Type t = cast<MemRefType>(fn.getArgument(0).getType()).getElementType();
  auto &os = e.ostream();
  os << "if (rows > 0 && rows <= 32 && colStep > 0 && colStep <= 0x1fffffff) "
        "{\n";
  os.indent();
  os << "__nram__ float acc[128], part[128];\n";
  if (!t.isF32())
    os << "__nram__ " << (t.isF16() ? "half" : "__bang_bfloat16")
       << " packed[128];\n";
  os << "for (int64_t first = (int64_t)taskIdX*128; first < " << name(3)
     << "; first += (int64_t)taskDimX*128) {\n";
  os.indent();
  os << "unsigned n = " << name(3) << " - first < 128 ? " << name(3)
     << " - first : 128;\n"
     << "unsigned padded = (n + 63) / 64 * 64;\n"
     << "__bang_write_value(acc, padded, 0.f);\n";
  StringRef tile = t.isF32() ? "part" : "packed";
  os << "if(n != padded) __bang_write_value(" << tile << ", padded * sizeof(*"
     << tile << "), (int8_t)0);\n"
     << "for (int r=0; r<rows; ++r) {\n"
     << "  auto *src = " << name(0) << " + first * colStep + r * rowStep;\n"
     << "  if (colStep == 1) __memcpy(" << tile
     << ", src, n * sizeof(*src), GDRAM2NRAM);\n"
     << "  else __memcpy(" << tile
     << ", src, sizeof(*src), GDRAM2NRAM, sizeof(*src), colStep * "
        "sizeof(*src), n - 1);\n";
  if (!t.isF32())
    os << (t.isF16() ? "  __bang_half2float" : "  __bang_bfloat162float")
       << "(part, packed, padded);\n";
  os << "  __bang_add(acc, acc, part, padded);\n}\n";
  if (!t.isF32())
    os << (t.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
       << "(packed, acc, padded);\n";
  os << "__memcpy(" << name(1) << " + first, " << (t.isF32() ? "acc" : "packed")
     << ", n * sizeof(*" << name(1) << "), NRAM2GDRAM);\n";
  os.unindent() << "}\nreturn;\n";
  os.unindent() << "}\n";
}

// When a loop appends a chosen column to an index list, later iterations
// can check membership in constant time. The caller opts in to disjoint
// operands and stable, non-overlapping index entries. Preserve the original
// comparison and tie-breaking code, including the no-winner case.
struct PrefixSelection {
  scf::ForOp columns, scan;
  memref::StoreOp append;
  Value column, width, lookup;
  emitc::CallOp exponential;
  emitc::DivOp score;
  static bool unit(scf::ForOp f) {
    return matchPattern(f.getLowerBound(), m_Zero()) &&
           matchPattern(f.getStep(), m_One());
  }
  static bool sameEntry(Value a, Value b, Value i, Value j) {
    auto address = [](Value v, Value iv, Value &base) -> memref::LoadOp {
      auto cast = v.getDefiningOp<arith::IndexCastOp>();
      if (!cast)
        return {};
      auto add = cast.getIn().getDefiningOp<arith::AddIOp>();
      if (!add)
        return {};
      base = add.getLhs();
      auto mul = add.getRhs().getDefiningOp<arith::MulIOp>();
      if (!mul || !StripedRow::fromLane(mul.getLhs(), iv))
        return {};
      return mul.getRhs().getDefiningOp<memref::LoadOp>();
    };
    Value x, y;
    auto sa = address(a, i, x), sb = address(b, j, y);
    return sa && sb && x == y && sa.getMemref() == sb.getMemref() &&
           llvm::all_of(
               sa.getMemref().getUsers(),
               [](Operation *op) { return isa<memref::LoadOp>(op); }) &&
           llvm::equal(sa.getIndices(), sb.getIndices());
  }
  bool match(scf::ForOp ranks) {
    if (!unit(ranks) || !ranks->use_empty())
      return false;
    auto loops = ranks.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return false;
    columns = *loops.begin();
    column = columns.getInductionVar();
    width = columns.getUpperBound();
    if (!unit(columns) || !ranks.isDefinedOutsideOfLoop(width))
      return false;
    unsigned scans = 0;
    columns.walk([&](scf::ForOp f) {
      if (f.getUpperBound() == ranks.getInductionVar()) {
        scan = f;
        ++scans;
      }
    });
    if (scans != 1 || !unit(scan) || scan.getNumResults() != 2 ||
        !scan.getResult(1).use_empty() ||
        !matchPattern(scan.getInitArgs()[0], m_Zero()) ||
        !matchPattern(scan.getInitArgs()[1], m_One()))
      return false;
    auto guards = scan.getBody()->getOps<emitc::IfOp>();
    if (!llvm::hasSingleElement(guards))
      return false;
    auto guard = *guards.begin();
    if (guard->getOperand(0) != scan.getRegionIterArgs()[1] ||
        guard.getElseRegion().empty())
      return false;
    auto &yes = guard.getThenRegion().front(),
         &no = guard.getElseRegion().front();
    auto last = [](Block &b) {
      return dyn_cast_or_null<emitc::AssignOp>(
          b.getTerminator()->getPrevNode());
    };
    auto stop = last(yes), done = last(no);
    if (!stop || !done || stop.getVar() != done.getVar() ||
        !matchPattern(done.getValue(), m_Zero()))
      return false;
    auto update = dyn_cast_or_null<emitc::AssignOp>(stop->getPrevNode());
    auto keep = dyn_cast_or_null<emitc::AssignOp>(done->getPrevNode());
    auto yield = scan.getBody()->getTerminator();
    if (!update || !keep || keep.getVar() != update.getVar() ||
        keep.getValue() != scan.getRegionIterArgs()[0] ||
        yield->getOperand(0) != update.getVar() ||
        yield->getOperand(1) != stop.getVar())
      return false;
    auto sel = update.getValue().getDefiningOp<arith::SelectOp>();
    if (!sel || sel.getFalseValue() != keep.getValue() ||
        !matchPattern(sel.getTrueValue(), m_One()))
      return false;
    auto eq = sel.getCondition().getDefiningOp<arith::CmpIOp>();
    auto ne = stop.getValue().getDefiningOp<arith::CmpIOp>();
    if (!eq || !ne || eq.getPredicate() != arith::CmpIPredicate::eq ||
        ne.getPredicate() != arith::CmpIPredicate::ne ||
        eq.getLhs() != ne.getLhs() || eq.getRhs() != ne.getRhs() ||
        !StripedRow::fromLane(eq.getRhs(), column))
      return false;
    lookup = eq.getRhs();
    auto read = eq.getLhs().getDefiningOp<memref::LoadOp>();
    if (!read || read.getIndices().size() != 1 ||
        !read.getType().isInteger(32) ||
        !ranks.isDefinedOutsideOfLoop(read.getMemref()) ||
        !scan.isDefinedOutsideOfLoop(lookup))
      return false;
    for (auto *user : read.getMemref().getUsers()) {
      if (user == read || !ranks->isAncestor(user))
        continue;
      auto store = dyn_cast<memref::StoreOp>(user);
      if (!store || append || store->getBlock() != ranks.getBody() ||
          !columns->isBeforeInBlock(store))
        return false;
      append = store;
    }
    if (!append || !sameEntry(read.getIndices()[0], append.getIndices()[0],
                              scan.getInductionVar(), ranks.getInductionVar()))
      return false;
    auto unsafe = scan.walk([&](Operation *op) {
      if (op == scan || op == guard || op == stop || op == done || op == keep ||
          op == update ||
          isa<emitc::VariableOp, emitc::YieldOp, scf::YieldOp,
              arith::IndexCastOp, arith::MulIOp, arith::AddIOp, arith::CmpIOp,
              arith::SelectOp, memref::LoadOp>(op))
        return WalkResult::advance();
      return WalkResult::interrupt();
    });
    if (unsafe.wasInterrupted())
      return false;
    // Cache pure per-column scores, even when first evaluated after rank 0.
    columns.walk([&](emitc::DivOp op) {
      auto exp = op->getOperand(0).getDefiningOp<emitc::CallOp>();
      if (!exp || exp.getCallee() != "__cn_scalar_exp_f32" ||
          exp->getNumOperands() != 1 || exp->getNextNode() != op ||
          !exp->getResult(0).hasOneUse() ||
          !op->getResult(0).getType().isF32() ||
          !ranks.isDefinedOutsideOfLoop(op->getOperand(1)))
        return;
      auto sub = exp->getOperand(0).getDefiningOp<emitc::SubOp>();
      if (!sub || !ranks.isDefinedOutsideOfLoop(sub->getOperand(1)))
        return;
      Value data = sub->getOperand(0);
      if (auto ext = data.getDefiningOp<arith::ExtFOp>())
        data = ext.getIn();
      auto input = data.getDefiningOp<memref::LoadOp>();
      if (!input || input.getIndices().size() != 1 ||
          !ranks.isDefinedOutsideOfLoop(input.getMemref()) ||
          !llvm::all_of(input.getMemref().getUsers(),
                        [](Operation *op) { return isa<memref::LoadOp>(op); }))
        return;
      auto idx = input.getIndices()[0].getDefiningOp<arith::IndexCastOp>();
      if (!idx)
        return;
      auto add = idx.getIn().getDefiningOp<arith::AddIOp>();
      if (!add || !ranks.isDefinedOutsideOfLoop(add.getLhs()))
        return;
      auto mul = add.getRhs().getDefiningOp<arith::MulIOp>();
      if (!mul || !StripedRow::fromLane(mul.getLhs(), column))
        return;
      auto stride = mul.getRhs().getDefiningOp<memref::LoadOp>();
      if (!stride || !ranks.isDefinedOutsideOfLoop(stride.getMemref()) ||
          !llvm::all_of(
              stride.getMemref().getUsers(),
              [](Operation *op) { return isa<memref::LoadOp>(op); }) ||
          !llvm::all_of(stride.getIndices(), [&](Value v) {
            return ranks.isDefinedOutsideOfLoop(v);
          }))
        return;
      exponential = exp;
      score = op;
    });
    return exponential && isa<emitc::IfOp>(score->getParentOp());
  }
  // Prove that the selected prefix is only used to exclude prior winners.
  // The column loop must update exactly one (score, index) pair. Compiler
  // temporaries carried by continue may flow only to unused rank results.
  Value best, index, initial;
  Operation *hasPrefix = nullptr, *previous = nullptr;
  bool stableMaximum(scf::ForOp ranks) {
    for (Value v : columns.getResults())
      for (auto *user : v.getUsers())
        if (user != ranks.getBody()->getTerminator())
          return false;
    for (Value v : ranks.getRegionIterArgs())
      for (auto *user : v.getUsers())
        if (user != columns)
          return false;
    auto branch = cast<emitc::IfOp>(score->getParentOp());
    auto test = dyn_cast_or_null<emitc::IfOp>(scan->getParentOp());
    if (!test || test->getBlock() != columns.getBody() ||
        branch->getBlock() != columns.getBody())
      return false;
    auto last = [](Region &r) -> emitc::AssignOp {
      if (r.empty())
        return {};
      return dyn_cast_or_null<emitc::AssignOp>(
          r.front().getTerminator()->getPrevNode());
    };
    auto arms = [&](emitc::IfOp op, Value v, Value &yes, Value &no) {
      auto a = last(op.getThenRegion()), b = last(op.getElseRegion());
      if (!a || !b || a.getVar() != v || b.getVar() != v ||
          !v.getDefiningOp<emitc::VariableOp>() ||
          llvm::range_size(v.getUses()) != 3)
        return false;
      yes = a.getValue();
      no = b.getValue();
      return true;
    };
    Value yes, no;
    if (!arms(test, branch->getOperand(0), yes, no) ||
        !matchPattern(no, m_One()))
      return false;
    auto empty = yes.getDefiningOp<arith::CmpIOp>();
    auto active = test->getOperand(0).getDefiningOp<arith::CmpIOp>();
    if (!empty || empty.getPredicate() != arith::CmpIPredicate::eq ||
        empty.getLhs() != scan.getResult(0) ||
        !matchPattern(empty.getRhs(), m_Zero()) || !active ||
        active.getPredicate() != arith::CmpIPredicate::sge ||
        !matchPattern(active.getRhs(), m_Zero()))
      return false;
    auto prev = active.getLhs().getDefiningOp<arith::AddIOp>();
    APInt n;
    if (!prev || prev.getLhs() != ranks.getInductionVar() ||
        !matchPattern(prev.getRhs(), m_ConstantInt(&n)) || !n.isAllOnes())
      return false;

    if (!prev->hasOneUse() || !active->hasOneUse())
      return false;
    hasPrefix = active;
    previous = prev;
    // Match score > best || (score == best && column < index).
    auto conds = branch.getThenRegion().getOps<emitc::IfOp>();
    if (llvm::range_size(conds) != 2)
      return false;
    auto cmp = *conds.begin(), take = *std::next(conds.begin());
    if (!take.getElseRegion().empty() || !cmp->isBeforeInBlock(take) ||
        !score->isBeforeInBlock(cmp))
      return false;
    auto gt = cmp->getOperand(0).getDefiningOp<arith::CmpFOp>();
    if (!gt || gt.getPredicate() != arith::CmpFPredicate::OGT ||
        gt.getLhs() != score->getResult(0) ||
        !arms(cmp, take->getOperand(0), yes, no) || !matchPattern(yes, m_One()))
      return false;
    auto ties = cmp.getElseRegion().getOps<emitc::IfOp>();
    if (!llvm::hasSingleElement(ties))
      return false;
    auto tie = *ties.begin();
    auto eq = tie->getOperand(0).getDefiningOp<arith::CmpFOp>();
    if (!eq || eq.getPredicate() != arith::CmpFPredicate::OEQ ||
        eq.getLhs() != gt.getLhs() || eq.getRhs() != gt.getRhs() ||
        !arms(tie, no, yes, no) || !matchPattern(no, m_Zero()))
      return false;
    auto lt = yes.getDefiningOp<arith::CmpIOp>();
    if (!lt || lt.getPredicate() != arith::CmpIPredicate::slt ||
        !StripedRow::fromLane(lt.getLhs(), column))
      return false;
    auto s = gt.getRhs().getDefiningOp<memref::LoadOp>();
    auto i = lt.getRhs().getDefiningOp<memref::LoadOp>();
    auto result = append.getValue().getDefiningOp<memref::LoadOp>();
    if (!s || !i || !result || result.getMemref() != i.getMemref() ||
        result->getBlock() != ranks.getBody() ||
        !columns->isBeforeInBlock(result) || !s.getIndices().empty() ||
        !i.getIndices().empty() || !i.getType().isInteger(32))
      return false;
    best = s.getMemref();
    index = i.getMemref();
    bool initialized = false;
    for (auto w : ranks.getBody()->getOps<memref::StoreOp>()) {
      if (w->isBeforeInBlock(columns)) {
        if (w.getMemRef() == best)
          initial = w.getValue();
        if (w.getMemRef() == index)
          initialized =
              matchPattern(w.getValue(), m_ConstantInt(&n)) && n.isAllOnes();
      } else if (w->isBeforeInBlock(result) && w.getMemRef() == index)
        return false;
    }
    if (!initialized || !initial || !ranks.isDefinedOutsideOfLoop(initial))
      return false;
    // Only materialize the pure expression that feeds the cached score.
    // All its operands must be available before the rank scan or defined
    // by the expression itself.
    llvm::DenseSet<Value> available{column};
    for (Operation &op : columns.getBody()->without_terminator()) {
      if (auto cast = dyn_cast<arith::IndexCastOp>(op)) {
        if (cast.getIn() != column)
          return false;
        available.insert(cast.getResult());
      }
    }
    for (Operation &op : *score->getBlock()) {
      if (!isa<memref::LoadOp, arith::MulIOp, arith::AddIOp, arith::IndexCastOp,
               arith::ExtFOp, emitc::SubOp, emitc::CallOp, emitc::DivOp>(op))
        return false;
      for (Value v : op.getOperands())
        if (!available.contains(v) && !ranks.isDefinedOutsideOfLoop(v))
          return false;
      available.insert(op.getResult(0));
      if (&op == score)
        break;
    }
    bool setScore = false, setIndex = false;
    auto bad = columns.walk([&](Operation *op) {
      if (auto w = dyn_cast<memref::StoreOp>(op)) {
        if (w->getBlock() != &take.getThenRegion().front())
          return WalkResult::interrupt();
        if (w.getMemRef() == best && w.getValue() == gt.getLhs())
          setScore = true;
        else if (w.getMemRef() == index && w.getValue() == lt.getLhs())
          setIndex = true;
        else
          return WalkResult::interrupt();
      } else if (auto assign = dyn_cast<emitc::AssignOp>(op)) {
        if (columns.isDefinedOutsideOfLoop(assign.getVar()))
          return WalkResult::interrupt();
      } else if (op != exponential &&
                 !isa<emitc::VariableOp, emitc::YieldOp, emitc::IfOp,
                      emitc::CastOp, emitc::SubOp, emitc::DivOp, scf::ForOp,
                      scf::YieldOp, memref::LoadOp, arith::IndexCastOp,
                      arith::ExtFOp, arith::AddIOp, arith::MulIOp,
                      arith::CmpIOp, arith::CmpFOp, arith::SelectOp>(op))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return !bad.wasInterrupted() && setScore && setIndex;
  }

  LogicalResult emitMaximum(CppEmitter &e, scf::ForOp ranks) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    auto w = name(width), rank = name(ranks.getInductionVar());
    os << "__nram__ float scores[4096], matches[4096], peak[64];\n"
       << "size_t padded = (" << w << " + 63) / 64 * 64;\n"
       << "__bang_write_value(scores, padded, (float)" << name(initial)
       << ");\n"
       << "for (size_t " << rank << " = 0; " << rank << " < "
       << name(ranks.getUpperBound()) << "; ++" << rank << ") {\n";
    os.indent();
    for (Operation &op : ranks.getBody()->without_terminator()) {
      if (&op == hasPrefix || &op == previous)
        continue;
      if (&op != columns) {
        if (failed(e.emitOperation(op, true)))
          return failure();
        continue;
      }
      // Compute only on the first iteration. Keep scalar exp and division
      // exactly as lowered, including underflow and rounded score ties.
      auto col = name(column);
      os << "if (!" << rank << ") {\n";
      os.indent() << "for (size_t " << col << "=0; " << col << "<" << w
                  << "; ++" << col << ") {\n";
      os.indent();
      for (Operation &node : columns.getBody()->without_terminator())
        if (isa<arith::IndexCastOp>(node) &&
            failed(e.emitOperation(node, true)))
          return failure();
      for (Operation &node : *score->getBlock()) {
        if (failed(e.emitOperation(node, true)))
          return failure();
        if (&node == score)
          break;
      }
      auto x = name(score->getResult(0));
      os << "if (" << x << " > " << name(initial) << ") scores[" << col
         << "] = " << x << ";\n";
      os.unindent() << "}\n";
      os.unindent() << "}\n";
      os << "__bang_argmax(peak, scores, padded);\n"
         << "if (peak[0] > " << name(initial) << ") {\n";
      os.indent() << "__bang_eq_scalar(matches, scores, peak[0], padded);\n"
                  << "uint32_t winner = __bang_findfirst1(matches, padded);\n"
                  << name(best) << "[0] = scores[winner];\n"
                  << name(index) << "[0] = winner;\n"
                  << "scores[winner] = " << name(initial) << ";\n";
      os.unindent() << "}\n";
    }
    os.unindent() << "}\n";
    return success();
  }
};

static LogicalResult printOperation(CppEmitter &emitter, scf::ForOp forOp) {

  raw_indented_ostream &os = emitter.ostream();

  if (emitter.activeStateRecurrence) {
    auto *msr = static_cast<MatrixStateRecurrence *>(
        emitter.activeStateRecurrence);
    if (msr->initLoop == forOp) {
      emitter.activeStateRecurrence = nullptr;
      if (failed(msr->emitAtInitLoop(emitter)))
        return failure();
    }
  }

  if (emitter.prefixScan == forOp.getOperation()) {
    emitter.createValueName(
        forOp.getResult(0),
        ("seen[" + emitter.getOrCreateName(emitter.lookupColumn) + "]").str());
    return success();
  }
  PrefixSelection prefix;
  auto selection = std::getenv("CUDA2BANG_CACHE_SELECTION");
  bool cached = selection && StringRef(selection) == "1" &&
                !emitter.prefixScan && !emitter.shouldDeclareVariablesAtTop() &&
                prefix.match(forOp);
  if (cached) {
    CppEmitter::Scope scope(emitter);
    os << "if (" << emitter.getOrCreateName(prefix.width) << " && "
       << emitter.getOrCreateName(prefix.width) << " <= 4096) {\n";
    os.indent();
    if (prefix.stableMaximum(forOp)) {
      if (failed(prefix.emitMaximum(emitter, forOp)))
        return failure();
    } else {
      os << "__nram__ int8_t seen[4096], valid[4096];\n"
         << "__nram__ float scores[4096];\n"
         << "__bang_write_value(seen, 4096, (int8_t)0);\n"
         << "__bang_write_value(valid, 4096, (int8_t)0);\n";
      emitter.prefixScan = prefix.scan;
      emitter.memoExp = prefix.exponential;
      emitter.selectedColumn = prefix.column;
      emitter.lookupColumn = prefix.lookup;
      emitter.prefixAppend = prefix.append;
      if (failed(emitter.emitOperation(*forOp, false)))
        return failure();
      emitter.prefixScan = emitter.memoExp = nullptr;
      emitter.selectedColumn = emitter.lookupColumn = {};
      emitter.prefixAppend = nullptr;
    }
    os.unindent() << "\n} else {\n";
    os.indent();
  }
  GridRowCopy rowsCopy;
  const char *gridRows = std::getenv("CUDA2BANG_GRID_ROWS");
  if (gridRows && StringRef(gridRows) == "1" &&
      !emitter.shouldDeclareVariablesAtTop() && rowsCopy.match(forOp))
    return rowsCopy.emit(emitter, forOp);

  FloatTile floats;
  const char *floatOpt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
  if (floatOpt && StringRef(floatOpt) == "1" &&
      !emitter.shouldDeclareVariablesAtTop() && floats.match(forOp))
    return floats.emit(emitter, forOp);

  GatherWeightedSum gatherSum;
  bool gathered = floatOpt && StringRef(floatOpt) == "1" &&
                  !emitter.shouldDeclareVariablesAtTop() &&
                  gatherSum.match(forOp);
  if (gathered && failed(gatherSum.emit(emitter, forOp)))
    return failure();

  GuardedTile tile;
  const char *blockOpt = std::getenv("CUDA2BANG_TILE_THREADS");
  if (blockOpt && StringRef(blockOpt) == "1" &&
      !emitter.shouldDeclareVariablesAtTop() && tile.match(forOp))
    return tile.emit(emitter, forOp);

  StripedRow stripe;
  const char *rows = std::getenv("CUDA2BANG_STAGE_ROWS");
  // Staging owns the load/store emission for this loop. Other tile
  // strategies must not rewrite its body or its scalar fallback.
  bool staged = (!blockOpt || StringRef(blockOpt) != "1") &&
                (!floatOpt || StringRef(floatOpt) != "1") && rows &&
                StringRef(rows) == "1" && emitter.tileBuffers.empty() &&
                !emitter.shouldDeclareVariablesAtTop() && stripe.match(forOp);
  if (staged && failed(stripe.emit(emitter, forOp)))
    return failure();

  RectangularCopy rect;
  const char *rectOpt = std::getenv("CUDA2BANG_RECT_COPY");
  bool rectangular = rectOpt && StringRef(rectOpt) == "1" &&
                     !emitter.shouldDeclareVariablesAtTop() &&
                     rect.match(forOp);
  if (rectangular && failed(rect.emit(emitter)))
    return failure();

  SplitCopy copy;
  bool splitCopy = blockOpt && StringRef(blockOpt) == "1" &&
                   !emitter.shouldDeclareVariablesAtTop() && copy.match(forOp);
  if (splitCopy)
    copy.emit(emitter, forOp);

  FloatTile lanes;
  bool versioned = floatOpt && StringRef(floatOpt) == "1" &&
                   !emitter.shouldDeclareVariablesAtTop() &&
                   lanes.match(forOp, true);
  if (versioned && failed(lanes.emit(emitter, forOp)))
    return failure();

  StridedLaneMap stridedLanes;
  bool stridedVersioned = !versioned && floatOpt &&
                          StringRef(floatOpt) == "1" &&
                          !emitter.shouldDeclareVariablesAtTop() &&
                          stridedLanes.match(forOp);
  if (stridedVersioned && failed(stridedLanes.emit(emitter, forOp)))
    return failure();

  SeparablePlane2DMap sepPlane;
  if (!versioned && !stridedVersioned && floatOpt &&
      StringRef(floatOpt) == "1" && !emitter.shouldDeclareVariablesAtTop() &&
      sepPlane.match(forOp) && failed(sepPlane.emit(emitter, forOp)))
    return failure();

  UniformLaneVectorize uniformVec;
  bool uniformVectorized = !versioned && !stridedVersioned && floatOpt &&
                           StringRef(floatOpt) == "1" &&
                           !emitter.shouldDeclareVariablesAtTop() &&
                           uniformVec.matchLoop(forOp);
  if (uniformVectorized && failed(uniformVec.emitLoop(emitter, forOp)))
    return failure();

  ColumnReduction plan;
  const char *opt = std::getenv("CUDA2BANG_VECTORIZE_REDUCTIONS");
  bool vectorize = opt && StringRef(opt) == "1" &&
                   !emitter.shouldDeclareVariablesAtTop() && plan.match(forOp);
  if (vectorize && failed(plan.emit(emitter, forOp)))
    return failure();

  OperandRange operands = forOp.getInitArgs();
  Block::BlockArgListType iterArgs = forOp.getRegionIterArgs();
  Operation::result_range results = forOp.getResults();

  LinearMap linear;
  auto stageMap = std::getenv("CUDA2BANG_STAGE_MAP");
  bool mapped = stageMap && StringRef(stageMap) == "1" &&
                !emitter.shouldDeclareVariablesAtTop() && linear.match(forOp);
  if (mapped && failed(linear.emit(emitter, forOp)))
    return failure();
  auto genMoveNRam = [&](Value dst, Value src) -> LogicalResult {
    if (dst.getType() != src.getType())
      return failure();

    auto srcName = emitter.getOrCreateName(src);
    auto dstName = emitter.getOrCreateName(dst);
    if (srcName == dstName)
      return success();

    if (auto vecType = dyn_cast<VectorType>(dst.getType())) {
      os << "__memcpy(" << emitter.getOrCreateName(dst) << ", "
         << emitter.getOrCreateName(src) << ", " << vecType.getNumElements()
         << " * sizeof(";
      if (failed(emitter.emitType(forOp.getLoc(), vecType.getElementType())))
        return failure();

      os << "), NRAM2NRAM);";
      return success();
    }
    return failure();
  };

  if (!emitter.shouldDeclareVariablesAtTop()) {
    for (OpResult result : results) {
      if (result.use_empty() && !isa<VectorType>(result.getType()))
        continue;
      auto init = forOp.getInitArgs()[result.getResultNumber()];
      if (isa<VectorType>(result.getType()) && init.hasOneUse()) {
        // Reuse the nram buffer is init arg has only one use.
        emitter.createValueName(result, emitter.getOrCreateName(init));
        break;
      }

      if (failed(emitter.emitVariableDeclaration(result,
                                                 /*trailingSemicolon=*/true)))
        return failure();
    }
  }

  for (auto pair : llvm::zip(iterArgs, operands)) {
    auto iterArg = std::get<0>(pair);
    auto iterType = iterArg.getType();

    if (auto vecType = dyn_cast<VectorType>(iterType)) {
      auto iterVal = results[iterArg.getArgNumber() - 1];
      emitter.createValueName(
          iterArg,
          emitter.getOrCreateName(results[iterArg.getArgNumber() - 1]));
      if (failed(genMoveNRam(iterArg, std::get<1>(pair))))
        return failure();
    } else {
      if (failed(emitter.emitType(forOp.getLoc(), std::get<0>(pair).getType())))
        return failure();
      os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
      os << emitter.getOrCreateName(std::get<1>(pair)) << ";";
    }
    os << "\n";
  }

  if (forOp->hasAttr("cvmcc.unroll_stage"))
    os << "#pragma unroll\n";
  os << "for (";
  if (failed(
          emitter.emitType(forOp.getLoc(), forOp.getInductionVar().getType())))
    return failure();
  os << " ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " = ";
  os << emitter.getOrCreateName(forOp.getLowerBound());
  if (emitter.partitionedStage == forOp)
    os << " + taskIdY % laneGroups";
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " < ";
  os << emitter.getOrCreateName(forOp.getUpperBound());
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " += ";
  os << emitter.getOrCreateName(forOp.getStep());
  if (emitter.partitionedStage == forOp)
    os << " * laneGroups";
  os << ") {\n";
  os.indent();

  Region &forRegion = forOp.getRegion();
  auto regionOps = forRegion.getOps();

  // We skip the trailing yield op because this updates the result variables
  // of the for op in the generated code. Instead we update the iterArgs at
  // the end of a loop iteration and set the result variables after the for
  // loop.
  for (auto it = regionOps.begin(); std::next(it) != regionOps.end(); ++it) {
    if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
      return failure();
  }

  if (emitter.prefixAppend &&
      emitter.prefixAppend->getBlock() == forOp.getBody()) {
    auto idx = emitter.getOrCreateName(emitter.prefixAppend.getValue());
    os << "if ((uint32_t)" << idx << " < 4096) seen[" << idx << "] = 1;\n";
  }
  Operation *yieldOp = forRegion.getBlocks().front().getTerminator();
  // Copy yield operands into iterArgs at the end of a loop iteration.
  for (auto pair : llvm::zip(iterArgs, yieldOp->getOperands())) {
    BlockArgument iterArg = std::get<0>(pair);
    Value operand = std::get<1>(pair);
    if (auto vecType = dyn_cast<VectorType>(operand.getType())) {
      if (failed(genMoveNRam(iterArg, operand)))
        return failure();
      os << "\n";
    } else {
      os << emitter.getOrCreateName(iterArg) << " = "
         << emitter.getOrCreateName(operand) << ";\n";
    }
  }

  os.unindent() << "}";

  // Copy iterArgs into results after the for loop.
  for (auto pair : llvm::zip(results, iterArgs)) {
    OpResult result = std::get<0>(pair);
    BlockArgument iterArg = std::get<1>(pair);

    if (result.use_empty() || isa<VectorType>(iterArg.getType())) {
      os << "\n";
    } else {
      os << "\n"
         << emitter.getOrCreateName(result) << " = "
         << emitter.getOrCreateName(iterArg) << ";";
    }
  }

  if (mapped)
    os.unindent() << "\n}";
  if (cached)
    os.unindent() << "\n}";
  if (staged)
    os.unindent() << "\n}";
  if (rectangular)
    os.unindent() << "\n}";
  if (splitCopy)
    os.unindent() << "\n}";
  if (versioned) {
    os.unindent() << "\n}\n";
    os.unindent() << "}";
  }
  if (stridedVersioned) {
    os.unindent() << "\n}\n";
    os.unindent() << "}";
  }
  if (vectorize)
    os.unindent() << "\n}";
  if (gathered)
    os.unindent() << "\n}";
  if (uniformVectorized)
    os.unindent() << "\n}";
  return success();
}

// For a Y-batched contraction the coordinates, input offsets and
// optional empty-reduction guard are invariant. Sink the output loop
// past the guard if no other batched buffer is used by the epilogue.
static void findDotEpilogue(CppEmitter &e, ArrayRef<Value> batch) {
  if (!e.dotLoop || e.dotAxis != "Y" || batch.size() != 3)
    return;
  auto guard = dyn_cast<emitc::IfOp>(e.dotLoop->getParentOp());
  if (!guard || guard.getElseRegion().empty() ||
      e.dotLoop->getBlock() != &guard.getThenRegion().front())
    return;
  auto outer = dyn_cast<emitc::IfOp>(guard->getParentOp());
  auto assign = dyn_cast_or_null<emitc::AssignOp>(e.dotLoop->getNextNode());
  if (!outer || !outer.getElseRegion().empty() ||
      !isa<gpu::GPUFuncOp>(outer->getParentOp()) ||
      !isa<gpu::ReturnOp>(outer->getNextNode()) || !assign ||
      assign.getValue() != e.dotLoop->getResult(0) ||
      !assign.getVar().getDefiningOp<emitc::VariableOp>() ||
      !batch[0].hasOneUse())
    return;
  auto store = dyn_cast<memref::StoreOp>(*batch[0].getUsers().begin());
  if (!store || store->getBlock() != guard->getBlock() ||
      !guard->isBeforeInBlock(store))
    return;
  for (Value arg : batch.drop_front())
    if (!arg.hasOneUse() || !e.dotLoop->isAncestor(*arg.getUsers().begin()))
      return;
  e.dotEpilogue = guard;
  e.dotStore = store.getOperation();
  e.dotSum = assign.getVar();
  e.dotOutput = batch.front();
}

// Recognize a general dotAxis=="X" epilogue after dotLoop:
// optional bias add `if (bias != nullptr) acc = dotSum + bias[col*bs]`
// followed by `out[col*os] = (T)acc`. Enables bulk vector epilogue on dotLane==0.
static void findDotXEpilogue(CppEmitter &e, ArrayRef<Value> batch) {
  e.dotXEpilogue = {};
  if (!e.dotLoop || e.dotAxis != "X" || batch.empty())
    return;
  auto stripIdx = [](Value v) -> Value {
    while (Operation *op = v.getDefiningOp()) {
      if (!isa<arith::IndexCastOp, arith::ExtUIOp, arith::ExtSIOp,
               arith::TruncIOp, emitc::CastOp, UnrealizedConversionCastOp>(op) ||
          op->getNumOperands() != 1)
        break;
      v = op->getOperand(0);
    }
    return v;
  };
  auto isBlockIdX = [&](Value v) -> bool {
    v = stripIdx(v);
    auto bid = v.getDefiningOp<npu::BlockIdOp>();
    return bid && bid.getDimension() == "X";
  };
  auto extractStep = [&](Value idx, Value &step) -> bool {
    Value cur = stripIdx(idx);
    if (isBlockIdX(cur)) {
      step = Value();
      return true;
    }
    if (auto mul = cur.getDefiningOp<arith::MulIOp>()) {
      if (isBlockIdX(mul.getLhs())) {
        step = mul.getRhs();
        return true;
      }
      if (isBlockIdX(mul.getRhs())) {
        step = mul.getLhs();
        return true;
      }
    }
    return false;
  };

  Value dotSum = e.dotLoop->getResult(0);
  Value accVal = dotSum;
  Value biasMem, biasIdx, biasStep;
  memref::StoreOp outStore;
  for (Operation *op = e.dotLoop->getNextNode(); op && !isa<gpu::ReturnOp>(op);
       op = op->getNextNode()) {
    if (auto ifOp = dyn_cast<emitc::IfOp>(op)) {
      if (biasMem || ifOp.getElseRegion().empty())
        return;
      memref::LoadOp bLoad;
      emitc::AddOp bAdd;
      emitc::AssignOp thenAssign, elseAssign;
      for (Operation &sub : ifOp.getThenRegion().front().without_terminator()) {
        if (auto ld = dyn_cast<memref::LoadOp>(sub)) {
          if (bLoad || ld.getIndices().size() != 1)
            return;
          bLoad = ld;
        } else if (auto add = dyn_cast<emitc::AddOp>(sub)) {
          bAdd = add;
        } else if (auto as = dyn_cast<emitc::AssignOp>(sub)) {
          thenAssign = as;
        } else if (!isa<arith::ExtFOp>(sub)) {
          return;
        }
      }
      for (Operation &sub : ifOp.getElseRegion().front().without_terminator()) {
        if (auto as = dyn_cast<emitc::AssignOp>(sub))
          elseAssign = as;
        else
          return;
      }
      if (!bLoad || !bAdd || !thenAssign || !elseAssign ||
          thenAssign.getVar() != elseAssign.getVar() ||
          elseAssign.getValue() != dotSum ||
          thenAssign.getValue() != bAdd.getResult())
        return;
      if (bAdd.getOperand(0) != dotSum && bAdd.getOperand(1) != dotSum)
        return;
      if (!extractStep(bLoad.getIndices()[0], biasStep))
        return;
      biasMem = bLoad.getMemref();
      biasIdx = bLoad.getIndices()[0];
      accVal = thenAssign.getVar();
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (outStore || st.getIndices().size() != 1 || st.getMemRef() != batch[0])
        return;
      Value v = st.getValue();
      if (auto tr = v.getDefiningOp<arith::TruncFOp>())
        v = tr.getIn();
      if (v != accVal)
        return;
      outStore = st;
    } else if (!isa<emitc::LiteralOp, emitc::ConstantOp, emitc::VariableOp,
                    emitc::CmpOp, arith::CmpIOp, arith::TruncFOp,
                    emitc::CastOp, LLVM::ZeroOp, LLVM::ICmpOp,
                    UnrealizedConversionCastOp>(op)) {
      return;
    }
  }
  if (!outStore)
    return;
  Value outStep;
  if (!extractStep(outStore.getIndices()[0], outStep))
    return;
  e.dotXEpilogue = {outStore.getMemRef(), outStore.getIndices()[0], outStep,
                    biasMem, biasIdx, biasStep, true};
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::IfOp ifOp) {
  raw_indented_ostream &os = emitter.ostream();

  // Helper function to emit all ops except the last one, expected to be
  // emitc::yield.
  auto emitAllExceptLast = [&emitter, &os](Region &region) {
    auto savedCache = emitter.tileReadCache;
    bool epilogue = false;
    Region::OpIterator it = region.op_begin(), end = region.op_end();
    for (; std::next(it) != end; ++it) {
      if (emitter.memoExp == &*it) {
        auto index = emitter.getOrCreateName(emitter.selectedColumn);
        auto exp = cast<emitc::CallOp>(*it);
        auto div = cast<emitc::DivOp>(*++it);
        os << "if (!valid[" << index << "]) {\n"
           << "  scores[" << index << "] = __cn_scalar_exp_f32("
           << emitter.getOrCreateName(exp->getOperand(0)) << ") / "
           << emitter.getOrCreateName(div->getOperand(1)) << ";\n"
           << "  valid[" << index << "] = 1;\n}\n";
        emitter.createValueName(div->getResult(0),
                                ("scores[" + index + "]").str());
        continue;
      }
      if (emitter.fuseZ && emitter.dotStore == &*it) {
        auto st = cast<memref::StoreOp>(*it);
        Type outTy = cast<MemRefType>(st.getMemRef().getType()).getElementType();
        os << "if (dotMatmulDone) {\n";
        os.indent();
        os << "auto *out_dst = " << emitter.getOrCreateName(st.getMemRef())
           << " + " << emitter.getOrCreateName(st.getIndices()[0]) << ";\n";
        if (outTy.isF32()) {
          os << "if (dotGroup == 64 && plane_stride_0 == 64) __memcpy(out_dst, dotMatmulOut, (uint32_t)(planesZ * 64) * sizeof(float), NRAM2GDRAM);\n"
             << "else __memcpy(out_dst, dotMatmulOut, (uint32_t)dotGroup * sizeof(float), NRAM2GDRAM, (uint32_t)(plane_stride_0 * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(planesZ - 1));\n";
        } else {
          os << "__nram__ " << (outTy.isF16() ? "half" : "__bang_bfloat16")
             << " dotOutPk[32 * 64];\n"
             << (outTy.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
             << "(dotOutPk, dotMatmulOut, (uint32_t)(planesZ * 64));\n"
             << "if (dotGroup == 64 && plane_stride_0 == 64) __memcpy(out_dst, dotOutPk, (uint32_t)(planesZ * 64) * sizeof(*out_dst), NRAM2GDRAM);\n"
             << "else __memcpy(out_dst, dotOutPk, (uint32_t)dotGroup * sizeof(*out_dst), NRAM2GDRAM, (uint32_t)(plane_stride_0 * (int64_t)sizeof(*out_dst)), 64 * sizeof(*out_dst), (uint32_t)(planesZ - 1));\n";
        }
        os << "break;\n";
        os.unindent() << "}\n";
      }
      if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
        return failure();
      if (emitter.dotEpilogue == &*it) {
        epilogue = true;
        os << "for (int lane = 0; lane < dotGroup; ++lane) {\n";
        os.indent();
        os << "if (lane) {\n  " << emitter.getOrCreateName(emitter.dotSum)
           << " = dotResults[lane];\n  "
           << emitter.getOrCreateName(emitter.dotOutput)
           << " += batch_stride_0;\n}\n";
      }
    }
    if (epilogue)
      os.unindent() << "}\n";
    emitter.tileReadCache = std::move(savedCache);
    assert(isa<emitc::YieldOp>(*it) &&
           "Expected last operation in the region to be emitc::yield");
    return success();
  };

  os << "if (";
  if (failed(emitter.emitOperands(*ifOp.getOperation())))
    return failure();
  os << ") {\n";
  os.indent();
  if (failed(emitAllExceptLast(ifOp.getThenRegion())))
    return failure();
  os.unindent() << "}";

  Region &elseRegion = ifOp.getElseRegion();
  if (!elseRegion.empty()) {
    os << " else {\n";
    os.indent();
    if (failed(emitAllExceptLast(elseRegion)))
      return failure();
    os.unindent() << "}";
  }

  return success();
}

// Recognize a grid-stride map of (row_scale * col_scale) * matrix plus
// an optional matrix. The layout fields are invariant and buffers disjoint.
// Use one task per row, retaining the scalar loop for irregular columns.
struct ScaledRows {
  Value rows, cols, sa, sb, cr, cc, br, bc, enabled;
  memref::LoadOp a, b, x, bias;
  memref::StoreOp dst;
  bool match(scf::WhileOp loop) {
    if (loop.getInits().size() != 1 || loop.getNumResults() != 1 ||
        !loop->use_empty())
      return false;
    auto outside = [&](Value v) { return loop.isDefinedOutsideOfLoop(v); };
    auto field = [&](Value v) -> Value {
      auto load = v.getDefiningOp<LLVM::LoadOp>();
      if (!load || load.getVolatile_() || !v.getType().isInteger(64))
        return {};
      Value ptr = load.getAddr();
      if (outside(ptr))
        return ptr;
      auto gep = ptr.getDefiningOp<LLVM::GEPOp>();
      if (!gep || gep->getNumOperands() != 1 || !outside(gep.getBase()))
        return {};
      return ptr;
    };
    auto strip = GridRowCopy::strip;
    auto grid = [&](Value v) -> Value {
      auto mul = v.getDefiningOp<arith::MulIOp>();
      if (!mul || !matchPattern(strip(mul.getRhs()), m_One()))
        return {};
      return strip(mul.getLhs());
    };
    auto id = grid(loop.getInits()[0]);
    if (!id || !id.getDefiningOp<npu::BlockIdOp>() ||
        id.getDefiningOp<npu::BlockIdOp>().getDimension() != "X")
      return false;
    auto cond = loop.getConditionOp();
    auto cmp = cond.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult ||
        cmp.getLhs() != loop.getBeforeArguments()[0] ||
        cond.getArgs()[0] != cmp.getLhs())
      return false;
    auto count = cmp.getRhs().getDefiningOp<arith::MulIOp>();
    if (!count || !(rows = field(count.getLhs())) ||
        !(cols = field(count.getRhs())) || !outside(rows) || !outside(cols))
      return false;
    auto &body = loop.getAfter().front();
    Value i = loop.getAfterArguments()[0];
    auto next =
        body.getTerminator()->getOperand(0).getDefiningOp<arith::AddIOp>();
    if (!next || next.getLhs() != i)
      return false;
    auto step = grid(next.getRhs());
    if (!step || !step.getDefiningOp<npu::BlockNumOp>() ||
        step.getDefiningOp<npu::BlockNumOp>().getDimension() != "X")
      return false;
    auto divs = body.getOps<arith::DivUIOp>();
    if (!llvm::hasSingleElement(divs))
      return false;
    auto r = *divs.begin();
    if (r.getLhs() != i || field(r.getRhs()) != cols)
      return false;
    auto subs = body.getOps<arith::SubIOp>();
    if (!llvm::hasSingleElement(subs))
      return false;
    auto c = *subs.begin();
    auto prod = c.getRhs().getDefiningOp<arith::MulIOp>();
    if (c.getLhs() != i || !prod || prod.getLhs() != r ||
        prod.getRhs() != r.getRhs())
      return false;
    auto scaled = [&](Value v, Value axis) -> Value {
      auto mul = strip(v).getDefiningOp<arith::MulIOp>();
      if (!mul || mul.getLhs() != axis)
        return {};
      return field(mul.getRhs());
    };
    auto address = [&](Value v, Value &row, Value &col) {
      auto add = strip(v).getDefiningOp<arith::AddIOp>();
      return add && (row = scaled(add.getLhs(), r)) &&
             (col = scaled(add.getRhs(), c));
    };
    auto stores = body.getOps<memref::StoreOp>();
    auto branches = body.getOps<emitc::IfOp>();
    if (!llvm::hasSingleElement(stores) || !llvm::hasSingleElement(branches))
      return false;
    dst = *stores.begin();
    auto branch = *branches.begin();
    enabled = branch->getOperand(0);
    if (!outside(enabled) || branch.getElseRegion().empty() ||
        !outside(dst.getMemRef()) || dst.getIndices().size() != 1 ||
        !dst.getMemRefType().getLayout().isIdentity() ||
        !address(dst.getIndices()[0], cr, cc))
      return false;
    Value y = dst.getValue();
    Type ty = y.getType();
    if (!ty.isF32()) {
      auto trunc = y.getDefiningOp<arith::TruncFOp>();
      if (!trunc || !(ty.isF16() || ty.isBF16()))
        return false;
      y = trunc.getIn();
    }
    auto arm = [&](Region &region) -> Value {
      auto assign = dyn_cast_or_null<emitc::AssignOp>(
          region.front().getTerminator()->getPrevNode());
      if (!assign || assign.getVar() != y)
        return {};
      return assign.getValue();
    };
    auto yes = arm(branch.getThenRegion()), no = arm(branch.getElseRegion());
    if (!yes || !no || !y.getDefiningOp<emitc::VariableOp>() ||
        !y.getType().isF32() || llvm::range_size(y.getUses()) != 3)
      return false;
    auto sum = yes.getDefiningOp<emitc::AddOp>();
    auto mul = no.getDefiningOp<emitc::MulOp>();
    if (!sum || !mul || sum->getOperand(0) != no)
      return false;
    auto factors = mul->getOperand(0).getDefiningOp<emitc::MulOp>();
    if (!factors)
      return false;
    auto extra = sum->getOperand(1);
    if (auto ext = extra.getDefiningOp<arith::ExtFOp>())
      extra = ext.getIn();
    a = factors->getOperand(0).getDefiningOp<memref::LoadOp>();
    b = factors->getOperand(1).getDefiningOp<memref::LoadOp>();
    x = mul->getOperand(1).getDefiningOp<memref::LoadOp>();
    bias = extra.getDefiningOp<memref::LoadOp>();
    for (auto load : {a, b, x, bias})
      if (!load || !outside(load.getMemref()) ||
          load.getIndices().size() != 1 ||
          !load.getMemRefType().getLayout().isIdentity() ||
          load.getType() != (load == bias ? ty : y.getType()))
        return false;
    if (strip(x.getIndices()[0]) != i || !(sa = scaled(a.getIndices()[0], r)) ||
        !(sb = scaled(b.getIndices()[0], c)) ||
        !address(bias.getIndices()[0], br, bc))
      return false;
    if (bias->getBlock() != &branch.getThenRegion().front() ||
        a->getBlock() != &body || b->getBlock() != &body ||
        x->getBlock() != &body)
      return false;
    auto bad = loop.walk([&](Operation *op) {
      if (auto load = dyn_cast<LLVM::LoadOp>(op))
        return field(load.getResult()) ? WalkResult::advance()
                                       : WalkResult::interrupt();
      if (op == loop || op == dst || op == a || op == b || op == x ||
          op == bias || op == branch || op == sum || op == mul ||
          op == factors ||
          op == branch.getThenRegion().front().getTerminator()->getPrevNode() ||
          op == branch.getElseRegion().front().getTerminator()->getPrevNode() ||
          isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::IndexCastOp,
              arith::CmpIOp, arith::DivUIOp, arith::ExtFOp, arith::TruncFOp,
              emitc::VariableOp, emitc::YieldOp, LLVM::GEPOp, scf::ConditionOp,
              scf::YieldOp>(op))
        return WalkResult::advance();
      return WalkResult::interrupt();
    });
    return !bad.wasInterrupted();
  }

  LogicalResult emit(CppEmitter &e, scf::WhileOp loop) {
    CppEmitter::Scope scope(e);
    auto &os = e.ostream();
    auto name = [&](Value v) { return e.getOrCreateName(v); };
    for (Value ptr : {cr, cc, sa, sb, br, bc}) {
      if (!loop.isDefinedOutsideOfLoop(ptr) && !e.hasValueInScope(ptr) &&
          failed(e.emitOperation(*ptr.getDefiningOp(), true)))
        return failure();
    }
    auto field = [&](Value ptr) {
      return ("*(const int64_t*)" + name(ptr)).str();
    };
    auto ty = dst.getValue().getType();
    os << "if (" << field(cols) << " > 0 && " << field(cols) << " <= 4096 && "
       << field(sb) << " == 1 && " << field(cc) << " == 1 && (!"
       << name(enabled) << " || " << field(bc) << " == 1)) {\n";
    os.indent() << "size_t n = " << field(cols) << ", padded = (n+63)/64*64;\n"
                << "__nram__ float scales[4096], data[4096], tmp[4096];\n";
    if (!ty.isF32())
      os << "__nram__ " << (ty.isF16() ? "half" : "__bang_bfloat16")
         << " packed[4096];\n";
    os << "for (int64_t row=taskIdX; row<" << field(rows)
       << "; row+=taskDimX) {\n";
    os.indent() << "if (row==taskIdX) __memcpy(scales, " << name(b.getMemref())
                << ", n*sizeof(float), GDRAM2NRAM);\n"
                << "float factor = " << name(a.getMemref()) << "[row * "
                << field(sa) << "];\n"
                << "__memcpy(data, " << name(x.getMemref())
                << " + row*n, n*sizeof(float), GDRAM2NRAM);\n"
                << "__bang_mul_scalar(tmp, scales, factor, padded);\n"
                << "__bang_mul(data, tmp, data, padded);\n"
                << "if (" << name(enabled) << ") {\n";
    StringRef buf = ty.isF32() ? "tmp" : "packed";
    os.indent() << "__memcpy(" << buf << ", " << name(bias.getMemref())
                << " + row * " << field(br) << ", n*sizeof(" << buf
                << "[0]), GDRAM2NRAM);\n";
    if (!ty.isF32())
      os << (ty.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
         << "(tmp, packed, padded);\n";
    os << "__bang_add(data, data, tmp, padded);\n";
    os.unindent() << "}\n";
    if (!ty.isF32())
      os << (ty.isF16() ? "__bang_float2half" : "__bang_float2bfloat16")
         << "(packed, data, padded);\n";
    os << "__memcpy(" << name(dst.getMemRef()) << " + row * " << field(cr)
       << ", " << (ty.isF32() ? "data" : "packed") << ", n*sizeof(" << buf
       << "[0]), NRAM2GDRAM);\n";
    os.unindent() << "}\n";
    os.unindent() << "} else {\n";
    os.indent();
    return success();
  }
};

// An index-only descending XOR arg reduction has a total winner if no
// score is NaN. Recognize both tie directions. Equal keys may have opposite
// signed zeroes, so never substitute a broadcast when scores escape.
struct WarpArg {
  Value scores, keys, winner, distance;
  unsigned width;
  bool maximum, lowKey;

  bool match(scf::WhileOp loop) {
    Block &pre = loop.getBefore().front(), &step = loop.getAfter().front();
    if (loop.getNumOperands() || loop.getNumResults() ||
        pre.getOperations().size() != 5 || step.getOperations().size() != 5)
      return false;
    auto count = dyn_cast<memref::LoadOp>(pre.front());
    auto d = dyn_cast<memref::LoadOp>(step.front());
    if (!count || !count->hasAttr("cvmcc.uniform_distance") || !d)
      return false;
    auto test = dyn_cast<scf::ForOp>(count->getNextNode()->getNextNode());
    auto half = dyn_cast<arith::DivSIOp>(d->getNextNode());
    auto work = dyn_cast<scf::ForOp>(d->getNextNode()->getNextNode());
    auto flag = dyn_cast<memref::LoadOp>(pre.getTerminator()->getPrevNode());
    APInt n, k;
    if (!test || !half || !work || !flag || half.getLhs() != d ||
        !matchPattern(half.getRhs(), m_ConstantInt(&k)) || k != 2 ||
        !matchPattern(work.getUpperBound(), m_ConstantInt(&n)) ||
        !n.isPowerOf2() || n.getZExtValue() < 2 || n.getZExtValue() > 32 ||
        test.getBody()->getOperations().size() != 8 ||
        cast<scf::ConditionOp>(pre.back()).getCondition() != flag ||
        llvm::range_size(flag.getMemref().getUses()) != 2)
      return false;
    distance = count.getMemref();
    width = n.getZExtValue();
    auto local = [&](Value v, int rank = 1) {
      auto mem = cast<MemRefType>(v.getType());
      auto ptr = v.getDefiningOp<UnrealizedConversionCastOp>();
      return mem.getRank() == rank && mem.getMemorySpaceAsInt() == 5 &&
             (!rank || mem.getDimSize(0) == width) &&
             mem.getLayout().isIdentity() && ptr &&
             ptr->getNumOperands() == 1 && ptr->getNumResults() == 1 &&
             ptr->getOperand(0).hasOneUse() &&
             ptr->getOperand(0).getDefiningOp<npu::AllocaOp>();
    };
    auto *first = &test.getBody()->front();
    auto cmp = dyn_cast<arith::CmpIOp>(first->getNextNode()->getNextNode());
    auto lane = dyn_cast<arith::CmpIOp>(
        first->getNextNode()->getNextNode()->getNextNode());
    auto guard = dyn_cast<emitc::IfOp>(*std::next(test.getBody()->begin(), 4));
    if (!cmp || !lane || !guard || !local(flag.getMemref(), 0) ||
        cmp.getPredicate() != arith::CmpIPredicate::sgt ||
        cmp.getLhs() != count || !matchPattern(cmp.getRhs(), m_Zero()) ||
        lane.getPredicate() != arith::CmpIPredicate::eq ||
        lane.getLhs() != test.getInductionVar() ||
        !matchPattern(lane.getRhs(), m_Zero()) ||
        guard->getOperand(0) != lane || !guard.getElseRegion().empty() ||
        guard.getThenRegion().front().getOperations().size() != 2)
      return false;
    auto set = dyn_cast<memref::StoreOp>(guard.getThenRegion().front().front());
    if (!set || set.getMemref() != flag.getMemref() || set.getValue() != cmp)
      return false;

    Value peer, condition, sa, sb, ka, kb;
    for (auto &op : work.getBody()->without_terminator()) {
      if (isa<arith::CmpFOp, arith::CmpIOp, arith::SelectOp, arith::AndIOp,
              arith::OrIOp, arith::XOrIOp, arith::IndexCastOp, memref::LoadOp>(
              op))
        continue;
      auto store = dyn_cast<memref::StoreOp>(op);
      if (!store || !local(store.getMemref()) ||
          store.getIndices()[0] != work.getInductionVar())
        return false;
      auto pick = store.getValue().getDefiningOp<arith::SelectOp>();
      if (!pick || (condition && pick.getCondition() != condition))
        return false;
      condition = pick.getCondition();
      auto a = pick.getFalseValue().getDefiningOp<memref::LoadOp>();
      auto b = pick.getTrueValue().getDefiningOp<memref::LoadOp>();
      if (!a || !b || !local(a.getMemref()) || a.getMemref() != b.getMemref() ||
          a.getIndices()[0] != work.getInductionVar() ||
          !b->hasAttr("cvmcc.local_xor") || (peer && peer != b.getIndices()[0]))
        return false;
      peer = b.getIndices()[0];
      if (a.getType().isF32() && !scores) {
        scores = store.getMemref();
        sa = a;
        sb = b;
      } else if (a.getType().isInteger(32) && !keys) {
        keys = store.getMemref();
        winner = a.getMemref();
        ka = a;
        kb = b;
      } else
        return false;
      memref::StoreOp copy;
      for (auto *user : a.getMemref().getUsers()) {
        if (user == a || user == b)
          continue;
        if (user->getBlock() == test.getBody() && !copy &&
            isa<memref::StoreOp>(user))
          copy = cast<memref::StoreOp>(user);
        else if (a.getMemref() != winner || !isa<memref::LoadOp>(user) ||
                 loop->isAncestor(user))
          return false;
      }
      if (!copy || copy.getIndices()[0] != test.getInductionVar())
        return false;
      auto input = copy.getValue().getDefiningOp<memref::LoadOp>();
      if (!input || input->getBlock() != test.getBody() ||
          input.getMemref() != store.getMemref() ||
          input.getIndices()[0] != test.getInductionVar())
        return false;
      for (auto *user : store.getMemref().getUsers())
        if (user != input && user != store &&
            (loop->isAncestor(user) || !isa<memref::StoreOp>(user)))
          return false;
    }
    if (!scores || !keys ||
        llvm::range_size(work.getBody()->getOps<memref::LoadOp>()) != 4)
      return false;
    auto idx = peer.getDefiningOp<arith::IndexCastOp>();
    if (!idx)
      return false;
    auto x = idx.getIn().getDefiningOp<arith::XOrIOp>();
    if (!x)
      return false;
    auto self = x.getLhs().getDefiningOp<arith::IndexCastOp>();
    auto safe = x.getRhs().getDefiningOp<arith::SelectOp>();
    if (!self || self.getIn() != work.getInductionVar() || !safe ||
        safe.getTrueValue() != d)
      return false;
    auto check = safe.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!check || check.getPredicate() != arith::CmpIPredicate::ult ||
        check.getLhs() != d ||
        !matchPattern(check.getRhs(), m_ConstantInt(&k)) ||
        k.getZExtValue() < width)
      return false;
    auto either = condition.getDefiningOp<arith::OrIOp>();
    if (!either)
      return false;
    auto gt = either.getLhs().getDefiningOp<arith::CmpFOp>();
    auto rest = either.getRhs().getDefiningOp<arith::AndIOp>();
    if (!gt || !rest || gt.getPredicate() != arith::CmpFPredicate::OGT)
      return false;
    auto neg = rest.getLhs().getDefiningOp<arith::XOrIOp>();
    auto tie = rest.getRhs().getDefiningOp<arith::AndIOp>();
    if (!neg || neg.getLhs() != gt || !matchPattern(neg.getRhs(), m_One()) ||
        !tie)
      return false;
    auto eq = tie.getLhs().getDefiningOp<arith::CmpFOp>();
    auto order = tie.getRhs().getDefiningOp<arith::CmpIOp>();
    maximum = gt.getLhs() == sb && gt.getRhs() == sa;
    if ((!maximum && !(gt.getLhs() == sa && gt.getRhs() == sb)) || !eq ||
        eq.getPredicate() != arith::CmpFPredicate::OEQ || eq.getLhs() != sb ||
        eq.getRhs() != sa || !order || order.getLhs() != kb ||
        order.getRhs() != ka)
      return false;
    lowKey = order.getPredicate() == arith::CmpIPredicate::slt;
    return lowKey || order.getPredicate() == arith::CmpIPredicate::sgt;
  }

  void emit(CppEmitter &emitter) {
    auto &os = emitter.ostream();
    auto name = [&](Value v) { return emitter.getOrCreateName(v); };
    os << "{ // ordered XOR arg reduction\n";
    os.indent() << "bool ordered = " << name(distance) << "[0] == " << width / 2
                << ";\n"
                << "float best = " << name(scores)
                << "[0];\nint key = " << name(keys) << "[0];\n"
                << "for (int i=0; i<" << width << "; ++i) {\n";
    os.indent() << "float v = " << name(scores) << "[i]; int k = " << name(keys)
                << "[i];\n"
                << "unsigned bits; __builtin_memcpy(&bits, &v, 4);\n"
                << "ordered &= (bits & 0x7fffffffU) <= 0x7f800000U;\n"
                << "bool take = v " << (maximum ? ">" : "<")
                << " best || (v == best && k " << (lowKey ? "<" : ">")
                << " key);\n"
                << "key = take ? k : key; best = take ? v : best;\n";
    os.unindent() << "}\nif (ordered) {\n";
    os.indent() << "for (int i=0; i<" << width << "; ++i) " << name(winner)
                << "[i]=key;\n";
    os.unindent() << "} else {\n";
    os.indent();
  }
};

//FIXME(wcao): This printer may only work for non-vectorized code.
static LogicalResult printOperation(CppEmitter &emitter,
                                    scf::WhileOp whileOp) {
  auto &os = emitter.ostream();

  WarpArg arg;
  bool ordered = !emitter.shouldDeclareVariablesAtTop() && arg.match(whileOp);
  if (ordered)
    arg.emit(emitter);
  ScaledRows scales;
  auto opt = std::getenv("CUDA2BANG_STAGE_MAP");
  bool scaled = opt && StringRef(opt) == "1" &&
                !emitter.shouldDeclareVariablesAtTop() && scales.match(whileOp);
  if (scaled && failed(scales.emit(emitter, whileOp)))
    return failure();
  OperandRange operands = whileOp.getInits();
  Block::BlockArgListType iterArgs = whileOp.getBeforeArguments();
  Block::BlockArgListType bodyIterArgs = whileOp.getAfterArguments();
  Operation::result_range results = whileOp.getResults();

  if (!emitter.shouldDeclareVariablesAtTop()) {
    for (OpResult result : results) {
    if (failed(emitter.emitVariableDeclaration(result, true)))
      return failure();
    }
  }

  for (auto pair : llvm::zip(iterArgs, operands)) {
    if (failed(emitter.emitType(whileOp.getLoc(), std::get<0>(pair).getType())))
      return failure();

    os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    os << emitter.getOrCreateName(std::get<1>(pair)) << ";";
    os << "\n";
  }

  os << "while (true) {\n";
  os.indent();

  Region &beforeRegion = whileOp.getBefore();
  auto regionOps = beforeRegion.getOps();

  for (auto it = regionOps.begin(); std::next(it) != regionOps.end(); ++it) {
    bool trailingSemicolon = !isa<scf::ForOp, scf::IfOp, scf::WhileOp>(*it);
    if (failed(emitter.emitOperation(*it, trailingSemicolon)))
      return failure();
  }

  auto condOp = dyn_cast_or_null<scf::ConditionOp>(
  beforeRegion.getBlocks().front().getTerminator());
  assert(condOp && "'do-while' like loops are not supported!");

  // scf.while returns the values forwarded by the failing condition.
  // They may be permuted, recomputed, or differ in arity from the inits.
  os << "if (!" << emitter.getOrCreateName(condOp.getCondition()) << ") {\n";
  os.indent();
  for (auto [result, value] : llvm::zip(results, condOp.getArgs()))
    os << emitter.getOrCreateName(result) << " = "
       << emitter.getOrCreateName(value) << ";\n";
  os << "break;\n";
  os.unindent() << "}\n";

  for (auto pair : llvm::zip(bodyIterArgs, condOp.getArgs())) {
    if (failed(emitter.emitType(whileOp.getLoc(), std::get<0>(pair).getType())))
      return failure();

    os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
    os << emitter.getOrCreateName(std::get<1>(pair)) << ";";
    os << "\n";
  }

  Region &afterRegion = whileOp.getAfter();
  regionOps = afterRegion.getOps();

  for (auto it = regionOps.begin(); std::next(it) != regionOps.end(); ++it) {
    bool trailingSemicolon = !isa<scf::ForOp, scf::IfOp, scf::WhileOp>(*it);
    if (failed(emitter.emitOperation(*it, trailingSemicolon)))
      return failure();
  }

  Operation *yieldOp = afterRegion.getBlocks().front().getTerminator();
  // Copy yield operands into iterArgs at the end of a loop iteration.
  for (auto pair : llvm::zip(iterArgs, yieldOp->getOperands())) {
    BlockArgument iterArg = std::get<0>(pair);
    Value operand = std::get<1>(pair);
    os << emitter.getOrCreateName(iterArg) << " = "
       << emitter.getOrCreateName(operand) << ";\n";
  }

  os.unindent() << "}";

  if (ordered) {
    os.unindent() << "\n}\n";
    os.unindent() << "}";
  }
  if (scaled)
    os.unindent() << "\n}";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, scf::YieldOp yieldOp) {
  raw_ostream &os = emitter.ostream();
  Operation &parentOp = *yieldOp.getOperation()->getParentOp();

  if (yieldOp.getNumOperands() != parentOp.getNumResults()) {
    return yieldOp.emitError("number of operands does not to match the number "
                             "of the parent op's results");
  }

  if (failed(interleaveWithError(
          llvm::zip(parentOp.getResults(), yieldOp.getOperands()),
          [&](auto pair) -> LogicalResult {
            auto result = std::get<0>(pair);
            auto operand = std::get<1>(pair);
            os << emitter.getOrCreateName(result) << " = ";

            if (!emitter.hasValueInScope(operand))
              return yieldOp.emitError("operand value not in scope");
            os << emitter.getOrCreateName(operand);
            return success();
          },
          [&]() { os << ";\n"; })))
    return failure();

  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    func::ReturnOp returnOp) {
  raw_ostream &os = emitter.ostream();
  os << "return";
  switch (returnOp.getNumOperands()) {
  case 0:
    return success();
  case 1:
    os << " " << emitter.getOrCreateName(returnOp.getOperand(0));
    return success(emitter.hasValueInScope(returnOp.getOperand(0)));
  default:
    os << " std::make_tuple(";
    if (failed(emitter.emitOperandsAndAttributes(*returnOp.getOperation())))
      return failure();
    os << ")";
    return success();
  }
}

static LogicalResult printOperation(CppEmitter &emitter, ModuleOp moduleOp) {
  CppEmitter::Scope scope(emitter);

  for (Operation &op : moduleOp) {
    if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
      return failure();
  }
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    gpu::GPUModuleOp gpuModuleOp) {
  CppEmitter::Scope scope(emitter);
  emitter.ostream() << "#include <bang.h>\n";
  // A function-local template specialization has no usable C++ name
  // after LLVM lowering. Its copies and GEPs only need ABI storage.
  // Never change an aggregate exposed in a kernel signature.
  emitter.localAggregates.clear();
  llvm::DenseSet<Type> exposed;
  gpuModuleOp.walk([&](gpu::GPUFuncOp fn) {
    for (auto arg : fn.getArguments()) {
      Type type = arg.getType();
      if (auto ref = dyn_cast<MemRefType>(type))
        type = ref.getElementType();
      exposed.insert(type);
    }
  });
  DataLayout layout(gpuModuleOp->getParentOfType<ModuleOp>());
  auto registerLocal = [&](Type type) {
    auto st = dyn_cast<LLVM::LLVMStructType>(type);
    if (!st || !st.isIdentified() || exposed.contains(st) ||
        !st.getName().contains("struct.") || st.getBody().empty())
      return;
    emitter.localAggregates[st] =
        "CvmccStorage<" + std::to_string(layout.getTypeSize(st)) + ", " +
        std::to_string(layout.getTypeABIAlignment(st)) + ">";
  };
  gpuModuleOp.walk([&](memref::LoadOp load) { registerLocal(load.getType()); });
  // Scalar replacement can remove the last whole-record load while
  // field-only accesses to other instances of the same type remain.
  gpuModuleOp.walk([&](UnrealizedConversionCastOp castOp) {
    for (Type type : castOp->getResultTypes())
      if (auto ref = dyn_cast<MemRefType>(type))
        if (ref.getMemorySpaceAsInt() == 5)
          registerLocal(ref.getElementType());
  });
  // CUDA vector structs can occur only as GEP element types.
  gpuModuleOp.walk([&](LLVM::GEPOp gep) {
    if (!gep.getElemType()) return;
    auto st = dyn_cast<LLVM::LLVMStructType>(*gep.getElemType());
    if (!st || !st.isIdentified() || exposed.contains(st)) return;
    auto name = st.getName().split("struct.").second;
    if (name == "ulonglong2" || name == "uint2" || name == "uint4" ||
        name == "float4" || name == "int4" || name == "float2" ||
        name == "int2" || name == "__Bits") {
      auto bytes = layout.getTypeSize(st);
      emitter.localAggregates[st] = "CvmccStorage<" + std::to_string(bytes) +
                                    ", " + std::to_string(bytes) + ">";
    }
  });
  if (!emitter.localAggregates.empty())
    emitter.ostream() << "#ifndef CVMCC_LOCAL_STORAGE\n"
                      << "#define CVMCC_LOCAL_STORAGE\n"
                      << "template<int N, int A> struct alignas(A) CvmccStorage "
                         "{ unsigned char data[N]; };\n#endif\n";
  // Lambda closures have no source-level type name in the generated TU.
  // Reference-only closures are copied as an aggregate of pointer slots.
  auto captures = gpuModuleOp.walk([](memref::LoadOp load) {
    auto st = dyn_cast<LLVM::LLVMStructType>(load.getType());
    if (st && st.isIdentified() && st.getName().contains("class.anon"))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (captures.wasInterrupted())
    emitter.ostream() << "#ifndef CVMCC_REFERENCE_CLOSURE\n"
                      << "#define CVMCC_REFERENCE_CLOSURE\n"
                      << "template<int N> struct CvmccClosure { void *refs[N]; };\n"
                      << "#endif\n";
  for (Operation &op : gpuModuleOp) {
    if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
      return failure();
  }
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter,
                                    func::FuncOp functionOp) {
  // External declarations have no body. Device builtins are resolved at calls.
  if (functionOp.isExternal())
    return success();
  // We need to declare variables at top if the function has multiple blocks.
  if (!emitter.shouldDeclareVariablesAtTop() &&
      functionOp.getBlocks().size() > 1) {
    return functionOp.emitOpError(
        "with multiple blocks needs variables declared at top");
  }

  CppEmitter::Scope scope(emitter);
  raw_indented_ostream &os = emitter.ostream();
  if (failed(emitter.emitTypes(functionOp.getLoc(),
                               functionOp.getFunctionType().getResults())))
    return failure();
  os << " " << functionOp.getName();

  os << "(";
  if (failed(interleaveCommaWithError(
          functionOp.getArguments(), os,
          [&](BlockArgument arg) -> LogicalResult {
            if (failed(emitter.emitType(functionOp.getLoc(), arg.getType())))
              return failure();
            os << " " << emitter.getOrCreateName(arg);
            return success();
          })))
    return failure();
  os << ") {\n";
  os.indent();
  if (emitter.shouldDeclareVariablesAtTop()) {
    // Declare all variables that hold op results including those from nested
    // regions.
    WalkResult result =
        functionOp.walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
          for (OpResult result : op->getResults()) {
            if (failed(emitter.emitVariableDeclaration(
                    result, /*trailingSemicolon=*/true))) {
              return WalkResult(
                  op->emitError("unable to declare result variable for op"));
            }
          }
          return WalkResult::advance();
        });
    if (result.wasInterrupted())
      return failure();
  }

  Region::BlockListType &blocks = functionOp.getBlocks();
  // Create label names for basic blocks.
  for (Block &block : blocks) {
    emitter.getOrCreateName(block);
  }

  // Declare variables for basic block arguments.
  for (Block &block : llvm::drop_begin(blocks)) {
    for (BlockArgument &arg : block.getArguments()) {
      if (emitter.hasValueInScope(arg))
        return functionOp.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
      if (failed(
              emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
        return failure();
      }
      os << " " << emitter.getOrCreateName(arg) << ";\n";
    }
  }

  for (Block &block : blocks) {
    // Only print a label if the block has predecessors.
    if (!block.hasNoPredecessors()) {
      if (failed(emitter.emitLabel(block)))
        return failure();
    }
    for (Operation &op : block.getOperations()) {
      // When generating code for an emitc.if or cf.cond_br op no semicolon
      // needs to be printed after the closing brace.
      // When generating code for an scf.for op, printing a trailing semicolon
      // is handled within the printOperation function.
      bool trailingSemicolon =
          !isa<cf::CondBranchOp, emitc::LiteralOp, emitc::IfOp, scf::ForOp>(op);

      if (failed(emitter.emitOperation(
              op, /*trailingSemicolon=*/trailingSemicolon)))
        return failure();
    }
  }
  os.unindent() << "}\n";
  return success();
}

// This is copied from the func::ReturnOp case, delete some codes. Because we
// think GPU and NPU's kernel function has no return value.
static LogicalResult printOperation(CppEmitter &emitter,
                                    gpu::ReturnOp returnOp) {
  raw_ostream &os = emitter.ostream();
  os << "return";
  if (returnOp.getNumOperands() > 0) {
    return emitError(returnOp.getLoc(),
                     "unexpected operands for gpu.return op!");
  }
  return success();
}

// Process gpu.module_end operation.
static LogicalResult printOperation(CppEmitter &emitter,
                                    gpu::ModuleEndOp moduleEndOp) {
  // do nothing.
  return success();
}

// Demangle function name.
static LogicalResult demangleName(gpu::GPUFuncOp functionOp,
                                  std::string &demangledName) {
  size_t size = 1;
  char *buf = static_cast<char *>(std::malloc(size));
  std::string mangledName = functionOp.getName().str();

  llvm::ItaniumPartialDemangler demangler;
  if (demangler.partialDemangle(mangledName.c_str())) {
    return emitError(functionOp.getLoc(),
                     "ICT_ERROR(): Failed to demangle function name");
  }
  char *result = demangler.getFunctionBaseName(buf, &size);
  if (result == nullptr) {
    return emitError(
        functionOp.getLoc(),
        "ICT_ERROR(): Failed to get result demangle function name");
  }
  demangledName = std::string(result);
  return success();
}

// This function is mainly copied from the func::FuncOp case. Change some codes
// to demangle function name, add memory address space for function arguments
// and so on.
// Optional launch contracts for small, frequently reused scalar operands.
// Input entries are buffer:extent[:factor]. Row entries are
// buffer:stride-pair:width and require one private row per X task.
// All positions are zero-based argument indices. The caller guarantees
// disjoint buffers, valid extents and fully initialized output rows.
struct BlockCache {
  struct Entry {
    Value buffer, extent, factor, layout;
    bool write;
  };
  struct LocalEntry {
    Value buffer, extent;
    int64_t mul = 1, add = 0;
    bool read = false, write = false;
  };
  SmallVector<Entry> entries;
  SmallVector<LocalEntry> localEntries;

  LogicalResult parseLocal(gpu::GPUFuncOp fn, const char *option) {
    const char *env = std::getenv(option);
    if (!env || !*env)
      return success();
    bool hasGridId = false;
    fn.walk([&](Operation *op) {
      if (isa<npu::BlockIdOp, npu::BlockNumOp>(op))
        hasGridId = true;
    });
    if (hasGridId)
      return fn.emitOpError("local cache requires a single-block kernel");
    SmallVector<StringRef> specs;
    StringRef(env).split(specs, ',');
    for (auto spec : specs) {
      SmallVector<StringRef> fields;
      spec.split(fields, ':');
      if (fields.size() != 3 || localEntries.size() >= 8)
        return fn.emitOpError("invalid local cache specification in ") << option;
      unsigned bufIdx = 0;
      if (fields[0].getAsInteger(10, bufIdx) || bufIdx >= fn.getNumArguments())
        return fn.emitOpError("invalid buffer arg in ") << option;
      StringRef extSpec = fields[1];
      int64_t mul = 1, add = 0;
      if (auto pos = extSpec.find('*'); pos != StringRef::npos) {
        if (extSpec.substr(pos + 1).getAsInteger(10, mul) || mul <= 0)
          return fn.emitOpError("invalid multiplier in ") << option;
        extSpec = extSpec.substr(0, pos);
      } else if (auto pos = extSpec.find('+'); pos != StringRef::npos) {
        if (extSpec.substr(pos + 1).getAsInteger(10, add) || add < 0)
          return fn.emitOpError("invalid addend in ") << option;
        extSpec = extSpec.substr(0, pos);
      }
      unsigned extIdx = 0;
      if (extSpec.getAsInteger(10, extIdx) || extIdx >= fn.getNumArguments())
        return fn.emitOpError("invalid extent arg in ") << option;
      LocalEntry entry;
      entry.buffer = fn.getArgument(bufIdx);
      entry.extent = fn.getArgument(extIdx);
      entry.mul = mul;
      entry.add = add;
      entry.read = fields[2].contains('r');
      entry.write = fields[2].contains('w');
      auto mr = dyn_cast<MemRefType>(entry.buffer.getType());
      if (!mr || mr.getRank() != 1 || !mr.getLayout().isIdentity() ||
          !mr.getElementType().isIntOrFloat() ||
          mr.getElementTypeBitWidth() < 8 || mr.getElementTypeBitWidth() > 64 ||
          !entry.extent.getType().isIntOrIndex() || (!entry.read && !entry.write))
        return fn.emitOpError("incompatible local cache entry in ") << option;
      localEntries.push_back(entry);
    }
    return success();
  }

  LogicalResult parse(gpu::GPUFuncOp fn, const char *option, bool rows) {
    const char *env = std::getenv(option);
    if (!env || !*env)
      return success();
    SmallVector<StringRef> specs;
    StringRef(env).split(specs, ',');
    for (auto spec : specs) {
      SmallVector<StringRef> fields;
      spec.split(fields, ':');
      if (fields.size() < (rows ? 3 : 2) || fields.size() > 3 ||
          entries.size() >= 6)
        return fn.emitOpError("invalid cache specification in ") << option;
      SmallVector<Value> args;
      for (auto field : fields) {
        unsigned i;
        if (field.getAsInteger(10, i) || i >= fn.getNumArguments())
          return fn.emitOpError("invalid cache argument in ") << option;
        args.push_back(fn.getArgument(i));
      }
      Entry entry{args[0], args[rows ? 2 : 1], {}, {}, false};
      auto flat = [](Value v) {
        auto t = dyn_cast<MemRefType>(v.getType());
        return t && t.getRank() == 1 && t.getLayout().isIdentity() &&
               t.getElementType().isIntOrFloat() &&
               t.getElementTypeBitWidth() >= 8 &&
               t.getElementTypeBitWidth() <= 64;
      };
      if (rows)
        entry.layout = args[1];
      else if (args.size() == 3)
        entry.factor = args[2];
      if (!flat(entry.buffer) || !entry.extent.getType().isIntOrIndex() ||
          (entry.factor && !entry.factor.getType().isIntOrIndex()) ||
          (rows &&
           (!flat(entry.layout) || !cast<MemRefType>(entry.layout.getType())
                                        .getElementType()
                                        .isInteger(64))) ||
          llvm::any_of(entries, [&](const Entry &e) {
            return e.buffer == entry.buffer || e.layout == entry.buffer ||
                   (rows &&
                    (e.buffer == entry.layout || e.layout == entry.layout));
          }))
        return fn.emitOpError("incompatible cache arguments in ") << option;
      for (auto *user : entry.buffer.getUsers()) {
        if (rows && isa<memref::StoreOp>(user))
          entry.write = true;
        else if (!isa<memref::LoadOp>(user))
          return fn.emitOpError("cache requires direct scalar accesses");
      }
      if (rows && (entry.layout == entry.buffer ||
                   !llvm::all_of(entry.layout.getUsers(), [](Operation *op) {
                     return isa<memref::LoadOp>(op);
                   })))
        return fn.emitOpError("expected a read-only stride pair");
      entries.push_back(entry);
    }
    return success();
  }

  LogicalResult begin(CppEmitter &e, gpu::GPUFuncOp fn) {
    if (failed(parse(fn, "CUDA2BANG_CACHE_INPUTS", false)) ||
        failed(parse(fn, "CUDA2BANG_CACHE_ROWS", true)) ||
        failed(parseLocal(fn, "CUDA2BANG_CACHE_LOCAL")))
      return failure();
    if (entries.empty() && localEntries.empty())
      return success();
    if (e.persistentX || e.groupY || !e.dotAxis.empty() ||
        !llvm::hasSingleElement(fn.getBlocks()) ||
        !isa<gpu::ReturnOp>(fn.getBlocks().front().getTerminator()))
      return fn.emitOpError("block cache requires a single return");
    auto &os = e.ostream();
    if (!localEntries.empty()) {
      for (auto &a : localEntries) {
        auto buf = e.getOrCreateName(a.buffer);
        os << "auto *orig_" << buf << " = " << buf << ";\n"
           << "const int64_t lext_" << buf << " = (int64_t)"
           << e.getOrCreateName(a.extent) << ";\n"
           << "const int64_t lsize_" << buf << " = lext_" << buf << " * "
           << a.mul << " + " << a.add << ";\n"
           << "__nram__ ";
        if (failed(e.emitType(
                fn.getLoc(),
                cast<MemRefType>(a.buffer.getType()).getElementType())))
          return failure();
        os << " lcache_" << buf << "[4096];\n";
        e.localCachedBuffers.insert(a.buffer);
      }
      os << "const bool _c2b_local_ok = (taskDimX == 1 && taskDimY == 1 && taskDimZ == 1)";
      for (auto &a : localEntries) {
        auto buf = e.getOrCreateName(a.buffer);
        os << " && (lext_" << buf << " >= 0 && lsize_" << buf
           << " >= 0 && lsize_" << buf << " <= 4096)";
      }
      os << ";\n";
    }
    for (auto &a : entries) {
      auto buf = e.getOrCreateName(a.buffer);
      os << "__nram__ ";
      if (failed(e.emitType(
              fn.getLoc(),
              cast<MemRefType>(a.buffer.getType()).getElementType())))
        return failure();
      os << " cache_" << buf << "[4096];\n"
         << "const size_t size_" << buf << " = (size_t)"
         << e.getOrCreateName(a.extent);
      if (a.factor)
        os << " * (size_t)" << e.getOrCreateName(a.factor);
      os << ";\n";
      if (a.layout) {
        auto strides = e.getOrCreateName(a.layout);
        os << "__nram__ int64_t local_" << strides << "[2];\n"
           << "local_" << strides << "[0] = 0; local_" << strides
           << "[1] = 1;\n"
           << "const bool dense_" << buf << " = " << strides << "[1] == 1 && "
           << "size_" << buf << " && size_" << buf << " <= 4096;\n"
           << "auto *row_" << buf << " = " << buf << " + taskIdX * " << strides
           << "[0];\nif (dense_" << buf << ") {\n";
        os.indent();
        os << strides << " = local_" << strides << ";\n";
      } else {
        os << "if (size_" << buf << " && size_" << buf << " <= 4096) {\n";
        os.indent();
      }
      if (!a.write)
        os << "__memcpy(cache_" << buf << ", " << (a.layout ? "row_" : "")
           << buf << ", size_" << buf << " * sizeof(*" << buf
           << "), GDRAM2NRAM);\n";
      os << buf << " = cache_" << buf << ";\n";
      os.unindent() << "}\n";
    }
    return success();
  }

  void finish(CppEmitter &e) {
    if (!localEntries.empty())
      e.localCachedBuffers.clear();
    for (auto &a : entries) {
      if (!a.write)
        continue;
      auto buf = e.getOrCreateName(a.buffer);
      e.ostream() << "if (dense_" << buf << ") __memcpy(row_" << buf
                  << ", cache_" << buf << ", size_" << buf << " * sizeof(*"
                  << buf << "), NRAM2GDRAM);\n";
    }
  }
};

// With an explicit launch contract, replicate the private setup of a small
// cooperative block and distribute its final independent lanes over Y tasks.
// Only the terminal stage may publish results. The caller guarantees that
// the prefix has no external effects and all cross-lane communication is
// complete before this stage (in particular, no live shared updates).
static scf::ForOp terminalAtomicStage(gpu::GPUFuncOp fn, unsigned width) {
  SmallVector<memref::AtomicRMWOp> atomics;
  fn.walk([&](memref::AtomicRMWOp op) { atomics.push_back(op); });
  if (atomics.size() != 1)
    return {};
  auto atomic = atomics.front();
  if (!atomic->use_empty() || !isa<BlockArgument>(atomic.getMemref()) ||
      !atomic.getMemref().hasOneUse() ||
      atomic.getKind() != arith::AtomicRMWKind::addf)
    return {};
  auto lanes = atomic->getParentOfType<scf::ForOp>();
  if (!lanes)
    return {};
  while (auto parent = lanes->getParentOfType<scf::ForOp>())
    lanes = parent;
  auto full = [&](scf::ForOp loop) {
    APInt count;
    return !loop.getNumResults() &&
           matchPattern(loop.getLowerBound(), m_Zero()) &&
           matchPattern(loop.getStep(), m_One()) &&
           matchPattern(loop.getUpperBound(), m_ConstantInt(&count)) &&
           count.getZExtValue() == width;
  };
  if (!full(lanes))
    return {};
  for (Operation *p = lanes; p != fn; p = p->getParentOp()) {
    if (!p || (p != lanes && !isa<emitc::IfOp>(p)) ||
        p->getNextNode() != p->getBlock()->getTerminator())
      return {};
  }
  bool setup = false;
  for (auto loop : lanes->getBlock()->getOps<scf::ForOp>())
    if (loop != lanes && full(loop))
      setup = true;
  auto invalid = fn.walk([&](Operation *op) {
    if (auto store = dyn_cast<memref::StoreOp>(op))
      if (isa<BlockArgument>(store.getMemRef()))
        return WalkResult::interrupt();
    if (auto store = dyn_cast<LLVM::StoreOp>(op))
      if (store.getVolatile_() || isa<BlockArgument>(store.getAddr()))
        return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return setup && !invalid.wasInterrupted() ? lanes : scf::ForOp{};
}

// All 21 legacy operator matchers have been replaced by general IR-driven passes.

static LogicalResult printOperation(CppEmitter &emitter,
                                    gpu::GPUFuncOp functionOp) {
  // We need to declare variables at top if the function has multiple blocks.
  if (!emitter.shouldDeclareVariablesAtTop() &&
      functionOp.getBlocks().size() > 1) {
    return functionOp.emitOpError(
        "with multiple blocks needs variables declared at top");
  }

  CppEmitter::Scope scope(emitter);
  raw_indented_ostream &os = emitter.ostream();
  // if 910B3
  // os << "extern \"C\" __global__ [aicore] ";
  // if bang
  os << "__mlu_global__ ";
  // Function return type.
  if (failed(emitter.emitTypes(functionOp.getLoc(),
                               functionOp.getFunctionType().getResults())))
    return failure();
  // Function name.
  std::string demangledName;
  if (auto name = functionOp->getAttrOfType<StringAttr>("polygeist.kernel_name")) {
    demangledName = name.getValue().str();
  } else if (failed(demangleName(functionOp, demangledName))) {
    return failure();
  }
  os << " " << demangledName;
  if (const char *width = std::getenv("CUDA2BANG_COOPERATIVE_WIDTH")) {
    unsigned lanes = 0;
    if (!StringRef(width).getAsInteger(10, lanes) && lanes)
      os << "_lanes" << lanes;
  }


  os << "(";
  if (failed(interleaveCommaWithError(
          functionOp.getArguments(), os,
          [&](BlockArgument arg) -> LogicalResult {
            auto argType = arg.getType();
            if (auto memRefType = argType.dyn_cast<MemRefType>()) {
              argType = MemRefType::get(memRefType.getShape(),
                                        memRefType.getElementType(), {},
                                        /* memspace */ 1);
            }
            // MLU lacks the double-to-float conversion runtime. Move
            // the conversion to the host launch boundary only if every
            // device use immediately truncates this scalar to FP32.
            if (argType.isF64() && !arg.use_empty() &&
                llvm::all_of(arg.getUsers(), [](Operation *user) {
                  return isa<arith::TruncFOp>(user) &&
                         user->getResult(0).getType().isF32();
                }))
              argType = Float32Type::get(arg.getContext());
            if (failed(emitter.emitType(functionOp.getLoc(), argType)))
              return failure();
            os << " " << emitter.getOrCreateName(arg);
            return success();
          })))
    return failure();
  // Optional launch ABI for batching independent 1-D CUDA grids along Y.
  // Only the first N flat buffers are rebased. Metadata remains shared.
  SmallVector<Value> batched;
  unsigned batchBuffers = 0;
  if (const char *env = std::getenv("CUDA2BANG_BATCH_BUFFERS")) {
    if (StringRef(env).getAsInteger(10, batchBuffers) ||
        batchBuffers > functionOp.getNumArguments())
      return functionOp.emitOpError("invalid CUDA2BANG_BATCH_BUFFERS");
    for (unsigned i = 0;
         i < functionOp.getNumArguments() && batched.size() < batchBuffers;
         ++i) {
      auto ty = dyn_cast<MemRefType>(functionOp.getArgument(i).getType());
      if (!ty)
        continue;
      batched.push_back(functionOp.getArgument(i));
      if (!ty || ty.getRank() != 1 || !ty.getLayout().isIdentity())
        return functionOp.emitOpError(
            "batching requires flat buffer arguments");
      os << ", int64_t batch_stride_" << batched.size() - 1;
    }
  }
  const char *batchZ = std::getenv("CUDA2BANG_BATCH_Z");
  bool useZ = batchZ && StringRef(batchZ) == "1";
  if (useZ)
    for (unsigned i = 0; i < batchBuffers; ++i)
      os << ", int64_t plane_stride_" << i;
  // Optional second split-copy job on Z. A null alternate input
  // preserves the ordinary plane-stride ABI for strided batches.
  const char *pairs = std::getenv("CUDA2BANG_SPLIT_PAIR");
  bool paired = pairs && StringRef(pairs) == "1";
  if (paired) {
    if (!useZ || batched.size() != 3 || functionOp.getNumArguments() != 5)
      return functionOp.emitOpError(
          "split pair requires three buffers and two sizes");
    for (unsigned i = 0; i < 3; ++i)
      if (batched[i] != functionOp.getArgument(i) ||
          !cast<MemRefType>(batched[i].getType()).getElementType().isInteger(8))
        return functionOp.emitOpError("split pair expects flat byte buffers");
    for (unsigned i = 3; i < 5; ++i)
      if (!functionOp.getArgument(i).getType().isInteger(64))
        return functionOp.emitOpError("split pair requires i64 sizes");
    os << ", int8_t* alt_a, int8_t* alt_b, int64_t alt_cut, int64_t alt_size";
  }
  // Optional ABI: each physical Y task owns rowsY consecutive logical
  // blocks. The launch guarantees rowsY * inner extent <= 4096 for groups
  // larger than one and dense rows for step-two fields.
  const char *group = std::getenv("CUDA2BANG_FUSE_Y");
  emitter.groupY = group && StringRef(group) == "1";
  emitter.rowPitches.clear();
  if (emitter.groupY) {
    if (batchBuffers || functionOp.getBlocks().size() != 1)
      return functionOp.emitOpError("Y fusion needs a single unbatched block");
    os << ", int32_t rowsY";
    const char *opt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
    auto loops = functionOp.getBlocks().front().getOps<scf::ForOp>();
    if (opt && StringRef(opt) == "1" &&
        !emitter.shouldDeclareVariablesAtTop() &&
        llvm::hasSingleElement(loops)) {
      FloatTile tile;
      if (!tile.matchRows(*loops.begin(), emitter.rowPitches))
        emitter.rowPitches.clear();
    }
  }
  // The launcher proves that the grouped output coordinates all
  // execute this reduction, with a common K and the documented pitches.
  if (const char *axis = std::getenv("CUDA2BANG_DOT_GROUP")) {
    emitter.dotAxis = axis;
    if ((emitter.dotAxis != "X" && emitter.dotAxis != "Y") || emitter.groupY ||
        paired || !llvm::hasSingleElement(functionOp.getBlocks()) ||
        !isa<gpu::ReturnOp>(functionOp.getBlocks().front().getTerminator()))
      return functionOp.emitOpError("invalid grouped dot launch");
    os << ", int32_t dotGroup";
    const char *opt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
    if (opt && StringRef(opt) == "1" &&
        !emitter.shouldDeclareVariablesAtTop()) {
      unsigned matches = 0;
      functionOp.walk([&](scf::ForOp loop) {
        FloatTile tile;
        memref::LoadOp lhs, rhs;
        if (tile.match(loop) && tile.dotOperands(loop, lhs, rhs)) {
          // Do not silently interchange the shared vector and the panel
          // if an earlier pass commutes the product.
          if (emitter.dotAxis == "Y") {
            if (batched.size() != 3 || batched[1] != lhs.getMemref() ||
                batched[2] != rhs.getMemref())
              return;
          } else if (!tile.accesses[lhs.getIndices()[0]].bias.empty() ||
                     tile.accesses[rhs.getIndices()[0]].bias.size() != 1 ||
                     loop->getParentOp() != functionOp.getOperation())
            return;
          ++matches;
          emitter.dotLoop = loop;
        }
      });
      if (matches != 1)
        emitter.dotLoop = nullptr;
      findDotEpilogue(emitter, batched);
      findDotXEpilogue(emitter, batched);
    }
  }
  // Reuse physical tasks for grids with many small independent blocks.
  const char *persistent = std::getenv("CUDA2BANG_PERSISTENT_X");
  emitter.persistentX = persistent && StringRef(persistent) == "1";
  if (emitter.persistentX) {
    if (!emitter.dotAxis.empty() || batchBuffers ||
        !llvm::hasSingleElement(functionOp.getBlocks()) ||
        !isa<gpu::ReturnOp>(functionOp.getBlocks().front().getTerminator()))
      return functionOp.emitOpError("invalid persistent grid");
    os << ", int64_t blocksX";
  }
  if (auto opt = std::getenv("CUDA2BANG_PARTITION_LANES")) {
    unsigned width = 0;
    if (emitter.persistentX || emitter.groupY || !emitter.dotAxis.empty() ||
        batchBuffers || StringRef(opt).getAsInteger(10, width) || width < 2 ||
        !(emitter.partitionedStage = terminalAtomicStage(functionOp, width)))
      return functionOp.emitOpError("expected a terminal atomic lane loop");
    os << ", int32_t laneGroups";
  }
  auto projection = std::getenv("CUDA2BANG_COLUMN_GRID");
  bool columns = projection && StringRef(projection) == "1";
  if (columns) {
    if (batchBuffers != 2 || emitter.persistentX || !emitter.dotAxis.empty() ||
        emitter.groupY)
      return functionOp.emitOpError(
          "column projection requires two batched operands");
    os << ", int64_t colStep, int64_t rowStep, int64_t rows";
  }
  const char *fuseXEnv = std::getenv("CUDA2BANG_FUSE_X");
  emitter.fuseX = fuseXEnv && StringRef(fuseXEnv) == "1";
  if (emitter.fuseX) {
    if (batchBuffers || emitter.groupY || !emitter.dotAxis.empty() ||
        emitter.persistentX)
      return functionOp.emitOpError("invalid X fusion launch");
    os << ", int32_t rowsX";
  }
  const char *fuseZEnv = std::getenv("CUDA2BANG_FUSE_Z");
  emitter.fuseZ = fuseZEnv && StringRef(fuseZEnv) == "1";
  if (emitter.fuseZ) {
    if (!useZ || emitter.dotAxis != "Y")
      return functionOp.emitOpError("Z fusion requires batched Y dot group");
    os << ", int32_t planesZ";
  }
  os << ") {\n";
  os.indent();
  emitter.tileReadCache.clear();
  emitter.tileCacheId = 0;
  emitter.localCachedBuffers.clear();
  if (emitter.persistentX && !emitter.shouldDeclareVariablesAtTop()) {
    const char *floatOpt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
    if (floatOpt && StringRef(floatOpt) == "1") {
      PersistentXMap px;
      if (px.match(functionOp) && failed(px.emit(emitter, functionOp)))
        return failure();
    }
  }
  if (emitter.fuseX) {
    const char *floatOpt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
    if (floatOpt && StringRef(floatOpt) == "1" &&
        !emitter.shouldDeclareVariablesAtTop()) {
      UniformLaneVectorize uv;
      if (uv.matchFuseAxis(functionOp, "X") &&
          failed(uv.emitFuseAxis(emitter, functionOp)))
        return failure();
    }
    os << "const void *_fx_last_ptr = nullptr;\n"
       << "size_t _fx_last_cnt = 0;\n"
       << "(void)_fx_last_ptr; (void)_fx_last_cnt;\n"
       << "for (int32_t _rx = 0; _rx < rowsX; ++_rx) {\n";
    os.indent();
    os << "const int64_t logicalX = (int64_t)taskIdX * rowsX + _rx;\n";
  }
  if (emitter.persistentX) {
    os << "for (int64_t logicalX = taskIdX; logicalX < blocksX; logicalX += "
          "taskDimX) {\n";
    os.indent();
  }
  if (emitter.groupY) {
    if (emitter.rowPitches.empty()) {
      const char *floatOpt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
      if (floatOpt && StringRef(floatOpt) == "1" &&
          !emitter.shouldDeclareVariablesAtTop()) {
        UniformLaneVectorize uv;
        if (uv.matchFuseAxis(functionOp, "Y") &&
            failed(uv.emitFuseAxis(emitter, functionOp)))
          return failure();
      }
      os << "auto runBlock = [&](int64_t logicalY) {\n";
      os.indent();
    } else
      os << "const int64_t logicalY = (int64_t)taskIdY * rowsY;\n";
  }
  if (batched.size() != batchBuffers)
    return functionOp.emitOpError("not enough buffers for batching");
  if (paired) {
    auto arg = [&](unsigned i) {
      return emitter.getOrCreateName(functionOp.getArgument(i));
    };
    os << "if (alt_a && taskIdZ == 1) {\n"
       << "  " << arg(0) << " = alt_a; " << arg(1) << " = alt_b;\n"
       << "  " << arg(2) << " += " << arg(4) << ";\n"
       << "  " << arg(3) << " = alt_cut; " << arg(4) << " = alt_size;\n"
       << "  batch_stride_0 = alt_cut; batch_stride_1 = alt_size - alt_cut;\n"
       << "}\n";
  }
  for (unsigned i = 0; i < batchBuffers; ++i)
    os << emitter.getOrCreateName(batched[i]) << " += (int64_t)taskIdY"
       << (emitter.dotAxis == "Y" ? " * dotGroup" : "") << " * batch_stride_"
       << i << ";\n";
  if (useZ)
    for (unsigned i = 0; i < batchBuffers; ++i)
      os << emitter.getOrCreateName(batched[i]) << " += (int64_t)taskIdZ"
         << (emitter.fuseZ ? " * planesZ" : "") << " * plane_stride_" << i
         << ";\n";
  if (columns && matchColumnSum(functionOp))
    emitColumnSum(emitter, functionOp);
  MatrixStateRecurrence activeMsr;
  emitter.activeStateRecurrence = nullptr;
  emitter.preEmittedOps.clear();
  if (!batchBuffers && !emitter.persistentX && !emitter.groupY &&
      !emitter.fuseX && !emitter.fuseZ && emitter.dotAxis.empty() &&
      !emitter.partitionedStage && !columns &&
      !emitter.shouldDeclareVariablesAtTop()) {
    GroupedRowTopK grpTopK;
    BlockRowTopKMask blkMask;
    OnlineSoftmaxPagedAttention pagedAttn;
    BlockLocalAttentionMatmul localAttn;
    if (grpTopK.match(functionOp))
      grpTopK.emit(emitter);
    else if (blkMask.match(functionOp))
      blkMask.emit(emitter);
    else if (pagedAttn.match(functionOp))
      pagedAttn.emit(emitter);
    else if (localAttn.match(functionOp))
      localAttn.emit(emitter);
    else if (activeMsr.match(functionOp))
      emitter.activeStateRecurrence = &activeMsr;
  }
  BlockCache cache;
  if (failed(cache.begin(emitter, functionOp)))
    return failure();
  if (!cache.localEntries.empty()) {
    os << "if (_c2b_local_ok) {\n";
    os.indent();
    {
      CppEmitter::Scope localScope(emitter);
      emitter.inLocalCacheFastPath = true;
      emitter.localOrigName.clear();
      for (auto &a : cache.localEntries) {
        std::string origNm = emitter.getOrCreateName(a.buffer).str();
        if (a.read)
          os << "if (orig_" << origNm << " != nullptr && lsize_" << origNm
             << " > 0) __memcpy(lcache_" << origNm << ", orig_" << origNm
             << ", (uint32_t)lsize_" << origNm << " * sizeof(*orig_" << origNm
             << "), GDRAM2NRAM);\n";
        emitter.localOrigName[a.buffer] = "orig_" + origNm;
        emitter.overrideValueName(a.buffer, "lcache_" + origNm);
      }
      for (Operation &op :
           functionOp.getBlocks().front().without_terminator()) {
        bool trailingSemicolon =
            !isa<cf::CondBranchOp, emitc::LiteralOp, emitc::IfOp, scf::ForOp>(
                op);
        if (failed(emitter.emitOperation(op, trailingSemicolon)))
          return failure();
      }
      for (auto &a : cache.localEntries) {
        if (!a.write)
          continue;
        std::string origNm = emitter.localOrigName[a.buffer].substr(5);
        os << "if (orig_" << origNm << " != nullptr && lsize_" << origNm
           << " > 0) __memcpy(orig_" << origNm << ", lcache_" << origNm
           << ", (uint32_t)lsize_" << origNm << " * sizeof(*orig_" << origNm
           << "), NRAM2GDRAM);\n";
      }
      os << "return;\n";
      emitter.inLocalCacheFastPath = false;
      emitter.localOrigName.clear();
    }
    os.unindent() << "}\n";
  }
  if (!emitter.dotAxis.empty()) {
    if (emitter.dotLoop) {
      os << "__nram__ float dotResults[256];\n";
      if (emitter.dotEpilogue && emitter.fuseZ) {
        os << "__nram__ float dotMatmulOut[32 * 64];\n"
           << "bool dotMatmulDone = false;\n";
      }
    }
    if (emitter.dotEpilogue) {
      os << "constexpr int dotLane = 0;\n";
    } else {
      os << "for (int dotLane = 0; dotLane < dotGroup; ++dotLane) {\n";
      os.indent();
      if (emitter.dotAxis == "Y")
        for (unsigned i = 0; i < batchBuffers; ++i)
          os << "if (dotLane) " << emitter.getOrCreateName(batched[i])
             << " += batch_stride_" << i << ";\n";
    }
  }
  if (emitter.shouldDeclareVariablesAtTop()) {
    // Declare all variables that hold op results including those from nested
    // regions.
    WalkResult result =
        functionOp.walk<WalkOrder::PreOrder>([&](Operation *op) -> WalkResult {
          for (OpResult result : op->getResults()) {
            if (failed(emitter.emitVariableDeclaration(
                    result, /*trailingSemicolon=*/true))) {
              return WalkResult(
                  op->emitError("unable to declare result variable for op"));
            }
          }
          return WalkResult::advance();
        });
    if (result.wasInterrupted())
      return failure();
  }

  Region::BlockListType &blocks = functionOp.getBlocks();
  // Create label names for basic blocks.
  for (Block &block : blocks) {
    emitter.getOrCreateName(block);
  }

  // Declare variables for basic block arguments.
  for (Block &block : llvm::drop_begin(blocks)) {
    for (BlockArgument &arg : block.getArguments()) {
      if (emitter.hasValueInScope(arg))
        return functionOp.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
      if (failed(
              emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
        return failure();
      }
      os << " " << emitter.getOrCreateName(arg) << ";\n";
    }
  }

  for (Block &block : blocks) {
    // Only print a label if the block has predecessors.
    if (!block.hasNoPredecessors()) {
      if (failed(emitter.emitLabel(block)))
        return failure();
    }
    for (Operation &op : block.getOperations()) {
      if (isa<gpu::ReturnOp>(op)) {
        if (!emitter.dotAxis.empty()) {
          if (!emitter.dotEpilogue)
            os.unindent() << "}\n";
          emitter.dotEpilogue = nullptr;
          emitter.dotStore = nullptr;
          emitter.dotXEpilogue = {};
          emitter.dotSum = emitter.dotOutput = {};
          emitter.dotAxis = {};
          emitter.dotLoop = nullptr;
        }
        cache.finish(emitter);
        if (emitter.fuseX)
          continue;
        if (emitter.persistentX &&
            !(emitter.groupY && emitter.rowPitches.empty()))
          continue;
      }
      // When generating code for an emitc.if or cf.cond_br op no semicolon
      // needs to be printed after the closing brace.
      // When generating code for an scf.for op, printing a trailing semicolon
      // is handled within the printOperation function.
      bool trailingSemicolon =
          !isa<cf::CondBranchOp, emitc::LiteralOp, emitc::IfOp, scf::ForOp>(op);

      if (failed(emitter.emitOperation(
              op, /*trailingSemicolon=*/trailingSemicolon)))
        return failure();
    }
  }
  if (emitter.groupY && emitter.rowPitches.empty())
    os.unindent() << "};\nfor (int i = 0; i < rowsY; ++i) "
                     "runBlock((int64_t)taskIdY * rowsY + i);\n";
  if (emitter.persistentX) {
    os.unindent() << "}\n";
    emitter.persistentX = false;
  }
  if (emitter.fuseX) {
    os.unindent() << "}\n";
    emitter.fuseX = false;
  }
  emitter.fuseZ = false;
  emitter.tileReadCache.clear();
  emitter.partitionedStage = nullptr;
  emitter.groupY = false;
  emitter.rowPitches.clear();
  emitter.activeStateRecurrence = nullptr;
  emitter.preEmittedOps.clear();
  os.unindent() << "}\n";
  return success();
}

CppEmitter::CppEmitter(raw_ostream &os, bool declareVariablesAtTop)
    : os(os), declareVariablesAtTop(declareVariablesAtTop) {
  valueInScopeCount.push(0);
  labelInScopeCount.push(0);
}

void CppEmitter::createValueName(Value val, StringRef name) {
  assert(!valueMapper.count(val) && "The value already has a name!");
  LLVM_DEBUG(llvm::dbgs() << "\n[ICT-DEBUG]: Binding name '" << name
                          << "' to value " << val << "\n");
  valueMapper.insert(val, name.str());
}

/// Return the existing or a new name for a Value.
StringRef CppEmitter::getOrCreateName(Value val) {
  if (auto literal = dyn_cast_if_present<emitc::LiteralOp>(val.getDefiningOp()))
    return literal.getValue();
  if (!valueMapper.count(val)) {
    APInt intVal;
    if (matchPattern(val, m_ConstantInt(&intVal))) {
      valueMapper.insert(val, formatv("c{0}_{1}", intVal.getZExtValue(),
                                      ++valueInScopeCount.top()));
    } else {
      valueMapper.insert(val, formatv("v{0}", ++valueInScopeCount.top()));
    }
  }
  return *valueMapper.begin(val);
}

/// Return the existing or a new label for a Block.
StringRef CppEmitter::getOrCreateName(Block &block) {
  if (!blockMapper.count(&block))
    blockMapper.insert(&block, formatv("label{0}", ++labelInScopeCount.top()));
  return *blockMapper.begin(&block);
}

bool CppEmitter::shouldMapToUnsigned(IntegerType::SignednessSemantics val) {
  switch (val) {
  case IntegerType::Signless:
    return false;
  case IntegerType::Signed:
    return false;
  case IntegerType::Unsigned:
    return true;
  }
  llvm_unreachable("Unexpected IntegerType::SignednessSemantics");
}

bool CppEmitter::hasValueInScope(Value val) { return valueMapper.count(val); }

bool CppEmitter::hasBlockLabel(Block &block) {
  return blockMapper.count(&block);
}

LogicalResult CppEmitter::emitAttribute(Location loc, Attribute attr) {
  auto printInt = [&](const APInt &val, bool isUnsigned) {
    if (val.getBitWidth() == 1) {
      if (val.getBoolValue())
        os << "true";
      else
        os << "false";
    } else {
      SmallString<128> strValue;
      val.toString(strValue, 10, !isUnsigned, false);
      os << strValue;
    }
  };

  auto printFloat = [&](const APFloat &val) {
    if (val.isFinite()) {
      SmallString<128> strValue;
      // Use default values of toString except don't truncate zeros.
      val.toString(strValue, 0, 0, false);
      switch (llvm::APFloatBase::SemanticsToEnum(val.getSemantics())) {
      case llvm::APFloatBase::S_IEEEhalf:
      case llvm::APFloatBase::S_BFloat:
      case llvm::APFloatBase::S_IEEEsingle:
        os << "(float)";
        break;
      case llvm::APFloatBase::S_IEEEdouble:
        os << "(double)";
        break;
      default:
        break;
      };
      os << strValue;
    } else if (val.isNaN()) {
      os << "NAN";
    } else if (val.isInfinity()) {
      if (val.isNegative())
        os << "-";
      os << "INFINITY";
    }
  };

  // Print floating point attributes.
  if (auto fAttr = dyn_cast<FloatAttr>(attr)) {
    printFloat(fAttr.getValue());
    return success();
  }
  if (auto dense = dyn_cast<DenseFPElementsAttr>(attr)) {
    os << '{';
    interleaveComma(dense, os, [&](const APFloat &val) { printFloat(val); });
    os << '}';
    return success();
  }

  // Print integer attributes.
  if (auto iAttr = dyn_cast<IntegerAttr>(attr)) {
    if (auto iType = dyn_cast<IntegerType>(iAttr.getType())) {
      printInt(iAttr.getValue(), shouldMapToUnsigned(iType.getSignedness()));
      return success();
    }
    if (auto iType = dyn_cast<IndexType>(iAttr.getType())) {
      printInt(iAttr.getValue(), false);
      return success();
    }
  }
  if (auto dense = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (auto iType = dyn_cast<IntegerType>(
            cast<TensorType>(dense.getType()).getElementType())) {
      os << '{';
      interleaveComma(dense, os, [&](const APInt &val) {
        printInt(val, shouldMapToUnsigned(iType.getSignedness()));
      });
      os << '}';
      return success();
    }
    if (auto iType = dyn_cast<IndexType>(
            cast<TensorType>(dense.getType()).getElementType())) {
      os << '{';
      interleaveComma(dense, os,
                      [&](const APInt &val) { printInt(val, false); });
      os << '}';
      return success();
    }
  }

  // Print opaque attributes.
  if (auto oAttr = dyn_cast<emitc::OpaqueAttr>(attr)) {
    os << oAttr.getValue();
    return success();
  }

  // Print symbolic reference attributes.
  if (auto sAttr = dyn_cast<SymbolRefAttr>(attr)) {
    if (sAttr.getNestedReferences().size() > 1)
      return emitError(loc, "attribute has more than 1 nested reference");
    os << sAttr.getRootReference().getValue();
    return success();
  }

  // Print type attributes.
  if (auto type = dyn_cast<TypeAttr>(attr))
    return emitType(loc, type.getValue());

  return emitError(loc, "cannot emit attribute: ") << attr;
}

LogicalResult CppEmitter::emitOperands(Operation &op) {
  auto emitOperandName = [&](Value result) -> LogicalResult {
    if (!hasValueInScope(result))
      return op.emitOpError() << "operand value not in scope";
    os << getOrCreateName(result);
    return success();
  };
  return interleaveCommaWithError(op.getOperands(), os, emitOperandName);
}

LogicalResult CppEmitter::emitAddLikeOperands(Operation &op) {
  auto emitOperandName = [&](Value result) -> LogicalResult {
    if (!hasValueInScope(result))
      return op.emitOpError() << "operand value not in scope";
    os << getOrCreateName(result);
    return success();
  };
  return interleaveAddWithError(op.getOperands(), os, emitOperandName);
}

LogicalResult
CppEmitter::emitOperandsAndAttributes(Operation &op,
                                      ArrayRef<StringRef> exclude) {
  if (failed(emitOperands(op)))
    return failure();
  // Insert comma in between operands and non-filtered attributes if needed.
  if (op.getNumOperands() > 0) {
    for (NamedAttribute attr : op.getAttrs()) {
      if (!llvm::is_contained(exclude, attr.getName().strref())) {
        os << ", ";
        break;
      }
    }
  }
  // Emit attributes.
  auto emitNamedAttribute = [&](NamedAttribute attr) -> LogicalResult {
    if (llvm::is_contained(exclude, attr.getName().strref()))
      return success();
    os << "/* " << attr.getName().getValue() << " */";
    if (failed(emitAttribute(op.getLoc(), attr.getValue())))
      return failure();
    return success();
  };
  return interleaveCommaWithError(op.getAttrs(), os, emitNamedAttribute);
}

LogicalResult CppEmitter::emitVariableAssignment(OpResult result) {
  if (!hasValueInScope(result)) {
    return result.getDefiningOp()->emitOpError(
        "result variable for the operation has not been declared");
  }
  os << getOrCreateName(result) << " = ";
  return success();
}

LogicalResult CppEmitter::emitVariableDeclaration(OpResult result,
                                                  bool trailingSemicolon) {
  if (hasValueInScope(result)) {
    return result.getDefiningOp()->emitError(
        "result variable for the operation already declared");
  }

  auto owner = result.getOwner();

  if (isa<VectorType>(result.getType()) &&
      !isa<UnrealizedConversionCastOp>(owner)) {
    auto vecType = cast<VectorType>(result.getType());
    os << "__nram__ ";
    // For MLU device, we treat vector type as its element type
    if (failed(emitType(owner->getLoc(), vecType.getElementType())))
      return failure();
    os << " " << getOrCreateName(result);
    os << "[" << vecType.getNumElements() << "];\n";
    return success();
  }

  if (failed(emitType(result.getOwner()->getLoc(), result.getType())))
    return failure();
  os << " " << getOrCreateName(result);
  if (trailingSemicolon)
    os << ";\n";
  return success();
}

LogicalResult CppEmitter::emitAssignPrefix(Operation &op) {
  switch (op.getNumResults()) {
  case 0:
    break;
  case 1: {
    OpResult result = op.getResult(0);
    if (shouldDeclareVariablesAtTop()) {
      if (failed(emitVariableAssignment(result)))
        return failure();
    } else {
      if (failed(emitVariableDeclaration(result, /*trailingSemicolon=*/false)))
        return failure();
      os << " = ";
    }
    break;
  }
  default:
    if (!shouldDeclareVariablesAtTop()) {
      for (OpResult result : op.getResults()) {
        if (failed(emitVariableDeclaration(result, /*trailingSemicolon=*/true)))
          return failure();
      }
    }
    os << "std::tie(";
    interleaveComma(op.getResults(), os,
                    [&](Value result) { os << getOrCreateName(result); });
    os << ") = ";
  }
  return success();
}

LogicalResult CppEmitter::emitLabel(Block &block) {
  if (!hasBlockLabel(block))
    return block.getParentOp()->emitError("label for block not found");
  // FIXME: Add feature in `raw_indented_ostream` to ignore indent for block
  // label instead of using `getOStream`.
  os.getOStream() << getOrCreateName(block) << ":\n";
  return success();
}

LogicalResult CppEmitter::emitOperation(Operation &op, bool trailingSemicolon) {
  if (preEmittedOps.contains(&op))
    return success();
  LogicalResult status =
      llvm::TypeSwitch<Operation *, LogicalResult>(&op)
          // Builtin ops.
          .Case<ModuleOp>([&](auto op) { return printOperation(*this, op); })
          // CF ops.
          .Case<cf::BranchOp, cf::CondBranchOp>(
              [&](auto op) { return printOperation(*this, op); })
          // EmitC ops.
          .Case<emitc::AddOp, emitc::ApplyOp, emitc::AssignOp, emitc::CallOp,
                emitc::CastOp, emitc::CmpOp, emitc::ConstantOp, emitc::DivOp,
                emitc::IfOp, emitc::IncludeOp, emitc::MulOp, emitc::RemOp,
                emitc::SubOp, emitc::VariableOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Func ops.
          .Case<func::CallOp, func::ConstantOp, func::FuncOp, func::ReturnOp>(
              [&](auto op) { return printOperation(*this, op); })
          // SCF ops.
          .Case<scf::ForOp, scf::WhileOp, scf::YieldOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Arithmetic ops.
          .Case<arith::ConstantOp, arith::SelectOp, arith::AddIOp,
                arith::ShLIOp, arith::DivSIOp, arith::RemSIOp, arith::DivUIOp,
                arith::RemUIOp, arith::MulIOp, arith::CmpIOp, arith::SubIOp,
                arith::ShRUIOp, arith::ShRSIOp, arith::MaxNumFOp, arith::MinNumFOp,
                arith::AddFOp, arith::AndIOp, arith::OrIOp, arith::XOrIOp,
                arith::DivFOp, arith::CmpFOp, arith::IndexCastOp>(
              [&](auto op) { return printOperation(*this, op); })
          .Case<emitc::LiteralOp>([&](auto op) { return success(); })
          // GPU ops.
          .Case<gpu::GPUModuleOp, gpu::GPUFuncOp, gpu::ReturnOp,
                gpu::ModuleEndOp>(
              [&](auto op) { return printOperation(*this, op); })
          // Builtin.xx ops.
          .Case<UnrealizedConversionCastOp, arith::ExtFOp, arith::TruncFOp>([&](auto op) {
            return printCStyleCastOp(*this, op);
          })
          // LLVM ops.
          .Case<LLVM::GlobalOp>([](LLVM::GlobalOp op) -> LogicalResult {
            if (op.getConstant() && isa_and_nonnull<StringAttr>(op.getValueOrNull()))
              return success();
            return op.emitOpError("unsupported global definition");
          })
          .Case<LLVM::LLVMFuncOp>([](LLVM::LLVMFuncOp op) -> LogicalResult {
            if (op.isExternal() && op.getName() == "printf")
              return success();
            return op.emitOpError("unsupported LLVM function");
          })
          .Case<LLVM::AddressOfOp, LLVM::CallOp>(
              [&](auto op) { return printOperation(*this, op); })
          .Case<LLVM::AddrSpaceCastOp, LLVM::PtrToIntOp>([&](auto op) -> LogicalResult {
            auto src = op.getArg();
            if (!hasValueInScope(src) || failed(emitAssignPrefix(*op)))
              return failure();
            ostream() << "(";
            if (failed(emitType(op.getLoc(), op.getType())))
              return failure();
            ostream() << ")" << getOrCreateName(src);
            return success();
          })
          .Case<LLVM::GEPOp>([&](auto op) { return printLLVMGEPOp(*this, op); })
          .Case<LLVM::LoadOp, LLVM::StoreOp>(
              [&](auto op) { return printLLVMLdStOp(*this, op); })
          .Case<LLVM::ConstantOp, LLVM::UndefOp, LLVM::ZeroOp, LLVM::ICmpOp, memref::AtomicRMWOp>(
              [&](auto op) { return printOperation(*this, op); })
          .Case<memref::LoadOp, memref::StoreOp>(
              [&](auto op) { return printMemrefLdStOp(*this, op); })
          // NPU ops.
          .Case<npu::MovOutToUBOp, npu::MovUBToOutOp, npu::MovUBToUBWriteOp,
                npu::MovUBToUBReadOp, npu::VAddF32Op, npu::VSubF32Op,
                npu::VMulF32Op, npu::VTanhF32Op, npu::VExpF32Op,
                npu::VSqrtF32Op, npu::VRsqrtF32Op,
                npu::VRecipF32Op, npu::VSigmoidF32Op, npu::VGeluF32Op,
                npu::VMaxF32Op, npu::VMinF32Op,
                npu::MOVEVF32Op, npu::BlockIdOp, npu::BlockNumOp,
                npu::LoadF32Op, npu::AtomicAddF32Op, npu::MlpOp,
                npu::TransposeOp, npu::ReshapeFilterOp, npu::AllocaOp,
                npu::VReduceF32Op, npu::VIntegralF32Op,
                npu::VReverseIntegralF32Op, npu::VCumprodF32Op, npu::VFusionF32Op,
                npu::VAbsF32Op, npu::VLogF32Op,
                npu::VCmpF32Op, npu::VFilterF32Op, npu::VCmpFilterF32Op>(
              [&](auto op) { return printNPUOp(*this, op); })
          .Default([&](Operation *) {
            return op.emitOpError("unable to find printer for op");
          });

  if (failed(status))
    return failure();

  if (isa<emitc::LiteralOp>(op))
    return success();

  os << (trailingSemicolon ? ";\n" : "\n");
  return success();
}

LogicalResult CppEmitter::emitType(Location loc, Type type) {
  if (auto iType = dyn_cast<IntegerType>(type)) {
    switch (iType.getWidth()) {
    case 1:
      return (os << "bool"), success();
    case 8:
    case 16:
    case 32:
    case 64:
      if (shouldMapToUnsigned(iType.getSignedness()))
        return (os << "uint" << iType.getWidth() << "_t"), success();
      else
        return (os << "int" << iType.getWidth() << "_t"), success();
    default:
      return emitError(loc, "cannot emit integer type ") << type;
    }
  }
  if (auto fType = dyn_cast<FloatType>(type)) {
    if (fType.isF16())
      return (os << "__half"), success();
    if (fType.isBF16())
      return (os << "__bang_bfloat16"), success();
    switch (fType.getWidth()) {
    case 32:
      return (os << "float"), success();
    case 64:
      return (os << "double"), success();
    default:
      return emitError(loc, "cannot emit float type ") << type;
    }
  }
  if (auto iType = dyn_cast<IndexType>(type))
    return (os << "size_t"), success();
  if (auto tType = dyn_cast<TensorType>(type)) {
    if (!tType.hasRank())
      return emitError(loc, "cannot emit unranked tensor type");
    if (!tType.hasStaticShape())
      return emitError(loc, "cannot emit tensor type with non static shape");
    os << "Tensor<";
    if (failed(emitType(loc, tType.getElementType())))
      return failure();
    auto shape = tType.getShape();
    for (auto dimSize : shape) {
      os << ", ";
      os << dimSize;
    }
    os << ">";
    return success();
  }
  if (auto tType = dyn_cast<TupleType>(type))
    return emitTupleType(loc, tType.getTypes());
  if (auto oType = dyn_cast<emitc::OpaqueType>(type)) {
    os << oType.getValue();
    return success();
  }
  if (auto pType = dyn_cast<emitc::PointerType>(type)) {
    if (failed(emitType(loc, pType.getPointee())))
      return failure();
    os << "*";
    return success();
  }
  if (auto memrefType = dyn_cast<MemRefType>(type)) {
    // Emit element type.
    auto elemType = memrefType.getElementType();
    if (auto fType = dyn_cast<FloatType>(elemType)) {
      if (failed(emitType(loc, fType)))
        return failure();
    } else if (auto st = dyn_cast<LLVM::LLVMStructType>(
                   memrefType.getElementType())) {
      if (failed(emitType(loc, st)))
        return failure();
    } else if (isa<IntegerType, MemRefType>(elemType)) {
      if (failed(emitType(loc, elemType)))
        return failure();
    } else {
      return emitError(loc, "ICT_ERROR(): cannot emit MemRef element type: ")
             << memrefType;
    }
    os << "*";
    return success();
  }
  // Emit MLU code for llvm pointer type:
  if (auto llvmPtrType = dyn_cast<LLVM::LLVMPointerType>(type)) {
    Type elementType;
    auto addrspace = llvmPtrType.getAddressSpace();

    if (addrspace == 0) {
      if (llvmPtrType.isOpaque())
        elementType = IntegerType::get(llvmPtrType.getContext(), 8,
                                       IntegerType::Unsigned);
      else
        elementType = llvmPtrType.getElementType();
    } else if (addrspace == 6) {
      if (llvmPtrType.isOpaque())
        elementType = Float32Type::get(llvmPtrType.getContext());
      else
        elementType = llvmPtrType.getElementType();
    } else
      return emitError(loc, "ICT_ERROR(): cannot emit address space: ")
             << llvmPtrType.getAddressSpace();
    if (failed(emitType(loc, elementType)))
      return failure();
    os << "*";
    return success();
  }

  if (auto vecType = dyn_cast<VectorType>(type)) {
    // os << "__nram__ ";
    if (failed(emitType(loc, vecType.getElementType())))
      return failure();
    os << "*";
    return success();
  }

  if (auto st = dyn_cast<LLVM::LLVMStructType>(type)) {
    auto local = localAggregates.find(st);
    if (local != localAggregates.end()) {
      os << local->second;
      return success();
    }
    if (st.isIdentified()) {
      if (st.getName().contains("class.anon") && !st.getBody().empty() &&
          llvm::all_of(st.getBody(), [](Type field) {
            return isa<LLVM::LLVMPointerType>(field);
          }))
        os << "CvmccClosure<" << st.getBody().size() << ">";
      else if (st.getName().contains("struct."))
        os << st.getName().split("struct.").second;
      else
        return emitError(loc, "unsupported aggregate type: ") << st;
      return success();
    } else
      return emitError(loc, "ICT_ERROR(): cannot emit struct type: ") << st;
  }

  if (auto arr = dyn_cast<LLVM::LLVMArrayType>(type)) {
    if (failed(emitType(loc, arr.getElementType())))
      return failure();
    os << "*";
    return success();
  }

  return emitError(loc, "cannot emit type ") << type;
}

LogicalResult CppEmitter::emitTypes(Location loc, ArrayRef<Type> types) {
  switch (types.size()) {
  case 0:
    os << "void";
    return success();
  case 1:
    return emitType(loc, types.front());
  default:
    return emitTupleType(loc, types);
  }
}

LogicalResult CppEmitter::emitTupleType(Location loc, ArrayRef<Type> types) {
  os << "std::tuple<";
  if (failed(interleaveCommaWithError(
          types, os, [&](Type type) { return emitType(loc, type); })))
    return failure();
  os << ">";
  return success();
}

LogicalResult npu::translateToCpp(Operation *op, raw_ostream &os) {
  CppEmitter emitter(os, /*declareVariablesAtTop=*/false);
  return emitter.emitOperation(*op, /*trailingSemicolon=*/false);
}
