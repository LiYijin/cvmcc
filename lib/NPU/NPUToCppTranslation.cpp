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
  Operation *tileCopy = nullptr;
  Operation *broadcastRead = nullptr;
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

  os << "taskId" << blockId.getDimension();
  return success();
}

static LogicalResult printNPUOp(CppEmitter &emitter, npu::BlockNumOp blockNum) {
  auto &os = emitter.ostream();

  if (failed(emitter.emitAssignPrefix(*blockNum.getOperation())))
    return failure();

  os << "taskDim" << blockNum.getDimension();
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
      if (pos[0] == iv)
        return true;
      auto add = pos[0].getDefiningOp<arith::AddIOp>();
      if (!add || add.getLhs() != iv ||
          !loop.isDefinedOutsideOfLoop(add.getRhs()))
        return false;
      offsets[pos[0]] = add.getRhs();
      return true;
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
             !(base && read->hasOneUse() &&
               isa<memref::StoreOp>(*read->getUsers().begin())) &&
             !llvm::all_of(read->getUsers(),
                           [](Operation *u) { return isa<arith::ExtFOp>(u); })))
          return false;
        ++buffers;
      } else if (auto write = dyn_cast<memref::StoreOp>(op)) {
        if (reduce || !contiguous(write.getMemRef(), write.getIndices()) ||
            !arrays.contains(write.getValue()) ||
            (!write.getValue().getType().isF32() &&
             !(base && write.getValue().getDefiningOp<memref::LoadOp>()) &&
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
    if (base && output && !output.getValue().getType().isF32() &&
        output.getValue().getDefiningOp<memref::LoadOp>() && arrays.size() != 1)
      return false;
    if (affineMap && (fill || select || maximum || stores.size() > 2))
      return false;
    return buffers <= (affineMap ? 10u : 6u) &&
           (output || (summand && arrays.contains(summand)));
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
    CppEmitter::Scope scope(e);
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
    if (base && arrays.size() == 1 && output) {
      if (auto read = output.getValue().getDefiningOp<memref::LoadOp>()) {
        os << "__nram__ ";
        if (failed(e.emitType(loop.getLoc(), read.getType())))
          return failure();
        os << " tile[4096];\n__memcpy(tile, ";
        addr(read.getMemref(), read.getIndices()[0]);
        os << ", count * sizeof(*tile), GDRAM2NRAM);\n__memcpy(";
        addr(output.getMemRef(), output.getIndices()[0]);
        os << ", tile, count * sizeof(*tile), NRAM2GDRAM);\n";
        os.unindent() << "} else {\n";
        os.indent();
        return success();
      }
    }
    os << "size_t width = (count + 63) / 64 * 64;\n";
    if (exclusiveEnd)
      os << "size_t end = (size_t)" << name(exclusiveEnd) << ";\n"
         << "size_t active = end <= start ? 0 : "
            "(end - start < count ? end - start : count);\n";
    else if (fill)
      os << "int64_t end = (int64_t)(" << name(last) << " - start);\n"
         << "size_t active = end < 0 ? 0 : ((size_t)end < count ? end + 1 : "
            "count);\n";
    for (Operation &op : body->without_terminator()) {
      if (skip.contains(&op))
        continue;
      if (auto read = dyn_cast<memref::LoadOp>(op);
          read || isa<emitc::VariableOp>(op)) {
        auto buf = name(op.getResult(0));
        Type t = op.getResult(0).getType();
        os << "__nram__ float " << buf << "[4096];\n";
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
        if (step) {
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
          os << (t.isF16() ? "__bang_half2float" : "__bang_bfloat162float")
             << "(" << buf << ", packed_" << buf << ", width);\n";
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
        os << "__nram__ float " << buf << "[4096];\n"
           << (isa<emitc::AddOp>(op)   ? "__bang_add"
               : isa<emitc::SubOp>(op) ? "__bang_sub"
                                       : "__bang_mul")
           << (arrays.contains(rhs) ? "" : "_scalar") << "(" << buf
           << ", " << name(lhs) << ", "
           << (isa<emitc::DivOp>(op) ? "1.0f / " : "") << name(rhs)
           << ", width);\n";
      }
    }
    if (output) {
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
    if (base)
      os.indent();
    return success();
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
      } else {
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
      os << "__memcpy(tile_" << name(input) << ", " << name(input)
         << " + tileBase, " << name(count) << " * sizeof(*" << name(input)
         << "), GDRAM2NRAM);\n";
      if (failed(e.emitOperation(*loop, false)))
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

static LogicalResult printOperation(CppEmitter &emitter, scf::ForOp forOp) {

  raw_indented_ostream &os = emitter.ostream();

  FloatTile floats;
  const char *floatOpt = std::getenv("CUDA2BANG_VECTORIZE_FLOAT");
  if (floatOpt && StringRef(floatOpt) == "1" &&
      !emitter.shouldDeclareVariablesAtTop() && floats.match(forOp))
    return floats.emit(emitter, forOp);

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
                     !emitter.shouldDeclareVariablesAtTop() && rect.match(forOp);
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

  ColumnReduction plan;
  const char *opt = std::getenv("CUDA2BANG_VECTORIZE_REDUCTIONS");
  bool vectorize = opt && StringRef(opt) == "1" &&
                   !emitter.shouldDeclareVariablesAtTop() && plan.match(forOp);
  if (vectorize && failed(plan.emit(emitter, forOp)))
    return failure();

  OperandRange operands = forOp.getInitArgs();
  Block::BlockArgListType iterArgs = forOp.getRegionIterArgs();
  Operation::result_range results = forOp.getResults();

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
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " < ";
  os << emitter.getOrCreateName(forOp.getUpperBound());
  os << "; ";
  os << emitter.getOrCreateName(forOp.getInductionVar());
  os << " += ";
  os << emitter.getOrCreateName(forOp.getStep());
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
  if (vectorize)
    os.unindent() << "\n}";
  return success();
}

static LogicalResult printOperation(CppEmitter &emitter, emitc::IfOp ifOp) {
  raw_indented_ostream &os = emitter.ostream();

  // Helper function to emit all ops except the last one, expected to be
  // emitc::yield.
  auto emitAllExceptLast = [&emitter](Region &region) {
    Region::OpIterator it = region.op_begin(), end = region.op_end();
    for (; std::next(it) != end; ++it) {
      if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
        return failure();
    }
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

//FIXME(wcao): This printer may only work for non-vectorized code.
static LogicalResult printOperation(CppEmitter &emitter,
                                    scf::WhileOp whileOp) {
  auto &os = emitter.ostream();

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
  os << ") {\n";
  os.indent();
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
    os << emitter.getOrCreateName(batched[i])
       << " += (int64_t)taskIdY * batch_stride_" << i << ";\n";
  if (useZ)
    for (unsigned i = 0; i < batchBuffers; ++i)
      os << emitter.getOrCreateName(batched[i])
         << " += (int64_t)taskIdZ * plane_stride_" << i << ";\n";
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
