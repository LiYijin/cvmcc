#include "NPU/MyDebug.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

void printOperation(Operation *op, int indent) {
  // Print the operation itself and some of its properties
  printIndent(indent);
  llvm::errs() << "visiting op: '" << op->getName() << "' with "
                << op->getNumOperands() << " operands and "
                << op->getNumResults() << " results\n";
  // Print the operation attributes
  if (!op->getAttrs().empty()) {
    printIndent(indent);
    llvm::errs() << op->getAttrs().size() << " attributes:\n";
    for (NamedAttribute attr : op->getAttrs()) {
      printIndent(indent);
      llvm::errs() << " - '" << attr.getName() << "' : '" << attr.getValue()
                    << "'\n";
    }
  }

  // Print the operation operands
  if (op->getNumOperands() > 0) {
    printIndent(indent);
    llvm::errs() << op->getNumOperands() << " operands:\n";
    for (Value operand : op->getOperands()) {
      printIndent(indent);
      llvm::errs() << " - " << operand << "\n";
    }
  }

  // Print the operation results
  if (op->getNumResults() > 0) {
    printIndent(indent);
    llvm::errs() << op->getNumResults() << " results:\n";
    for (Value result : op->getResults()) {
      printIndent(indent);
      llvm::errs() << " - " << result << "\n";
    }
  }

  // Recurse into each of the regions attached to the operation.
  printIndent(indent);
  llvm::errs() << " " << op->getNumRegions() << " nested regions:\n";
  indent++;
  for (Region &region : op->getRegions())
    printRegion(region, indent);
};

void printRegion(Region &region, int indent) {
  // A region does not hold anything by itself other than a list of blocks.
  printIndent(indent);
  llvm::errs() << "Region with " << region.getBlocks().size()
                << " blocks:\n";
  indent++;
  for (Block &block : region.getBlocks())
    printBlock(block, indent);
};

void printBlock(Block &block, int indent) {
  // Print the block intrinsics properties (basically: argument list)
  printIndent(indent);
  llvm::errs()
      << "Block with " << block.getNumArguments() << " arguments, "
      << block.getNumSuccessors()
      << " successors, and "
      // Note, this `.size()` is traversing a linked-list and is O(n).
      << block.getOperations().size() << " operations\n";

  // Block main role is to hold a list of Operations: let's recurse.
  indent++;
  for (Operation &op : block.getOperations())
    printOperation(&op, indent);
};

void printIndent(int indent) {
  for (int i = 0; i < indent; i++)
    llvm::errs() << "  ";
};

void printOpNesting(Operation *op) {
  printOperation(op, 0);
}
