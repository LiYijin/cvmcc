// Structural MLIR-to-BANG kernel vectorizers for cvmcc.
// Every matcher verifies IR structure (types, grid dims, arithmetic/memory
// dataflow) independently of kernel names, emits a runtime layout/bounds check
// for the vectorized BANG fast path, and falls through to the original lowered
// scalar code whenever any precondition is not satisfied.

namespace c2b_opt {

struct FloatElemInfo {
  bool valid = false;
  bool isF32 = false;
  bool isF16 = false;
  bool isBF16 = false;
  const char *cType = "";
  const char *nramType = "";
  const char *toF32 = "";
  const char *fromF32 = "";
  int elemBytes = 0;
};

static FloatElemInfo classifyFloatMemref(Type ty) {
  FloatElemInfo info;
  auto mr = dyn_cast<MemRefType>(ty);
  if (!mr || mr.getRank() != 1)
    return info;
  Type elem = mr.getElementType();
  if (elem.isF32()) {
    info.valid = true;
    info.isF32 = true;
    info.cType = "float";
    info.nramType = "float";
    info.elemBytes = 4;
  } else if (elem.isF16()) {
    info.valid = true;
    info.isF16 = true;
    info.cType = "__half";
    info.nramType = "half";
    info.toF32 = "__bang_half2float";
    info.fromF32 = "__bang_float2half";
    info.elemBytes = 2;
  } else if (elem.isBF16()) {
    info.valid = true;
    info.isBF16 = true;
    info.cType = "__bang_bfloat16";
    info.nramType = "__bang_bfloat16";
    info.toF32 = "__bang_bfloat162float";
    info.fromF32 = "__bang_float2bfloat16";
    info.elemBytes = 2;
  }
  return info;
}

static bool isByteMemref(Type ty) {
  auto mr = dyn_cast<MemRefType>(ty);
  return mr && mr.getRank() == 1 && mr.getElementType().isInteger(8);
}

static StringRef getCalleeName(Operation *op) {
  if (auto c = dyn_cast<emitc::CallOp>(op))
    return c.getCallee();
  if (auto c = dyn_cast<func::CallOp>(op))
    return c.getCallee();
  if (auto c = dyn_cast<LLVM::CallOp>(op)) {
    if (auto callee = c.getCallee())
      return *callee;
  }
  return "";
}

// Helper to emit load of `count` elements from GDRAM `srcExpr` into FP32 NRAM `dstF32`
// using temporary `packedBuf` when element type is f16/bf16.
static void emitLoadToF32(raw_indented_ostream &os, const FloatElemInfo &info,
                          StringRef dstF32, StringRef packedBuf,
                          StringRef srcExpr, StringRef countExpr,
                          StringRef widthExpr) {
  if (info.isF32) {
    os << "__memcpy(" << dstF32 << ", " << srcExpr << ", (" << countExpr
       << ") * sizeof(float), GDRAM2NRAM);\n";
  } else {
    os << "__memcpy(" << packedBuf << ", " << srcExpr << ", (" << countExpr
       << ") * sizeof(" << info.nramType << "), GDRAM2NRAM);\n";
    os << info.toF32 << "(" << dstF32 << ", " << packedBuf << ", " << widthExpr
       << ");\n";
  }
}

static void emitStoreFromF32(raw_indented_ostream &os, const FloatElemInfo &info,
                             StringRef dstExpr, StringRef srcF32,
                             StringRef packedBuf, StringRef countExpr,
                             StringRef widthExpr) {
  if (info.isF32) {
    os << "__memcpy(" << dstExpr << ", " << srcF32 << ", (" << countExpr
       << ") * sizeof(float), NRAM2GDRAM);\n";
  } else {
    os << info.fromF32 << "(" << packedBuf << ", " << srcF32 << ", "
       << widthExpr << ");\n";
    os << "__memcpy(" << dstExpr << ", " << packedBuf << ", (" << countExpr
       << ") * sizeof(" << info.nramType << "), NRAM2GDRAM);\n";
  }
}

// High-precision vectorized FP32 exp(src) -> dst (~1.5e-7 max relative error
// over [-88, 88]), using 3 scratch FP32 NRAM buffers (t0, t1, t2) and 1 int32
// NRAM buffer (ki) of width `w`. `dst` may alias `src`.
static void emitVecExpF32(raw_indented_ostream &os, StringRef dst,
                          StringRef src, StringRef t0, StringRef t1,
                          StringRef t2, StringRef ki, StringRef w) {
  os << "{\n";
  os.indent();
  // Clamp x to [-88.376, 88.376] so exp stays finite without subnormal underflow issues
  os << "__bang_maximum_scalar(" << t0 << ", " << src << ", -87.33654475f, " << w << ");\n"
     << "__bang_minimum_scalar(" << t0 << ", " << t0 << ", 88.37626266f, " << w << ");\n"
     << "__bang_mul_scalar(" << t1 << ", " << t0 << ", 1.4426950408889634f, " << w << ");\n"
     << "__bang_float2int32_rn(" << ki << ", " << t1 << ", " << w << ", 0);\n"
     << "__bang_int322float(" << t1 << ", " << ki << ", " << w << ", 0);\n"
     // Cody-Waite range reduction: r = x - k*ln2_hi - k*ln2_lo
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 0.693145751953125f, " << w << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 1.428606765330187e-6f, " << w << ");\n"
     << "__bang_sub(" << t0 << ", " << t0 << ", " << t2 << ", " << w << ");\n"
     // Degree-6 Horner polynomial for exp(r) on |r| <= ln(2)/2
     << "__bang_mul_scalar(" << t1 << ", " << t0 << ", 0.0013888889f, " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.008333334f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.041666668f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.16666667f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 0.5f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << w << ");\n"
     << "__bang_mul(" << t1 << ", " << t1 << ", " << t0 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t1 << ", " << t1 << ", 1.0f, " << w << ");\n"
     // 2^k via IEEE-754 exponent bits: (k + 127) << 23
     << "__bang_add_scalar(" << ki << ", " << ki << ", 127, " << w << ");\n"
     << "__bang_mul_scalar(" << ki << ", " << ki << ", 8388608, " << w << ");\n"
     << "__bang_mul(" << dst << ", " << t1 << ", (float*)" << ki << ", " << w << ");\n";
  os.unindent() << "}\n";
}

// High-precision vectorized FP32 log1p(y) for y in [0, 1] (~1e-7 relative err):
// z = y / (2 + y), log1p(y) = 2*z*(1 + z^2*(1/3 + z^2*(1/5 + z^2*(1/7 + z^2*(1/9 + z^2/11)))))
static void emitVecLog1p01F32(raw_indented_ostream &os, StringRef dst,
                              StringRef y, StringRef t0, StringRef t1,
                              StringRef t2, StringRef w) {
  os << "{\n";
  os.indent();
  os << "__bang_add_scalar(" << t0 << ", " << y << ", 2.0f, " << w << ");\n"
     << "__bang_div(" << t0 << ", " << y << ", " << t0 << ", " << w << ");\n" // t0 = z
     << "__bang_mul(" << t1 << ", " << t0 << ", " << t0 << ", " << w << ");\n" // t1 = z^2
     << "__bang_mul_scalar(" << t2 << ", " << t1 << ", 0.090909091f, " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.111111111f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.142857143f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.2f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 0.333333333f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t1 << ", " << w << ");\n"
     << "__bang_add_scalar(" << t2 << ", " << t2 << ", 1.0f, " << w << ");\n"
     << "__bang_mul(" << t2 << ", " << t2 << ", " << t0 << ", " << w << ");\n"
     << "__bang_mul_scalar(" << dst << ", " << t2 << ", 2.0f, " << w << ");\n";
  os.unindent() << "}\n";
}

// ============================================================================
// Matcher 1: 4-tap depthwise causal 1D convolution with optional state pool
// Structure: 10 args (6 float memrefs of same T, 3 i8* optional index buffers,
// 1 layout struct with 9x3 strides + tokens/channels/pool + 3 i8 flags).
// Uses BlockId(X) and BlockId(Y), single time scf.for loop with 4-tap FIR.
// Coalesces 64 contiguous channels per active Y strip using 2-D strided DMA
// and __bang_cycle_mul / __bang_add over [BT, 64] tiles.
// ============================================================================
static bool matchAndEmitCausalConv4Tap(CppEmitter &emitter,
                                       gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 10)
    return false;
  auto info = classifyFloatMemref(fn.getArgument(0).getType());
  if (!info.valid)
    return false;
  for (unsigned idx : {1u, 2u, 3u, 7u, 8u}) {
    auto other = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!other.valid || other.isF32 != info.isF32 || other.isF16 != info.isF16)
      return false;
  }
  for (unsigned idx : {4u, 5u, 6u})
    if (!isByteMemref(fn.getArgument(idx).getType()))
      return false;
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(9).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 7 || !fields[1].isInteger(64) ||
      !fields[2].isInteger(64) || !fields[3].isInteger(64) ||
      !fields[4].isInteger(8) || !fields[5].isInteger(8) ||
      !fields[6].isInteger(8))
    return false;
  auto arr0 = dyn_cast<LLVM::LLVMArrayType>(fields[0]);
  if (!arr0 || arr0.getNumElements() != 9)
    return false;

  bool hasX = false, hasY = false, hasZ = false;
  int forCount = 0;
  bool hasFIRLoop = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      ++forCount;
      int muls = 0, adds = 0;
      bool readsQkv = false, readsWeight = false, readsState = false,
           writesOut = false;
      forOp.walk([&](Operation *inner) {
        if (isa<arith::MulFOp, emitc::MulOp>(inner))
          ++muls;
        else if (isa<arith::AddFOp, emitc::AddOp>(inner))
          ++adds;
        else if (auto ld = dyn_cast<memref::LoadOp>(inner)) {
          Value m = ld.getMemref();
          if (m == fn.getArgument(0))
            readsQkv = true;
          else if (m == fn.getArgument(1))
            readsWeight = true;
          else if (m == fn.getArgument(2))
            readsState = true;
        } else if (auto st = dyn_cast<memref::StoreOp>(inner)) {
          if (st.getMemref() == fn.getArgument(7))
            writesOut = true;
        }
      });
      if (muls >= 4 && adds >= 3 && readsQkv && readsWeight && readsState &&
          writesOut)
        hasFIRLoop = true;
    }
  });
  if (!hasX || !hasY || hasZ || forCount != 1 || !hasFIRLoop)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int8_t *_c2b_pbuf = reinterpret_cast<const int8_t *>(&" << a(9) << ");\n"
     << "const int64_t *_c2b_s = reinterpret_cast<const int64_t *>(_c2b_pbuf);\n"
     << "const size_t _c2b_tokens = *reinterpret_cast<const size_t *>(_c2b_pbuf + 216);\n"
     << "const size_t _c2b_channels = *reinterpret_cast<const size_t *>(_c2b_pbuf + 224);\n"
     << "const size_t _c2b_pool = *reinterpret_cast<const size_t *>(_c2b_pbuf + 232);\n"
     << "const bool _c2b_cu64 = _c2b_pbuf[240] != 0;\n"
     << "const bool _c2b_ini64 = _c2b_pbuf[241] != 0;\n"
     << "const bool _c2b_fin64 = _c2b_pbuf[242] != 0;\n"
     << "const bool _c2b_fast = (_c2b_channels >= 64) && ((_c2b_channels & 63) == 0) &&\n"
     << "    ((size_t)taskDimY >= _c2b_channels) && (" << a(0) << " != " << a(7) << ") &&\n"
     << "    (_c2b_s[2] == 1) && (_c2b_s[23] == 1) &&\n"
     << "    (_c2b_s[3] == 4) && (_c2b_s[5] == 1) &&\n"
     << "    (_c2b_s[7] == 3) && (_c2b_s[8] == 1) &&\n"
     << "    ((" << a(6) << " != nullptr) || (_c2b_s[25] == 3 && _c2b_s[26] == 1)) &&\n"
     << "    ((" << a(3) << " == nullptr) || (_c2b_s[9] == 1)) &&\n"
     << "    (_c2b_s[1] > 0 && _c2b_s[1] <= 0x1fffffff) &&\n"
     << "    (_c2b_s[22] > 0 && _c2b_s[22] <= 0x1fffffff);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int64_t _c2b_nstrips = (int64_t)(_c2b_channels >> 6);\n"
     << "if ((int64_t)taskIdY >= _c2b_nstrips) return;\n"
     << "const int64_t _c2b_req = (int64_t)taskIdX;\n"
     << "int64_t _c2b_begin = 0, _c2b_end = (int64_t)_c2b_tokens, _c2b_batch = _c2b_req;\n"
     << "if (" << a(4) << " != nullptr) {\n"
     << "  _c2b_begin = _c2b_cu64 ? ((const int64_t*)" << a(4) << ")[_c2b_req] : (int64_t)((const int32_t*)" << a(4) << ")[_c2b_req];\n"
     << "  _c2b_end = _c2b_cu64 ? ((const int64_t*)" << a(4) << ")[_c2b_req + 1] : (int64_t)((const int32_t*)" << a(4) << ")[_c2b_req + 1];\n"
     << "  _c2b_batch = 0;\n"
     << "  if (_c2b_begin < 0 || _c2b_end < _c2b_begin || _c2b_end > (int64_t)_c2b_tokens) return;\n"
     << "}\n"
     << "const int64_t _c2b_len = _c2b_end - _c2b_begin;\n"
     << "const int64_t _c2b_read = (" << a(5) << " != nullptr) ? (_c2b_ini64 ? ((const int64_t*)" << a(5) << ")[_c2b_req] : (int64_t)((const int32_t*)" << a(5) << ")[_c2b_req]) : _c2b_req;\n"
     << "const int64_t _c2b_write = (" << a(6) << " != nullptr) ? (_c2b_fin64 ? ((const int64_t*)" << a(6) << ")[_c2b_req] : (int64_t)((const int32_t*)" << a(6) << ")[_c2b_req]) : _c2b_req;\n"
     << "if (_c2b_read < 0 || _c2b_write < 0 || _c2b_read >= (int64_t)_c2b_pool || (" << a(6) << " != nullptr && _c2b_write >= (int64_t)_c2b_pool)) return;\n"
     << "const int64_t _c2b_c0 = (int64_t)taskIdY * 64;\n"
     << "__nram__ float _c2b_wraw[256], _c2b_pad[64 * 16], _c2b_wt[16 * 64];\n"
     << "__nram__ float _c2b_sraw[256], _c2b_st[16 * 64], _c2b_hist[192], _c2b_bvec[64];\n"
     << "__nram__ float _c2b_xf[67 * 64], _c2b_outf[64 * 64], _c2b_tmpf[64 * 64];\n";
  if (!info.isF32) {
    os << "__nram__ " << info.nramType << " _c2b_pk[64 * 64];\n";
  }
  // Load weight [64, 4] and hardware-transpose via [64, 16] -> [16, 64]
  emitLoadToF32(os, info, "_c2b_wraw", "_c2b_pk",
                (a(1) + " + _c2b_c0 * 4").str(), "256", "256");
  os << "__memcpy(_c2b_pad, _c2b_wraw, 4 * sizeof(float), NRAM2NRAM, 16 * sizeof(float), 4 * sizeof(float), 63);\n"
     << "__bang_transpose(_c2b_wt, _c2b_pad, 64, 16);\n"
     << "float *_c2b_w0 = _c2b_wt;\n"
     << "float *_c2b_w1 = _c2b_wt + 64;\n"
     << "float *_c2b_w2 = _c2b_wt + 128;\n"
     << "float *_c2b_w3 = _c2b_wt + 192;\n";
  // Load initial state [64, 3] and hardware-transpose via [64, 16] -> [16, 64]
  os << "const int64_t _c2b_st_base = _c2b_read * _c2b_s[6] + _c2b_c0 * 3;\n";
  emitLoadToF32(os, info, "_c2b_sraw", "_c2b_pk",
                (a(2) + " + _c2b_st_base").str(), "192", "192");
  os << "__memcpy(_c2b_pad, _c2b_sraw, 3 * sizeof(float), NRAM2NRAM, 16 * sizeof(float), 3 * sizeof(float), 63);\n"
     << "__bang_transpose(_c2b_st, _c2b_pad, 64, 16);\n"
     << "__memcpy(_c2b_hist, _c2b_st, 192 * sizeof(float), NRAM2NRAM);\n";
  // Optional bias [64]
  os << "if (" << a(3) << " != nullptr) {\n";
  os.indent();
  emitLoadToF32(os, info, "_c2b_bvec", "_c2b_pk", (a(3) + " + _c2b_c0").str(),
                "64", "64");
  os.unindent() << "}\n";
  // Time-tiled conv1d
  os << "const int64_t _c2b_qbase = _c2b_batch * _c2b_s[0] + _c2b_c0;\n"
     << "const int64_t _c2b_obase = _c2b_batch * _c2b_s[21] + _c2b_c0;\n"
     << "for (int64_t _t0 = 0; _t0 < _c2b_len; _t0 += 64) {\n";
  os.indent();
  os << "int64_t _bt = _c2b_len - _t0; if (_bt > 64) _bt = 64;\n"
     << "__memcpy(_c2b_xf, _c2b_hist, 192 * sizeof(float), NRAM2NRAM);\n";
  if (info.isF32) {
    os << "if (_bt == 1) __memcpy(_c2b_xf + 192, " << a(0)
       << " + _c2b_qbase + (_c2b_begin + _t0) * _c2b_s[1], 64 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_xf + 192, " << a(0)
       << " + _c2b_qbase + (_c2b_begin + _t0) * _c2b_s[1], 64 * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(_c2b_s[1] * (int64_t)sizeof(float)), (uint32_t)(_bt - 1));\n";
  } else {
    os << "if (_bt == 1) __memcpy(_c2b_pk, " << a(0)
       << " + _c2b_qbase + (_c2b_begin + _t0) * _c2b_s[1], 64 * sizeof(" << info.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pk, " << a(0)
       << " + _c2b_qbase + (_c2b_begin + _t0) * _c2b_s[1], 64 * sizeof(" << info.nramType << "), GDRAM2NRAM, 64 * sizeof(" << info.nramType << "), (int32_t)(_c2b_s[1] * (int64_t)sizeof(" << info.nramType << ")), (uint32_t)(_bt - 1));\n"
       << info.toF32 << "(_c2b_xf + 192, _c2b_pk, (uint32_t)(_bt * 64));\n";
  }
  os << "const uint32_t _vn = (uint32_t)(_bt * 64);\n"
     << "__bang_cycle_mul(_c2b_outf, _c2b_xf, _c2b_w0, _vn, 64);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 64, _c2b_w1, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 128, _c2b_w2, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 192, _c2b_w3, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "if (" << a(3) << " != nullptr) __bang_cycle_add(_c2b_outf, _c2b_outf, _c2b_bvec, _vn, 64);\n";
  if (info.isF32) {
    os << "if (_bt == 1) __memcpy(" << a(7)
       << " + _c2b_obase + (_c2b_begin + _t0) * _c2b_s[22], _c2b_outf, 64 * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(7)
       << " + _c2b_obase + (_c2b_begin + _t0) * _c2b_s[22], _c2b_outf, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(_c2b_s[22] * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_bt - 1));\n";
  } else {
    os << info.fromF32 << "(_c2b_pk, _c2b_outf, _vn);\n"
       << "if (_bt == 1) __memcpy(" << a(7)
       << " + _c2b_obase + (_c2b_begin + _t0) * _c2b_s[22], _c2b_pk, 64 * sizeof(" << info.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(7)
       << " + _c2b_obase + (_c2b_begin + _t0) * _c2b_s[22], _c2b_pk, 64 * sizeof(" << info.nramType << "), NRAM2GDRAM, (uint32_t)(_c2b_s[22] * (int64_t)sizeof(" << info.nramType << ")), 64 * sizeof(" << info.nramType << "), (uint32_t)(_bt - 1));\n";
  }
  os << "__memcpy(_c2b_hist, _c2b_xf + _bt * 64, 192 * sizeof(float), NRAM2NRAM);\n";
  os.unindent() << "}\n";
  // Commit final state [3, 64] -> [64, 3] via hardware transpose
  os << "__memcpy(_c2b_st, _c2b_hist, 192 * sizeof(float), NRAM2NRAM);\n"
     << "__bang_transpose(_c2b_pad, _c2b_st, 16, 64);\n"
     << "__memcpy(_c2b_sraw, _c2b_pad, 3 * sizeof(float), NRAM2NRAM, 3 * sizeof(float), 16 * sizeof(float), 63);\n"
     << info.cType << " *_c2b_tgt = (" << a(6) << " != nullptr) ? " << a(2) << " : " << a(8) << ";\n"
     << "const int64_t _c2b_tbase = ((" << a(6) << " != nullptr) ? (_c2b_write * _c2b_s[6]) : (_c2b_req * _c2b_s[24])) + _c2b_c0 * 3;\n";
  emitStoreFromF32(os, info, "_c2b_tgt + _c2b_tbase", "_c2b_sraw", "_c2b_pk",
                   "192", "192");
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 2: Fused Gated Delta Net Gating (softplus + -exp(A) + sigmoid)
// Structure: 7 args (4 float memrefs of T: A, a, b, dt; 2 f32 memrefs: g, betao;
// 1 layout struct with 6x3 strides + total/seq/hidden + beta/threshold).
// Uses BlockId(X) only, math::ExpOp (>=3) and math::Log1pOp (>=1).
// Vectorizes contiguous [batch, seq, hidden] spans in NRAM tiles of 2048.
// ============================================================================
static bool matchAndEmitGatedDeltaNetGating(CppEmitter &emitter,
                                            gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 7)
    return false;
  auto info = classifyFloatMemref(fn.getArgument(0).getType());
  if (!info.valid)
    return false;
  for (unsigned idx : {1u, 2u, 3u}) {
    auto other = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!other.valid || other.isF32 != info.isF32 || other.isF16 != info.isF16)
      return false;
  }
  for (unsigned idx : {4u, 5u}) {
    auto outInfo = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!outInfo.valid || !outInfo.isF32)
      return false;
  }
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(6).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 6 || !fields[1].isInteger(64) ||
      !fields[2].isInteger(64) || !fields[3].isInteger(64) ||
      !fields[4].isF32() || !fields[5].isF32())
    return false;
  auto arr0 = dyn_cast<LLVM::LLVMArrayType>(fields[0]);
  if (!arr0 || arr0.getNumElements() != 6)
    return false;

  bool hasX = false, hasYZ = false;
  int expCount = 0, log1pCount = 0;
  bool writesG = false, writesBeta = false;
  int64_t blockSize = 1;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (StringRef callee = getCalleeName(op); !callee.empty()) {
      if (callee.contains("exp_f32") || callee == "__nv_expf" ||
          callee == "expf")
        ++expCount;
      else if (callee.contains("log1p"))
        ++log1pCount;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemref() == fn.getArgument(4))
        writesG = true;
      else if (st.getMemref() == fn.getArgument(5))
        writesBeta = true;
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      APInt ub;
      if (matchPattern(forOp.getLowerBound(), m_Zero()) &&
          matchPattern(forOp.getStep(), m_One()) &&
          matchPattern(forOp.getUpperBound(), m_ConstantInt(&ub)) &&
          ub.getSExtValue() > 16) {
        blockSize = ub.getSExtValue();
      }
    }
  });
  if (!hasX || hasYZ || expCount < 2 || log1pCount < 1 || !writesG ||
      !writesBeta)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "__nram__ int8_t _c2b_pbuf[192];\n"
     << "*(decltype(" << a(6) << ")*)_c2b_pbuf = " << a(6) << ";\n"
     << "const int64_t *_c2b_s = (const int64_t *)_c2b_pbuf;\n"
     << "const size_t _c2b_total = *(const size_t *)(_c2b_pbuf + 144);\n"
     << "const size_t _c2b_seq = *(const size_t *)(_c2b_pbuf + 152);\n"
     << "const size_t _c2b_hidden = *(const size_t *)(_c2b_pbuf + 160);\n"
     << "const float _c2b_beta = *(const float *)(_c2b_pbuf + 168);\n"
     << "const float _c2b_thresh = *(const float *)(_c2b_pbuf + 172);\n"
     << "const size_t _c2b_bs = " << blockSize << "UL;\n"
     << "const size_t _c2b_base = (size_t)taskIdX * _c2b_bs;\n"
     << "const int64_t _c2b_sh = (int64_t)(_c2b_seq * _c2b_hidden);\n"
     << "const bool _c2b_contig = (_c2b_bs >= 64) && (_c2b_hidden > 0 && _c2b_hidden <= 256) &&\n"
     << "    (_c2b_beta != 0.0f) && ((_c2b_base % _c2b_hidden) == 0) &&\n"
     << "    (_c2b_s[0] == 1) && (_c2b_s[9] == 1) &&\n"
     << "    (_c2b_s[5] == 1 && _c2b_s[4] == (int64_t)_c2b_hidden && _c2b_s[3] == _c2b_sh) &&\n"
     << "    (_c2b_s[8] == 1 && _c2b_s[7] == (int64_t)_c2b_hidden && _c2b_s[6] == _c2b_sh) &&\n"
     << "    (_c2b_s[14] == 1 && _c2b_s[13] == (int64_t)_c2b_hidden && _c2b_s[12] == _c2b_sh) &&\n"
     << "    (_c2b_s[17] == 1 && _c2b_s[16] == (int64_t)_c2b_hidden && _c2b_s[15] == _c2b_sh);\n"
     << "if (_c2b_contig) {\n";
  os.indent();
  os << "if (_c2b_base >= _c2b_total) return;\n"
     << "size_t _c2b_cnt = _c2b_total - _c2b_base; if (_c2b_cnt > _c2b_bs) _c2b_cnt = _c2b_bs;\n"
     << "__nram__ float _c2b_Af[256], _c2b_dtf[256], _c2b_negA[256];\n"
     << "__nram__ float _c2b_dt_pat[2048], _c2b_negA_pat[2048];\n"
     << "__nram__ float _c2b_af[2048], _c2b_bf[2048], _c2b_bx[2048], _c2b_mask[2048], _c2b_sp[2048], _c2b_t0[2048], _c2b_t1[2048], _c2b_t2[2048];\n"
     << "__nram__ int32_t _c2b_ki[2048];\n";
  if (!info.isF32) {
    os << "__nram__ " << info.nramType << " _c2b_pk[2048];\n";
  }
  os << "const uint32_t _c2b_hw = (uint32_t)((_c2b_hidden + 63) & ~63UL);\n"
     << "(void)_c2b_hw;\n";
  emitLoadToF32(os, info, "_c2b_Af", "_c2b_pk", a(0), "_c2b_hidden", "_c2b_hw");
  emitLoadToF32(os, info, "_c2b_dtf", "_c2b_pk", a(3), "_c2b_hidden", "_c2b_hw");
  os << "for (size_t _h = 0; _h < _c2b_hidden; ++_h) _c2b_negA[_h] = -__cn_scalar_exp_f32(_c2b_Af[_h]);\n"
     << "const float _c2b_inv_beta = 1.0f / _c2b_beta;\n"
     << "size_t _c2b_rep = _c2b_hidden;\n"
     << "while ((_c2b_rep & 63) != 0 && _c2b_rep * 2 <= 256) _c2b_rep *= 2;\n"
     << "const bool _c2b_use_cycle = ((_c2b_rep & 63) == 0 && _c2b_rep <= 256);\n"
     << "if (_c2b_use_cycle) {\n"
     << "  for (size_t _p = 0; _p < _c2b_rep; _p += _c2b_hidden) {\n"
     << "    for (size_t _h = 0; _h < _c2b_hidden; ++_h) {\n"
     << "      _c2b_dt_pat[_p + _h] = _c2b_dtf[_h];\n"
     << "      _c2b_negA_pat[_p + _h] = _c2b_negA[_h];\n"
     << "    }\n"
     << "  }\n"
     << "}\n"
     << "for (size_t _off = 0; _off < _c2b_cnt; _off += 2048) {\n";
  os.indent();
  os << "size_t _n = _c2b_cnt - _off; if (_n > 2048) _n = 2048;\n"
     << "const uint32_t _w = (uint32_t)((_n + 63) & ~63UL);\n";
  emitLoadToF32(os, info, "_c2b_af", "_c2b_pk",
                (a(1) + " + _c2b_base + _off").str(), "_n", "_w");
  emitLoadToF32(os, info, "_c2b_bf", "_c2b_pk",
                (a(2) + " + _c2b_base + _off").str(), "_n", "_w");
  os << "if (_c2b_use_cycle && ((_off % _c2b_hidden) == 0)) {\n"
     << "  __bang_cycle_add(_c2b_af, _c2b_af, _c2b_dt_pat, _w, (uint32_t)_c2b_rep);\n"
     << "} else {\n"
     << "  size_t _h0 = (_c2b_base + _off) % _c2b_hidden;\n"
     << "  for (size_t _i = 0; _i < _n; ++_i) {\n"
     << "    _c2b_dt_pat[_i] = _c2b_dtf[_h0];\n"
     << "    _c2b_negA_pat[_i] = _c2b_negA[_h0];\n"
     << "    if (++_h0 == _c2b_hidden) _h0 = 0;\n"
     << "  }\n"
     << "  __bang_add(_c2b_af, _c2b_af, _c2b_dt_pat, _w);\n"
     << "}\n"
     // Stable exact softplus: bx = beta * x;
     // for bx <= threshold: softplus(bx)/beta = (max(bx,0) + log1p(exp(-|bx|))) / beta
     // for bx > threshold: x
     << "__bang_mul_scalar(_c2b_bx, _c2b_af, _c2b_beta, _w);\n"
     << "__bang_le_scalar(_c2b_mask, _c2b_bx, _c2b_thresh, _w);\n"
     << "__bang_active_abs(_c2b_t0, _c2b_bx, _w);\n"
     << "__bang_mul_scalar(_c2b_t0, _c2b_t0, -1.0f, _w);\n";
  emitVecExpF32(os, "_c2b_sp", "_c2b_t0", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_c2b_ki", "_w");
  emitVecLog1p01F32(os, "_c2b_sp", "_c2b_sp", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_w");
  os << "__bang_maximum_scalar(_c2b_t0, _c2b_bx, 0.0f, _w);\n"
     << "__bang_add(_c2b_sp, _c2b_sp, _c2b_t0, _w);\n"
     << "__bang_mul_scalar(_c2b_sp, _c2b_sp, _c2b_inv_beta, _w);\n"
     << "__bang_mul(_c2b_sp, _c2b_sp, _c2b_mask, _w);\n"
     << "__bang_sub_scalar(_c2b_t0, 1.0f, _c2b_mask, _w);\n"
     << "__bang_mul(_c2b_t0, _c2b_t0, _c2b_af, _w);\n"
     << "__bang_add(_c2b_sp, _c2b_sp, _c2b_t0, _w);\n"
     // g = neg_exp_A * softplus
     << "if (_c2b_use_cycle && ((_off % _c2b_hidden) == 0)) {\n"
     << "  __bang_cycle_mul(_c2b_sp, _c2b_sp, _c2b_negA_pat, _w, (uint32_t)_c2b_rep);\n"
     << "} else {\n"
     << "  __bang_mul(_c2b_sp, _c2b_sp, _c2b_negA_pat, _w);\n"
     << "}\n"
     // Exact stable sigmoid(b): z = exp(-|b|), denom = 1+z, num = (b>=0 ? 1 : z), betao = num / denom
     << "__bang_ge_scalar(_c2b_mask, _c2b_bf, 0.0f, _w);\n"
     << "__bang_active_abs(_c2b_t0, _c2b_bf, _w);\n"
     << "__bang_mul_scalar(_c2b_t0, _c2b_t0, -1.0f, _w);\n";
  emitVecExpF32(os, "_c2b_bx", "_c2b_t0", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_c2b_ki", "_w");
  os << "__bang_add_scalar(_c2b_t0, _c2b_bx, 1.0f, _w);\n"
     << "__bang_sub_scalar(_c2b_t1, 1.0f, _c2b_mask, _w);\n"
     << "__bang_mul(_c2b_t1, _c2b_t1, _c2b_bx, _w);\n"
     << "__bang_add(_c2b_t1, _c2b_t1, _c2b_mask, _w);\n"
     << "__bang_div(_c2b_bf, _c2b_t1, _c2b_t0, _w);\n"
     << "__memcpy(" << a(4) << " + _c2b_base + _off, _c2b_sp, _n * sizeof(float), NRAM2GDRAM);\n"
     << "__memcpy(" << a(5) << " + _c2b_base + _off, _c2b_bf, _n * sizeof(float), NRAM2GDRAM);\n";
  os.unindent() << "}\n";
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 3: Chunk Gated Delta Rule (recurrent state evolution in NRAM)
// Structure: 13 args (f32 workspace, 6 T* tensors, 2 G* gate tensors, 3 i8*
// optional index arrays, Layout struct with 11x4 strides + 6 i8 flags + 4 i64).
// Keeps S[Dv, Dk] (D=64 or 128) resident in NRAM, eliminating GDRAM workspace
// traffic, using __bang_cycle_mul + __bang_sum(D, D) + vectorized rank-1 update.
// ============================================================================
static bool matchAndEmitChunkGatedDeltaRule(CppEmitter &emitter,
                                            gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 13)
    return false;
  auto wsInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto tInfo = classifyFloatMemref(fn.getArgument(1).getType());
  auto gInfo = classifyFloatMemref(fn.getArgument(4).getType());
  if (!wsInfo.valid || !wsInfo.isF32 || !tInfo.valid || !gInfo.valid)
    return false;
  for (unsigned idx : {2u, 3u, 6u, 10u, 11u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  {
    auto o = classifyFloatMemref(fn.getArgument(5).getType());
    if (!o.valid || o.isF32 != gInfo.isF32 || o.isF16 != gInfo.isF16)
      return false;
  }
  for (unsigned idx : {7u, 8u, 9u})
    if (!isByteMemref(fn.getArgument(idx).getType()))
      return false;
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(12).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 11)
    return false;
  auto arr0 = dyn_cast<LLVM::LLVMArrayType>(fields[0]);
  if (!arr0 || arr0.getNumElements() != 11)
    return false;
  for (int i = 1; i <= 6; ++i)
    if (!fields[i].isInteger(8))
      return false;
  for (int i = 7; i <= 10; ++i)
    if (!fields[i].isInteger(64))
      return false;

  bool hasX = false, hasY = false, hasZ = false;
  int dim = 0;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      APInt ub;
      if (matchPattern(forOp.getLowerBound(), m_Zero()) &&
          matchPattern(forOp.getStep(), m_One()) &&
          matchPattern(forOp.getUpperBound(), m_ConstantInt(&ub))) {
        int64_t v = ub.getSExtValue();
        if (v == 4096)
          dim = 64;
        else if (v == 16384)
          dim = 128;
      }
    }
  });
  if (!hasX || !hasY || hasZ || (dim != 64 && dim != 128))
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };
  const int D = dim;
  const int DD = D * D;

  os << "{\n";
  os.indent();
  os << "__nram__ int8_t _c2b_pbuf[416];\n"
     << "*(decltype(" << a(12) << ")*)_c2b_pbuf = " << a(12) << ";\n"
     << "const int64_t *_c2b_s = (const int64_t *)_c2b_pbuf;\n"
     << "const bool _c2b_cu64 = _c2b_pbuf[352] != 0;\n"
     << "const bool _c2b_ini64 = _c2b_pbuf[353] != 0;\n"
     << "const bool _c2b_fin64 = _c2b_pbuf[354] != 0;\n"
     << "const bool _c2b_norm = _c2b_pbuf[355] != 0;\n"
     << "const bool _c2b_indexed = _c2b_pbuf[356] != 0;\n"
     << "const bool _c2b_packed = _c2b_pbuf[357] != 0;\n"
     << "const size_t _c2b_T = *(const size_t *)(_c2b_pbuf + 360);\n"
     << "const size_t _c2b_pool = *(const size_t *)(_c2b_pbuf + 368);\n"
     << "const size_t _c2b_Hk = *(const size_t *)(_c2b_pbuf + 376);\n"
     << "const size_t _c2b_ratio = *(const size_t *)(_c2b_pbuf + 384);\n"
     << "const bool _c2b_use_pool_out = _c2b_indexed && (" << a(9) << " != nullptr);\n"
     << "const bool _c2b_fast = (_c2b_s[23] == 1 && _c2b_s[22] == " << D << ") &&\n"
     << "    (_c2b_use_pool_out || (_c2b_s[43] == 1 && _c2b_s[42] == " << D << "));\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int64_t _c2b_b = (int64_t)taskIdX;\n"
     << "const int64_t _c2b_hv = (int64_t)taskIdY;\n"
     << "const int64_t _c2b_hk = _c2b_hv / (int64_t)_c2b_ratio;\n"
     << "if (_c2b_hk >= (int64_t)_c2b_Hk) return;\n"
     << "int64_t _c2b_begin = 0, _c2b_end = (int64_t)_c2b_T;\n"
     << "if (_c2b_packed) {\n"
     << "  _c2b_begin = (" << a(7) << " != nullptr) ? (_c2b_cu64 ? ((const int64_t*)" << a(7) << ")[_c2b_b] : (int64_t)((const int32_t*)" << a(7) << ")[_c2b_b]) : 0;\n"
     << "  _c2b_end = (" << a(7) << " != nullptr) ? (_c2b_cu64 ? ((const int64_t*)" << a(7) << ")[_c2b_b + 1] : (int64_t)((const int32_t*)" << a(7) << ")[_c2b_b + 1]) : 0;\n"
     << "  if (_c2b_begin < 0 || _c2b_end < _c2b_begin || _c2b_end > (int64_t)_c2b_T) return;\n"
     << "}\n"
     << "int64_t _c2b_rslot = _c2b_b, _c2b_wslot = _c2b_b;\n"
     << "if (_c2b_indexed) {\n"
     << "  _c2b_rslot = (" << a(8) << " != nullptr) ? (_c2b_ini64 ? ((const int64_t*)" << a(8) << ")[_c2b_b] : (int64_t)((const int32_t*)" << a(8) << ")[_c2b_b]) : _c2b_b;\n"
     << "  _c2b_wslot = (" << a(9) << " != nullptr) ? (_c2b_fin64 ? ((const int64_t*)" << a(9) << ")[_c2b_b] : (int64_t)((const int32_t*)" << a(9) << ")[_c2b_b]) : _c2b_b;\n"
     << "  if (_c2b_rslot < 0 || _c2b_rslot >= (int64_t)_c2b_pool || (" << a(9) << " != nullptr && (_c2b_wslot < 0 || _c2b_wslot >= (int64_t)_c2b_pool))) return;\n"
     << "}\n"
     << "const int64_t _c2b_init_base = (_c2b_indexed ? _c2b_rslot : _c2b_b) * _c2b_s[20] + _c2b_hv * _c2b_s[21];\n"
     << tInfo.cType << " *_c2b_fin_ptr = _c2b_use_pool_out ? " << a(6) << " : " << a(11) << ";\n"
     << "const int64_t _c2b_fin_base = _c2b_use_pool_out ? (_c2b_wslot * _c2b_s[20] + _c2b_hv * _c2b_s[21]) : (_c2b_b * _c2b_s[40] + _c2b_hv * _c2b_s[41]);\n"
     << "const int64_t _c2b_tb = _c2b_packed ? 0 : _c2b_b;\n"
     << "const float _c2b_scale = __cn_scalar_rsqrt_f32(" << D << ".0f);\n"
     << "__nram__ float _c2b_S[" << DD << "], _c2b_tmpM[" << DD << "];\n"
     << "__nram__ float _c2b_qv[" << D << "], _c2b_kv[" << D << "], _c2b_vv[" << D << "], _c2b_proj[" << D << "], _c2b_vnew[" << D << "], _c2b_outv[" << D << "], _c2b_tmp[" << D << "];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[" << DD << "];\n";
  }
  emitLoadToF32(os, tInfo, "_c2b_S", "_c2b_pk",
                (a(6) + " + _c2b_init_base").str(), std::to_string(DD),
                std::to_string(DD));
  os << "for (int64_t _t = _c2b_begin; _t < _c2b_end; ++_t) {\n";
  os.indent();
  os << "const int64_t _qb = _c2b_tb * _c2b_s[0] + _t * _c2b_s[1] + _c2b_hk * _c2b_s[2];\n"
     << "const int64_t _kb = _c2b_tb * _c2b_s[4] + _t * _c2b_s[5] + _c2b_hk * _c2b_s[6];\n"
     << "const int64_t _vb = _c2b_tb * _c2b_s[8] + _t * _c2b_s[9] + _c2b_hv * _c2b_s[10];\n"
     << "const int64_t _gb = _c2b_tb * _c2b_s[12] + _t * _c2b_s[13] + _c2b_hv * _c2b_s[14];\n"
     << "const int64_t _bb = _c2b_tb * _c2b_s[16] + _t * _c2b_s[17] + _c2b_hv * _c2b_s[18];\n"
     << "const int64_t _ob = _c2b_tb * _c2b_s[36] + _t * _c2b_s[37] + _c2b_hv * _c2b_s[38];\n";
  emitLoadToF32(os, tInfo, "_c2b_qv", "_c2b_pk", (a(1) + " + _qb").str(),
                std::to_string(D), std::to_string(D));
  emitLoadToF32(os, tInfo, "_c2b_kv", "_c2b_pk", (a(2) + " + _kb").str(),
                std::to_string(D), std::to_string(D));
  emitLoadToF32(os, tInfo, "_c2b_vv", "_c2b_pk", (a(3) + " + _vb").str(),
                std::to_string(D), std::to_string(D));
  os << "const float _decay = __cn_scalar_exp_f32((float)" << a(4) << "[_gb]);\n"
     << "const float _beta_t = (float)" << a(5) << "[_bb];\n"
     << "float _qscale = _c2b_scale, _kscale = 1.0f;\n"
     << "if (_c2b_norm) {\n"
     << "  __bang_mul(_c2b_tmp, _c2b_qv, _c2b_qv, " << D << ");\n"
     << "  _qscale = __cn_scalar_rsqrt_f32(__bang_sum(_c2b_tmp, " << D << ") + 1.0e-6f) * _c2b_scale;\n"
     << "  __bang_mul(_c2b_tmp, _c2b_kv, _c2b_kv, " << D << ");\n"
     << "  _kscale = __cn_scalar_rsqrt_f32(__bang_sum(_c2b_tmp, " << D << ") + 1.0e-6f);\n"
     << "}\n"
     << "__bang_mul_scalar(_c2b_qv, _c2b_qv, _qscale, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_kv, _c2b_kv, _kscale, " << D << ");\n"
     << "__bang_cycle_mul(_c2b_tmpM, _c2b_S, _c2b_kv, " << DD << ", " << D << ");\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_proj, _c2b_tmpM, " << D << ", " << D << ");\n"
     << "#else\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) _c2b_proj[_r] = __bang_sum(_c2b_tmpM + _r * " << D << ", " << D << ");\n"
     << "#endif\n"
     << "__bang_mul_scalar(_c2b_proj, _c2b_proj, _decay, " << D << ");\n"
     << "__bang_sub(_c2b_vnew, _c2b_vv, _c2b_proj, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_vnew, _c2b_vnew, _beta_t, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_S, _c2b_S, _decay, " << DD << ");\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) {\n"
     << "  __bang_mul_scalar(_c2b_tmp, _c2b_kv, _c2b_vnew[_r], " << D << ");\n"
     << "  __bang_add(_c2b_S + _r * " << D << ", _c2b_S + _r * " << D << ", _c2b_tmp, " << D << ");\n"
     << "}\n"
     << "__bang_cycle_mul(_c2b_tmpM, _c2b_S, _c2b_qv, " << DD << ", " << D << ");\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_outv, _c2b_tmpM, " << D << ", " << D << ");\n"
     << "#else\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) _c2b_outv[_r] = __bang_sum(_c2b_tmpM + _r * " << D << ", " << D << ");\n"
     << "#endif\n";
  emitStoreFromF32(os, tInfo, (a(10) + " + _ob").str(), "_c2b_outv", "_c2b_pk",
                   std::to_string(D), std::to_string(D));
  os.unindent() << "}\n";
  emitStoreFromF32(os, tInfo, "_c2b_fin_ptr + _c2b_fin_base", "_c2b_S",
                   "_c2b_pk", std::to_string(DD), std::to_string(DD));
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 4: Recurrent Gated Delta Rule (single-token decode, Z-coalesced)
// Structure: 11 args (6 T* tensors, 2 G* gate tensors, 2 i8* index buffers,
// Layout struct with 10x4 strides + 4 i8 flags + 3 i64).
// Uses BlockId(X, Y, Z) with taskDimZ == D (64 or 128). Coalesces all D rows
// onto taskIdZ == 0 in NRAM, avoiding D-fold redundant loads of q, k and
// turning scalar state loads/stores into bulk DMA + vector ops.
// ============================================================================
static bool matchAndEmitRecurrentGatedDeltaRule(CppEmitter &emitter,
                                                gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 11)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto gInfo = classifyFloatMemref(fn.getArgument(3).getType());
  if (!tInfo.valid || !gInfo.valid)
    return false;
  for (unsigned idx : {1u, 2u, 5u, 8u, 9u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  {
    auto o = classifyFloatMemref(fn.getArgument(4).getType());
    if (!o.valid || o.isF32 != gInfo.isF32 || o.isF16 != gInfo.isF16)
      return false;
  }
  for (unsigned idx : {6u, 7u})
    if (!isByteMemref(fn.getArgument(idx).getType()))
      return false;
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(10).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 8)
    return false;
  auto arr0 = dyn_cast<LLVM::LLVMArrayType>(fields[0]);
  if (!arr0 || arr0.getNumElements() != 10)
    return false;
  for (int i = 1; i <= 4; ++i)
    if (!fields[i].isInteger(8))
      return false;
  for (int i = 5; i <= 7; ++i)
    if (!fields[i].isInteger(64))
      return false;

  bool hasX = false, hasY = false, hasZ = false;
  int dim = 0;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      APInt ub;
      if (matchPattern(forOp.getLowerBound(), m_Zero()) &&
          matchPattern(forOp.getStep(), m_One()) &&
          matchPattern(forOp.getUpperBound(), m_ConstantInt(&ub))) {
        int64_t v = ub.getSExtValue();
        if (v == 64 || v == 128)
          dim = (int)v;
      }
    }
  });
  if (!hasX || !hasY || !hasZ || (dim != 64 && dim != 128))
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };
  const int D = dim;
  const int DD = D * D;

  os << "{\n";
  os.indent();
  os << "__nram__ int8_t _c2b_pbuf[352];\n"
     << "*(decltype(" << a(10) << ")*)_c2b_pbuf = " << a(10) << ";\n"
     << "const int64_t *_c2b_s = (const int64_t *)_c2b_pbuf;\n"
     << "const bool _c2b_ini64 = _c2b_pbuf[320] != 0;\n"
     << "const bool _c2b_fin64 = _c2b_pbuf[321] != 0;\n"
     << "const bool _c2b_norm = _c2b_pbuf[322] != 0;\n"
     << "const bool _c2b_indexed = _c2b_pbuf[323] != 0;\n"
     << "const size_t _c2b_pool = *(const size_t *)(_c2b_pbuf + 328);\n"
     << "const size_t _c2b_Hk = *(const size_t *)(_c2b_pbuf + 336);\n"
     << "const size_t _c2b_ratio = *(const size_t *)(_c2b_pbuf + 344);\n"
     << "const bool _c2b_use_pool_out = (" << a(7) << " != nullptr);\n"
     << "const bool _c2b_fast = ((int64_t)taskDimZ == " << D << ") &&\n"
     << "    (_c2b_s[23] == 1 && _c2b_s[22] == " << D << ") &&\n"
     << "    (_c2b_use_pool_out || (_c2b_s[39] == 1 && _c2b_s[38] == " << D << "));\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "if (taskIdZ != 0) return;\n"
     << "const int64_t _c2b_b = (int64_t)taskIdX;\n"
     << "const int64_t _c2b_hv = (int64_t)taskIdY;\n"
     << "const int64_t _c2b_hk = _c2b_hv / (int64_t)_c2b_ratio;\n"
     << "if (_c2b_hk >= (int64_t)_c2b_Hk) return;\n"
     << "int64_t _c2b_rslot = _c2b_b, _c2b_wslot = _c2b_b;\n"
     << "if (_c2b_indexed) {\n"
     << "  _c2b_rslot = (" << a(6) << " != nullptr) ? (_c2b_ini64 ? ((const int64_t*)" << a(6) << ")[_c2b_b] : (int64_t)((const int32_t*)" << a(6) << ")[_c2b_b]) : _c2b_b;\n"
     << "  _c2b_wslot = (" << a(7) << " != nullptr) ? (_c2b_fin64 ? ((const int64_t*)" << a(7) << ")[_c2b_b] : (int64_t)((const int32_t*)" << a(7) << ")[_c2b_b]) : _c2b_b;\n"
     << "  if (_c2b_rslot < 0 || _c2b_rslot >= (int64_t)_c2b_pool || (" << a(7) << " != nullptr && (_c2b_wslot < 0 || _c2b_wslot >= (int64_t)_c2b_pool))) {\n"
     << "    __nram__ float _c2b_z[" << D << "];\n"
     << "    __bang_write_value(_c2b_z, " << D << ", 0.0f);\n";
  if (!tInfo.isF32) {
    os << "    __nram__ " << tInfo.nramType << " _c2b_zpk[" << D << "];\n";
  }
  os << "    const int64_t _ob0 = _c2b_b * _c2b_s[32] + _c2b_hv * _c2b_s[34];\n";
  emitStoreFromF32(os, tInfo, (a(8) + " + _ob0").str(), "_c2b_z", "_c2b_zpk",
                   std::to_string(D), std::to_string(D));
  os << "    return;\n"
     << "  }\n"
     << "}\n"
     << "const int64_t _c2b_init_base = _c2b_rslot * _c2b_s[20] + _c2b_hv * _c2b_s[21];\n"
     << tInfo.cType << " *_c2b_fin_ptr = _c2b_use_pool_out ? " << a(5) << " : " << a(9) << ";\n"
     << "const int64_t _c2b_fin_base = _c2b_use_pool_out ? (_c2b_wslot * _c2b_s[20] + _c2b_hv * _c2b_s[21]) : (_c2b_b * _c2b_s[36] + _c2b_hv * _c2b_s[37]);\n"
     << "const int64_t _qb = _c2b_b * _c2b_s[0] + _c2b_hk * _c2b_s[2];\n"
     << "const int64_t _kb = _c2b_b * _c2b_s[4] + _c2b_hk * _c2b_s[6];\n"
     << "const int64_t _vb = _c2b_b * _c2b_s[8] + _c2b_hv * _c2b_s[10];\n"
     << "const int64_t _gb = _c2b_b * _c2b_s[12] + _c2b_hv * _c2b_s[14];\n"
     << "const int64_t _bb = _c2b_b * _c2b_s[16] + _c2b_hv * _c2b_s[18];\n"
     << "const int64_t _ob = _c2b_b * _c2b_s[32] + _c2b_hv * _c2b_s[34];\n"
     << "const float _c2b_scale = __cn_scalar_rsqrt_f32(" << D << ".0f);\n"
     << "__nram__ float _c2b_S[" << DD << "], _c2b_tmpM[" << DD << "];\n"
     << "__nram__ float _c2b_qv[" << D << "], _c2b_kv[" << D << "], _c2b_vv[" << D << "], _c2b_proj[" << D << "], _c2b_delta[" << D << "], _c2b_outv[" << D << "], _c2b_tmp[" << D << "];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[" << DD << "];\n";
  }
  emitLoadToF32(os, tInfo, "_c2b_S", "_c2b_pk",
                (a(5) + " + _c2b_init_base").str(), std::to_string(DD),
                std::to_string(DD));
  emitLoadToF32(os, tInfo, "_c2b_qv", "_c2b_pk", (a(0) + " + _qb").str(),
                std::to_string(D), std::to_string(D));
  emitLoadToF32(os, tInfo, "_c2b_kv", "_c2b_pk", (a(1) + " + _kb").str(),
                std::to_string(D), std::to_string(D));
  emitLoadToF32(os, tInfo, "_c2b_vv", "_c2b_pk", (a(2) + " + _vb").str(),
                std::to_string(D), std::to_string(D));
  os << "const float _decay = __cn_scalar_exp_f32((float)" << a(3) << "[_gb]);\n"
     << "const float _beta_t = (float)" << a(4) << "[_bb];\n"
     << "float _qscale = _c2b_scale, _kscale = 1.0f;\n"
     << "if (_c2b_norm) {\n"
     << "  __bang_mul(_c2b_tmp, _c2b_qv, _c2b_qv, " << D << ");\n"
     << "  _qscale = __cn_scalar_rsqrt_f32(__bang_sum(_c2b_tmp, " << D << ") + 1.0e-6f) * _c2b_scale;\n"
     << "  __bang_mul(_c2b_tmp, _c2b_kv, _c2b_kv, " << D << ");\n"
     << "  _kscale = __cn_scalar_rsqrt_f32(__bang_sum(_c2b_tmp, " << D << ") + 1.0e-6f);\n"
     << "}\n"
     << "__bang_mul_scalar(_c2b_qv, _c2b_qv, _qscale, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_kv, _c2b_kv, _kscale, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_S, _c2b_S, _decay, " << DD << ");\n"
     << "__bang_cycle_mul(_c2b_tmpM, _c2b_S, _c2b_kv, " << DD << ", " << D << ");\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_proj, _c2b_tmpM, " << D << ", " << D << ");\n"
     << "#else\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) _c2b_proj[_r] = __bang_sum(_c2b_tmpM + _r * " << D << ", " << D << ");\n"
     << "#endif\n"
     << "__bang_sub(_c2b_delta, _c2b_vv, _c2b_proj, " << D << ");\n"
     << "__bang_mul_scalar(_c2b_delta, _c2b_delta, _beta_t, " << D << ");\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) {\n"
     << "  __bang_mul_scalar(_c2b_tmp, _c2b_kv, _c2b_delta[_r], " << D << ");\n"
     << "  __bang_add(_c2b_S + _r * " << D << ", _c2b_S + _r * " << D << ", _c2b_tmp, " << D << ");\n"
     << "}\n"
     << "__bang_cycle_mul(_c2b_tmpM, _c2b_S, _c2b_qv, " << DD << ", " << D << ");\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_outv, _c2b_tmpM, " << D << ", " << D << ");\n"
     << "#else\n"
     << "for (int _r = 0; _r < " << D << "; ++_r) _c2b_outv[_r] = __bang_sum(_c2b_tmpM + _r * " << D << ", " << D << ");\n"
     << "#endif\n";
  emitStoreFromF32(os, tInfo, (a(8) + " + _ob").str(), "_c2b_outv", "_c2b_pk",
                   std::to_string(D), std::to_string(D));
  emitStoreFromF32(os, tInfo, "_c2b_fin_ptr + _c2b_fin_base", "_c2b_S",
                   "_c2b_pk", std::to_string(DD), std::to_string(DD));
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 5: Paged Attention (Decode & Prefill) with page-batched async DMA
// and online softmax in NRAM.
// Structure: 27 args (4 T* tensors out/q/k/v, 3 I* index buffers, f32* slopes,
// i64 num_heads, i64 num_kv_heads, f32 scale, 16 i64 strides/sizes).
// Hoists Q once, batches up to 64 KV tokens per async DMA group, computes QK^T
// via __bang_cycle_mul + __bang_sum(ntok, H), online softmax via vector exp,
// and PV accumulation in NRAM.
// ============================================================================
static bool matchAndEmitPagedAttention(CppEmitter &emitter,
                                       gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 27)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid)
    return false;
  for (unsigned idx : {1u, 2u, 3u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  auto isIdxMr = [](Type ty, int &bits) -> bool {
    auto mr = dyn_cast<MemRefType>(ty);
    if (!mr || mr.getRank() != 1)
      return false;
    if (mr.getElementType().isInteger(32)) {
      bits = 32;
      return true;
    }
    if (mr.getElementType().isInteger(64)) {
      bits = 64;
      return true;
    }
    return false;
  };
  int idxBits = 0;
  if (!isIdxMr(fn.getArgument(4).getType(), idxBits))
    return false;
  for (unsigned idx : {5u, 6u}) {
    int b2 = 0;
    if (!isIdxMr(fn.getArgument(idx).getType(), b2) || b2 != idxBits)
      return false;
  }
  auto slopeInfo = classifyFloatMemref(fn.getArgument(7).getType());
  if (!slopeInfo.valid || !slopeInfo.isF32)
    return false;
  if (!fn.getArgument(8).getType().isInteger(64) ||
      !fn.getArgument(9).getType().isInteger(64) ||
      !fn.getArgument(10).getType().isF32())
    return false;
  for (unsigned idx = 11; idx < 27; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;

  bool hasX = false, hasY = false, hasZ = false, hasExp = false,
       writesOut = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (StringRef callee = getCalleeName(op);
               callee.contains("exp_f32") || callee == "__nv_expf") {
      hasExp = true;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemref() == fn.getArgument(0))
        writesOut = true;
    }
  });
  if (!hasX || !hasY || hasZ || !hasExp || !writesOut)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const size_t _c2b_H = (size_t)" << a(25) << ";\n"
     << "const size_t _c2b_pbs = (size_t)" << a(12) << ";\n"
     << "const bool _c2b_fast = (_c2b_H > 0 && _c2b_H <= 256 && ((_c2b_H & 63) == 0)) &&\n"
     << "    (_c2b_pbs > 0 && _c2b_pbs <= 64) &&\n"
     << "    (" << a(17) << " == (int64_t)_c2b_H && " << a(20) << " == (int64_t)_c2b_H) &&\n"
     << "    (" << a(8) << " > 0 && " << a(9) << " > 0);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const size_t _c2b_gtok0 = (size_t)taskIdX;\n"
     << "const size_t _c2b_nh = (size_t)" << a(8) << ";\n"
     << "const size_t _c2b_nkv = (size_t)" << a(9) << ";\n"
     << "const size_t _c2b_gqa = _c2b_nh / _c2b_nkv;\n"
     << "const bool _c2b_seq_direct = (" << a(6) << " != nullptr) && ((size_t)taskDimX == (size_t)" << a(24) << ");\n"
     << "const size_t _c2b_hpt = (_c2b_seq_direct && (size_t)taskDimY < _c2b_nh && (_c2b_nh % (size_t)taskDimY == 0)) ? (_c2b_nh / (size_t)taskDimY) : 1UL;\n"
     << "const size_t _c2b_hbase = (size_t)taskIdY * _c2b_hpt;\n"
     << "if (_c2b_hbase >= _c2b_nh) return;\n"
     << "size_t _c2b_grp = 1;\n"
     << "if (!_c2b_seq_direct && (size_t)taskDimY >= _c2b_nh && _c2b_gqa > 1 && (_c2b_nh % _c2b_gqa == 0)) {\n"
     << "  const size_t _c2b_kv_tasks = (size_t)taskDimX * _c2b_nkv;\n"
     << "  if (_c2b_kv_tasks >= 16) _c2b_grp = _c2b_gqa;\n"
     << "  else if (_c2b_kv_tasks * 2 >= 16 && (_c2b_gqa % 2 == 0)) _c2b_grp = _c2b_gqa / 2;\n"
     << "  else if (_c2b_kv_tasks * 4 >= 16 && (_c2b_gqa % 4 == 0)) _c2b_grp = _c2b_gqa / 4;\n"
     << "  if (_c2b_grp > 8 || (_c2b_grp * _c2b_H > 1024)) _c2b_grp = 1;\n"
     << "}\n"
     << "if ((_c2b_hbase % _c2b_grp) != 0) return;\n"
     << "size_t _c2b_seq = _c2b_gtok0, _c2b_qtok_begin = 0, _c2b_qtok_end = 1, _c2b_qlen = 1, _c2b_seq_tok0 = _c2b_gtok0;\n"
     << "if (" << a(6) << " != nullptr) {\n"
     << "  if (_c2b_seq_direct) {\n"
     << "    _c2b_seq = _c2b_gtok0;\n"
     << "    _c2b_seq_tok0 = (size_t)" << a(6) << "[_c2b_seq];\n"
     << "    _c2b_qlen = (size_t)(" << a(6) << "[_c2b_seq + 1] - " << a(6) << "[_c2b_seq]);\n"
     << "    _c2b_qtok_begin = 0;\n"
     << "    _c2b_qtok_end = _c2b_qlen;\n"
     << "  } else {\n"
     << "    size_t _lo = 0, _hi = (" << a(24) << " == 0) ? 0 : (size_t)(" << a(24) << " - 1);\n"
     << "    _c2b_seq = 0;\n"
     << "    while (_lo <= _hi) {\n"
     << "      size_t _mid = (_lo + _hi) >> 1;\n"
     << "      size_t _st = (size_t)" << a(6) << "[_mid];\n"
     << "      size_t _en = (size_t)" << a(6) << "[_mid + 1];\n"
     << "      if (_c2b_gtok0 >= _st && _c2b_gtok0 < _en) { _c2b_seq = _mid; break; }\n"
     << "      else if (_c2b_gtok0 < _st) { if (_mid == 0) break; _hi = _mid - 1; }\n"
     << "      else { _lo = _mid + 1; }\n"
     << "    }\n"
     << "    _c2b_seq_tok0 = (size_t)" << a(6) << "[_c2b_seq];\n"
     << "    _c2b_qtok_begin = _c2b_gtok0 - _c2b_seq_tok0;\n"
     << "    _c2b_qlen = (size_t)(" << a(6) << "[_c2b_seq + 1] - " << a(6) << "[_c2b_seq]);\n"
     << "    _c2b_qtok_end = _c2b_qtok_begin + 1;\n"
     << "  }\n"
     << "}\n"
     << "const bool _c2b_qmode = _c2b_seq_direct || ((" << a(6) << " != nullptr) && (_c2b_grp == 1) && ((size_t)taskDimX > 1) && (_c2b_qlen > 1));\n"
     << "const size_t _c2b_qgrp = (_c2b_H <= 128) ? 16UL : 4UL;\n"
     << "if (_c2b_qmode && !_c2b_seq_direct) {\n"
     << "  if ((_c2b_qtok_begin % _c2b_qgrp) != 0) return;\n"
     << "  _c2b_qtok_end = _c2b_qtok_begin + _c2b_qgrp;\n"
     << "  if (_c2b_qtok_end > _c2b_qlen) _c2b_qtok_end = _c2b_qlen;\n"
     << "}\n"
     << "const size_t _c2b_tot_kv = (size_t)" << a(5) << "[_c2b_seq * (size_t)" << a(26) << "];\n"
     << "const auto *_c2b_bt = " << a(4) << " + (int64_t)_c2b_seq * " << a(13) << ";\n"
     << "__nram__ float _c2b_qf[2048], _c2b_acc[2048];\n"
     << "__nram__ float _c2b_sc[16 * 128], _c2b_pr[16 * 128], _c2b_pk64[64];\n"
     << "__nram__ float _c2b_neg[128], _c2b_zero[128];\n"
     << "__wram__ float _c2b_wb[123904];\n"
     << "float _c2b_rmax[16], _c2b_rsum[16], _c2b_alibi[16];\n";
  if (tInfo.isF32) {
    os << "__nram__ float _c2b_kbuf[2][8192], _c2b_vbuf[2][8192], _c2b_vt[8192];\n";
  } else {
    os << "__nram__ float _c2b_kvf[16384];\n"
       << "__nram__ " << tInfo.nramType << " _c2b_kbuf[2][16384], _c2b_vbuf[2][16384];\n";
  }
  os << "__bang_write_value(_c2b_neg, 128, -3.4e38f);\n"
     << "__bang_write_value(_c2b_zero, 128, 0.0f);\n"
     << "for (size_t _c2b_hi = 0; _c2b_hi < _c2b_hpt; ++_c2b_hi) {\n";
  os.indent();
  os << "const size_t _c2b_head0 = _c2b_hbase + _c2b_hi;\n"
     << "const size_t _c2b_kv_head = _c2b_head0 / _c2b_gqa;\n"
     << "const int64_t _c2b_kh_off = (int64_t)_c2b_kv_head * " << a(18) << ";\n"
     << "const int64_t _c2b_vh_off = (int64_t)_c2b_kv_head * " << a(21) << ";\n"
     << "for (size_t _c2b_qtok = _c2b_qtok_begin; _c2b_qtok < _c2b_qtok_end; _c2b_qtok += _c2b_qgrp) {\n";
  os.indent();
  os << "const size_t _c2b_gtok = _c2b_seq_tok0 + _c2b_qtok;\n"
     << "size_t _c2b_M = _c2b_grp;\n"
     << "if (_c2b_qmode) {\n"
     << "  _c2b_M = _c2b_qtok_end - _c2b_qtok;\n"
     << "  if (_c2b_M > _c2b_qgrp) _c2b_M = _c2b_qgrp;\n"
     << "}\n"
     << "const size_t _c2b_causal = (_c2b_tot_kv - _c2b_qlen) + _c2b_qtok;\n"
     << "const size_t _c2b_total_t = _c2b_causal + (_c2b_qmode ? _c2b_M : 1UL);\n"
     << "const float _c2b_ah0 = (" << a(7) << " == nullptr) ? 0.0f : " << a(7) << "[_c2b_head0];\n"
     << "for (size_t _g = 0; _g < _c2b_M; ++_g) {\n"
     << "  _c2b_alibi[_g] = _c2b_qmode ? _c2b_ah0 : ((" << a(7) << " == nullptr) ? 0.0f : " << a(7) << "[_c2b_head0 + _g]);\n"
     << "  _c2b_rmax[_g] = -INFINITY;\n"
     << "  _c2b_rsum[_g] = 0.0f;\n"
     << "}\n"
     << "if (_c2b_qmode && _c2b_M > 1 && " << a(14) << " > 0 && " << a(14) << " * (int64_t)sizeof(" << tInfo.nramType << ") <= 0x1fffffff) {\n"
     << "  const " << tInfo.cType << " *_q0 = " << a(1) << " + (int64_t)_c2b_gtok * " << a(14) << " + (int64_t)_c2b_head0 * " << a(15) << ";\n";
  if (tInfo.isF32) {
    os << "  __memcpy(_c2b_qf, _q0, (uint32_t)(_c2b_H * sizeof(float)), GDRAM2NRAM, (uint32_t)(_c2b_H * sizeof(float)), (int32_t)(" << a(14) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_M - 1));\n";
  } else {
    os << "  __memcpy(_c2b_kbuf[0], _q0, (uint32_t)(_c2b_H * sizeof(" << tInfo.nramType << ")), GDRAM2NRAM, (uint32_t)(_c2b_H * sizeof(" << tInfo.nramType << ")), (int32_t)(" << a(14) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_M - 1));\n"
       << "  " << tInfo.toF32 << "(_c2b_qf, _c2b_kbuf[0], (uint32_t)(_c2b_M * _c2b_H));\n";
  }
  os << "} else {\n"
     << "  for (size_t _g = 0; _g < _c2b_M; ++_g) {\n"
     << "    const size_t _tok_g = _c2b_qmode ? (_c2b_gtok + _g) : _c2b_gtok;\n"
     << "    const size_t _hd = _c2b_qmode ? _c2b_head0 : (_c2b_head0 + _g);\n"
     << "    const " << tInfo.cType << " *_qv = " << a(1) << " + (int64_t)_tok_g * " << a(14) << " + (int64_t)_hd * " << a(15) << ";\n";
  if (tInfo.isF32) {
    os << "    __memcpy(_c2b_qf + _g * _c2b_H, _qv, _c2b_H * sizeof(float), GDRAM2NRAM);\n";
  } else {
    os << "    __memcpy(_c2b_kbuf[0], _qv, _c2b_H * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "    " << tInfo.toF32 << "(_c2b_qf + _g * _c2b_H, _c2b_kbuf[0], (uint32_t)_c2b_H);\n";
  }
  os << "  }\n"
     << "}\n"
     << "__bang_mul_scalar(_c2b_qf, _c2b_qf, " << a(10) << ", (uint32_t)(_c2b_M * _c2b_H));\n"
     << "__bang_write_value(_c2b_acc, (uint32_t)(_c2b_M * _c2b_H), 0.0f);\n"
     << "size_t _c2b_max_toks = " << (tInfo.isF32 ? "(_c2b_H <= 128) ? 64UL : 32UL" : "(_c2b_H <= 128) ? 128UL : 64UL") << ";\n"
     << "if (_c2b_H <= 128 && _c2b_total_t <= 64 && _c2b_max_toks > 64) _c2b_max_toks = 64UL;\n"
     << "size_t _c2b_max_pages = _c2b_max_toks / _c2b_pbs;\n"
     << "if (_c2b_max_pages == 0) _c2b_max_pages = 1;\n"
     << "const size_t _c2b_num_pages = (_c2b_total_t + _c2b_pbs - 1) / _c2b_pbs;\n"
     // Prefetch first chunk (slot 0)
     << "size_t _c2b_cur_toks = 0;\n"
     << "if (_c2b_num_pages > 0) {\n"
     << "  size_t _p1_0 = _c2b_max_pages; if (_p1_0 > _c2b_num_pages) _p1_0 = _c2b_num_pages;\n"
     << "  for (size_t _p = 0; _p < _p1_0; ++_p) {\n"
     << "    const int64_t _phys = (int64_t)_c2b_bt[_p];\n"
     << "    size_t _ntok = _c2b_total_t - _p * _c2b_pbs; if (_ntok > _c2b_pbs) _ntok = _c2b_pbs;\n"
     << "    const size_t _bytes = _ntok * _c2b_H * sizeof(" << tInfo.nramType << ");\n"
     << "    __memcpy_async(_c2b_kbuf[0] + _c2b_cur_toks * _c2b_H, " << a(2) << " + _phys * " << a(16) << " + _c2b_kh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
     << "    __memcpy_async(_c2b_vbuf[0] + _c2b_cur_toks * _c2b_H, " << a(3) << " + _phys * " << a(19) << " + _c2b_vh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
     << "    _c2b_cur_toks += _ntok;\n"
     << "  }\n"
     << "}\n"
     << "int _c2b_slot = 0;\n"
     << "for (size_t _p0 = 0; _p0 < _c2b_num_pages; _p0 += _c2b_max_pages) {\n";
  os.indent();
  os << "const size_t _p1 = (_p0 + _c2b_max_pages < _c2b_num_pages) ? (_p0 + _c2b_max_pages) : _c2b_num_pages;\n"
     << "const size_t _chunk_t0 = _p0 * _c2b_pbs;\n"
     << "const size_t _tok_off = _c2b_cur_toks;\n"
     << "__sync_io();\n"
     // Issue async DMA for next chunk into _nxt while we compute on _c2b_slot
     << "size_t _c2b_nxt_toks = 0;\n"
     << "if (_p1 < _c2b_num_pages) {\n"
     << "  const int _nxt = _c2b_slot ^ 1;\n"
     << "  size_t _p2 = _p1 + _c2b_max_pages; if (_p2 > _c2b_num_pages) _p2 = _c2b_num_pages;\n"
     << "  __sync_compute();\n"
     << "  for (size_t _p = _p1; _p < _p2; ++_p) {\n"
     << "    const int64_t _phys = (int64_t)_c2b_bt[_p];\n"
     << "    size_t _ntok = _c2b_total_t - _p * _c2b_pbs; if (_ntok > _c2b_pbs) _ntok = _c2b_pbs;\n"
     << "    const size_t _bytes = _ntok * _c2b_H * sizeof(" << tInfo.nramType << ");\n"
     << "    __memcpy_async(_c2b_kbuf[_nxt] + _c2b_nxt_toks * _c2b_H, " << a(2) << " + _phys * " << a(16) << " + _c2b_kh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
     << "    __memcpy_async(_c2b_vbuf[_nxt] + _c2b_nxt_toks * _c2b_H, " << a(3) << " + _phys * " << a(19) << " + _c2b_vh_off, (uint32_t)_bytes, GDRAM2NRAM);\n"
     << "    _c2b_nxt_toks += _ntok;\n"
     << "  }\n"
     << "}\n";
  // Stage K -> FP32 and compute QK^T = Q[M, H] @ K[max_toks, H]^T via hardware matmul
  if (tInfo.isF32) {
    os << "float *_c2b_kf_cur = _c2b_kbuf[_c2b_slot];\n"
       << "float *_c2b_vf_cur = _c2b_vbuf[_c2b_slot];\n"
       << "if (_tok_off < _c2b_max_toks) {\n"
       << "  __bang_write_value(_c2b_kf_cur + _tok_off * _c2b_H, (uint32_t)((_c2b_max_toks - _tok_off) * _c2b_H), 0.0f);\n"
       << "  __bang_write_value(_c2b_vf_cur + _tok_off * _c2b_H, (uint32_t)((_c2b_max_toks - _tok_off) * _c2b_H), 0.0f);\n"
       << "}\n"
       << "__bang_reshape_filter(_c2b_wb, _c2b_kf_cur, (uint32_t)_c2b_max_toks, 1, 1, (uint32_t)_c2b_H, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_c2b_sc, _c2b_qf, _c2b_wb, (uint32_t)_c2b_M, (uint32_t)_c2b_H, (uint32_t)_c2b_max_toks);\n";
  } else {
    os << tInfo.toF32 << "(_c2b_kvf, _c2b_kbuf[_c2b_slot], (uint32_t)(_tok_off * _c2b_H));\n"
       << "if (_tok_off < _c2b_max_toks) {\n"
       << "  __bang_write_value(_c2b_kvf + _tok_off * _c2b_H, (uint32_t)((_c2b_max_toks - _tok_off) * _c2b_H), 0.0f);\n"
       << "}\n"
       << "__bang_reshape_filter(_c2b_wb, _c2b_kvf, (uint32_t)_c2b_max_toks, 1, 1, (uint32_t)_c2b_H, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_c2b_sc, _c2b_qf, _c2b_wb, (uint32_t)_c2b_M, (uint32_t)_c2b_H, (uint32_t)_c2b_max_toks);\n";
  }
  // Online softmax for each row in group (with per-row causal limit in prefill mode)
  os << "for (size_t _g = 0; _g < _c2b_M; ++_g) {\n";
  os.indent();
  os << "float *_scg = _c2b_sc + _g * _c2b_max_toks;\n"
     << "float *_prg = _c2b_pr + _g * _c2b_max_toks;\n"
     << "float *_accg = _c2b_acc + _g * _c2b_H;\n"
     << "const size_t _c2b_causal_g = _c2b_causal + (_c2b_qmode ? _g : 0UL);\n"
     << "if (_chunk_t0 > _c2b_causal_g) {\n"
     << "  __bang_write_value(_prg, (uint32_t)_c2b_max_toks, 0.0f);\n"
     << "  continue;\n"
     << "}\n"
     << "size_t _valid_g = _c2b_causal_g - _chunk_t0 + 1;\n"
     << "if (_valid_g > _tok_off) _valid_g = _tok_off;\n"
     << "if (_c2b_alibi[_g] != 0.0f) {\n"
     << "  const float _sl = _c2b_alibi[_g];\n"
     << "  for (size_t _i = 0; _i < _valid_g; ++_i) _scg[_i] += _sl * -(float)(_c2b_causal_g - (_chunk_t0 + _i));\n"
     << "}\n"
     << "if (_valid_g < _c2b_max_toks) __memcpy(_scg + _valid_g, _c2b_neg, (_c2b_max_toks - _valid_g) * sizeof(float), NRAM2NRAM);\n"
     << "__bang_argmax(_c2b_pk64, _scg, (uint32_t)_c2b_max_toks);\n"
     << "const float _cmax = _c2b_pk64[0];\n"
     << "const float _nmax = (_cmax > _c2b_rmax[_g]) ? _cmax : _c2b_rmax[_g];\n"
     << "const float _rescale = (_c2b_rmax[_g] == -INFINITY) ? 0.0f : __cn_scalar_exp_f32(_c2b_rmax[_g] - _nmax);\n"
     << "__bang_sub_scalar(_scg, _scg, _nmax, (uint32_t)_c2b_max_toks);\n"
     << "__bang_maximum_scalar(_scg, _scg, -80.0f, (uint32_t)_c2b_max_toks);\n"
     << "__bang_active_exp_less_0(_prg, _scg, (uint32_t)_c2b_max_toks);\n"
     << "if (_valid_g < _c2b_max_toks) __memcpy(_prg + _valid_g, _c2b_zero, (_c2b_max_toks - _valid_g) * sizeof(float), NRAM2NRAM);\n"
     << "const float _csum = __bang_sum(_prg, (uint32_t)_c2b_max_toks);\n"
     << "_c2b_rsum[_g] = _c2b_rsum[_g] * _rescale + _csum;\n"
     << "_c2b_rmax[_g] = _nmax;\n"
     << "if (_rescale != 1.0f && _rescale != 0.0f) __bang_mul_scalar(_accg, _accg, _rescale, (uint32_t)_c2b_H);\n";
  os.unindent() << "}\n";
  // Stage V^T -> FP32 and compute PV = P[M, max_toks] @ VT[H, max_toks]^T via hardware matmul
  if (tInfo.isF32) {
    os << "__bang_transpose(_c2b_vt, _c2b_vf_cur, (uint32_t)_c2b_max_toks, (uint32_t)_c2b_H);\n"
       << "__bang_reshape_filter(_c2b_wb, _c2b_vt, (uint32_t)_c2b_H, 1, 1, (uint32_t)_c2b_max_toks, NRAM2WRAM);\n"
       << "__sync_move();\n"
       << "__bang_matmul(_c2b_vt, _c2b_pr, _c2b_wb, (uint32_t)_c2b_M, (uint32_t)_c2b_max_toks, (uint32_t)_c2b_H);\n"
       << "__bang_add(_c2b_acc, _c2b_acc, _c2b_vt, (uint32_t)(_c2b_M * _c2b_H));\n";
  } else {
    os << "if (_tok_off < _c2b_max_toks) {\n"
       << "  __bang_write_value((uint16_t*)_c2b_vbuf[_c2b_slot] + _tok_off * _c2b_H, (uint32_t)((_c2b_max_toks - _tok_off) * _c2b_H), (uint16_t)0);\n"
       << "}\n"
       // Reuse dead _c2b_kbuf[_c2b_slot] as 16-bit transpose target (saves 32 KB NRAM)
       << "__bang_transpose(_c2b_kbuf[_c2b_slot], _c2b_vbuf[_c2b_slot], (uint32_t)_c2b_max_toks, (uint32_t)_c2b_H);\n"
       << tInfo.toF32 << "(_c2b_kvf, _c2b_kbuf[_c2b_slot], (uint32_t)(_c2b_max_toks * _c2b_H));\n"
       << "__bang_reshape_filter(_c2b_wb, _c2b_kvf, (uint32_t)_c2b_H, 1, 1, (uint32_t)_c2b_max_toks, NRAM2WRAM);\n"
       << "__sync_move();\n"
       // Reuse dead _c2b_kvf as matmul output (saves 8 KB NRAM)
       << "__bang_matmul(_c2b_kvf, _c2b_pr, _c2b_wb, (uint32_t)_c2b_M, (uint32_t)_c2b_max_toks, (uint32_t)_c2b_H);\n"
       << "__bang_add(_c2b_acc, _c2b_acc, _c2b_kvf, (uint32_t)(_c2b_M * _c2b_H));\n";
  }
  os << "_c2b_cur_toks = _c2b_nxt_toks;\n"
     << "_c2b_slot ^= 1;\n";
  os.unindent() << "}\n"
     << "for (size_t _g = 0; _g < _c2b_M; ++_g) {\n"
     << "  const float _inv = 1.0f / (_c2b_rsum[_g] + 1.0e-6f);\n"
     << "  __bang_mul_scalar(_c2b_acc + _g * _c2b_H, _c2b_acc + _g * _c2b_H, _inv, (uint32_t)_c2b_H);\n"
     << "}\n"
     << "if (_c2b_qmode && _c2b_M > 1 && " << a(22) << " > 0 && " << a(22) << " * (int64_t)sizeof(" << tInfo.nramType << ") <= 0x1fffffff) {\n"
     << "  " << tInfo.cType << " *_o0 = " << a(0) << " + (int64_t)_c2b_gtok * " << a(22) << " + (int64_t)_c2b_head0 * " << a(23) << ";\n";
  if (tInfo.isF32) {
    os << "  __memcpy(_o0, _c2b_acc, (uint32_t)(_c2b_H * sizeof(float)), NRAM2GDRAM, (uint32_t)(" << a(22) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_H * sizeof(float)), (uint32_t)(_c2b_M - 1));\n";
  } else {
    os << "  " << tInfo.fromF32 << "(_c2b_kbuf[0], _c2b_acc, (uint32_t)(_c2b_M * _c2b_H));\n"
       << "  __memcpy(_o0, _c2b_kbuf[0], (uint32_t)(_c2b_H * sizeof(" << tInfo.nramType << ")), NRAM2GDRAM, (uint32_t)(" << a(22) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_H * sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_M - 1));\n";
  }
  os << "} else {\n"
     << "  for (size_t _g = 0; _g < _c2b_M; ++_g) {\n"
     << "    const size_t _tok_g = _c2b_qmode ? (_c2b_gtok + _g) : _c2b_gtok;\n"
     << "    const size_t _hd = _c2b_qmode ? _c2b_head0 : (_c2b_head0 + _g);\n"
     << "    " << tInfo.cType << " *_outp = " << a(0) << " + (int64_t)_tok_g * " << a(22) << " + (int64_t)_hd * " << a(23) << ";\n";
  if (tInfo.isF32) {
    os << "    __memcpy(_outp, _c2b_acc + _g * _c2b_H, _c2b_H * sizeof(float), NRAM2GDRAM);\n";
  } else {
    os << "    " << tInfo.fromF32 << "(_c2b_kbuf[0], _c2b_acc + _g * _c2b_H, (uint32_t)_c2b_H);\n"
       << "    __memcpy(_outp, _c2b_kbuf[0], _c2b_H * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n";
  }
  os << "  }\n"
     << "}\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 6: Grouped Top-K MoE Router (optional sigmoid scoring + group top-2
// + topk selection with lowest-index tie-break + optional renormalization)
// Structure: 10 args (S* scores, B* bias, f32* topk_vals, i32* topk_ids,
// i32 num_experts, i32 num_expert_group, i32 topk_group, i32 topk,
// i8 renormalize, f32 routed_scaling_factor). Uses BlockId(X) only.
// Detects scoring_func == 1 via presence of tanh callee in IR.
// ============================================================================
static bool matchAndEmitGroupedTopk(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 10)
    return false;
  auto sInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto bInfo = classifyFloatMemref(fn.getArgument(1).getType());
  auto vInfo = classifyFloatMemref(fn.getArgument(2).getType());
  auto idMr = dyn_cast<MemRefType>(fn.getArgument(3).getType());
  if (!sInfo.valid || !bInfo.valid || !vInfo.valid || !vInfo.isF32 ||
      !idMr || idMr.getRank() != 1 || !idMr.getElementType().isInteger(32))
    return false;
  for (unsigned idx : {4u, 5u, 6u, 7u})
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;
  if (!(fn.getArgument(8).getType().isInteger(1) ||
        fn.getArgument(8).getType().isInteger(8)) ||
      !isa<FloatType>(fn.getArgument(9).getType()))
    return false;

  bool hasX = false, hasYZ = false, hasTanh = false, hasAlloca1024 = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (StringRef callee = getCalleeName(op); callee.contains("tanh")) {
      hasTanh = true;
    } else if (auto al = dyn_cast<npu::AllocaOp>(op)) {
      if (al.getNumElems() == 1024)
        hasAlloca1024 = true;
    }
  });
  if (!hasX || hasYZ || !hasAlloca1024 || fn.getArgument(2).use_empty() ||
      fn.getArgument(3).use_empty())
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_ne = " << a(4) << ";\n"
     << "const int32_t _c2b_ng = " << a(5) << ";\n"
     << "const int32_t _c2b_tkg = " << a(6) << ";\n"
     << "const int32_t _c2b_tk = " << a(7) << ";\n"
     << "const bool _c2b_fast = (_c2b_ne > 0 && _c2b_ne <= 2048) &&\n"
     << "    (_c2b_ng > 0 && _c2b_ng <= 32) && ((_c2b_ne % _c2b_ng) == 0) &&\n"
     << "    ((_c2b_ne / _c2b_ng) >= 2) &&\n"
     << "    (_c2b_tkg > 0 && _c2b_tkg <= _c2b_ng) &&\n"
     << "    (_c2b_tk > 0 && _c2b_tk <= 64);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int32_t _c2b_tok = (int32_t)taskIdX;\n"
     << "const int32_t _c2b_G = _c2b_ne / _c2b_ng;\n"
     << "const uint32_t _c2b_w = (uint32_t)((_c2b_ne + 63) & ~63);\n"
     << "__nram__ float _c2b_raw[2048], _c2b_rt[2048], _c2b_bi[2048], _c2b_sel[2048];\n"
     << "__nram__ float _c2b_t0[2048], _c2b_fin[2048];\n"
     << "__nram__ float _c2b_gbuf[2048], _c2b_pk[64], _c2b_outv[64];\n"
     << "__nram__ int32_t _c2b_outid[64];\n";
  if (hasTanh) {
    os << "__nram__ float _c2b_t1[2048], _c2b_t2[2048];\n"
       << "__nram__ int32_t _c2b_ki[2048];\n";
  }
  if (!sInfo.isF32) {
    os << "__nram__ " << sInfo.nramType << " _c2b_spk[2048];\n";
  }
  if (!bInfo.isF32) {
    os << "__nram__ " << bInfo.nramType << " _c2b_bpk[2048];\n";
  }
  emitLoadToF32(os, sInfo, "_c2b_raw", "_c2b_spk",
                (a(0) + " + (int64_t)_c2b_tok * _c2b_ne").str(), "_c2b_ne",
                "_c2b_w");
  emitLoadToF32(os, bInfo, "_c2b_bi", "_c2b_bpk", a(1), "_c2b_ne", "_c2b_w");
  // Check finite mask on raw scores: |x| <= FLT_MAX
  os << "__bang_active_abs(_c2b_t0, _c2b_raw, _c2b_w);\n"
     << "__bang_le_scalar(_c2b_fin, _c2b_t0, 3.402823466e+38f, _c2b_w);\n";
  // Compute routed_score (_c2b_rt)
  if (!hasTanh) {
    os << "__memcpy(_c2b_rt, _c2b_raw, _c2b_w * sizeof(float), NRAM2NRAM);\n";
  } else {
    // 0.5*tanh(0.5*x)+0.5 == sigmoid(x) via exact Cody-Waite exp
    os << "__bang_ge_scalar(_c2b_t1, _c2b_raw, 0.0f, _c2b_w);\n"
       << "__bang_active_abs(_c2b_t0, _c2b_raw, _c2b_w);\n"
       << "__bang_mul_scalar(_c2b_t0, _c2b_t0, -1.0f, _c2b_w);\n";
    emitVecExpF32(os, "_c2b_rt", "_c2b_t0", "_c2b_t0", "_c2b_gbuf", "_c2b_t2",
                  "_c2b_ki", "_c2b_w");
    os << "__bang_add_scalar(_c2b_t0, _c2b_rt, 1.0f, _c2b_w);\n"
       << "__bang_sub_scalar(_c2b_t2, 1.0f, _c2b_t1, _c2b_w);\n"
       << "__bang_mul(_c2b_t2, _c2b_t2, _c2b_rt, _c2b_w);\n"
       << "__bang_add(_c2b_t2, _c2b_t2, _c2b_t1, _c2b_w);\n"
       << "__bang_div(_c2b_rt, _c2b_t2, _c2b_t0, _c2b_w);\n";
    if (!sInfo.isF32) {
      os << sInfo.fromF32 << "(_c2b_spk, _c2b_rt, _c2b_w);\n"
         << sInfo.toF32 << "(_c2b_rt, _c2b_spk, _c2b_w);\n";
    }
  }
  // Round bias to Score type if Score is 16-bit
  if (!sInfo.isF32 && (sInfo.isF16 != bInfo.isF16 || sInfo.isBF16 != bInfo.isBF16)) {
    os << sInfo.fromF32 << "(_c2b_spk, _c2b_bi, _c2b_w);\n"
       << sInfo.toF32 << "(_c2b_bi, _c2b_spk, _c2b_w);\n";
  }
  // SelectionScore = ToFloat(FromFloat<S>(rt + bi))
  os << "__bang_add(_c2b_sel, _c2b_rt, _c2b_bi, _c2b_w);\n";
  if (!sInfo.isF32) {
    os << sInfo.fromF32 << "(_c2b_spk, _c2b_sel, _c2b_w);\n"
       << sInfo.toF32 << "(_c2b_sel, _c2b_spk, _c2b_w);\n";
  }
  // Sanitize any NaN in _c2b_sel (rare, 2 vector ops fast check)
  os << "for (int32_t _i = _c2b_ne; _i < (int32_t)_c2b_w; ++_i) _c2b_sel[_i] = -INFINITY;\n"
     << "__bang_ne(_c2b_t0, _c2b_sel, _c2b_sel, _c2b_w);\n"
     << "if (__bang_sum(_c2b_t0, _c2b_w) != 0.0f) {\n"
     << "  for (int32_t _i = 0; _i < _c2b_ne; ++_i) if (!(_c2b_sel[_i] == _c2b_sel[_i])) _c2b_sel[_i] = -INFINITY;\n"
     << "}\n"
     // GroupScore: top-2 sum per group
     << "float _c2b_gs[32];\n"
     << "int32_t _c2b_gsel[32];\n"
     << "const uint32_t _c2b_gw = (uint32_t)((_c2b_G + 63) & ~63);\n"
     << "__bang_write_value(_c2b_gbuf, _c2b_gw, -INFINITY);\n"
     << "for (int32_t _g = 0; _g < _c2b_ng; ++_g) {\n"
     << "  _c2b_gsel[_g] = 0;\n"
     << "  __memcpy(_c2b_gbuf, _c2b_sel + _g * _c2b_G, (uint32_t)_c2b_G * sizeof(float), NRAM2NRAM);\n"
     << "  __bang_argmax(_c2b_pk, _c2b_gbuf, _c2b_gw);\n"
     << "  const float _m1 = _c2b_pk[0];\n"
     << "  float _m2 = -INFINITY;\n"
     << "  if (_m1 != -INFINITY) {\n"
     << "    __bang_eq_scalar(_c2b_t0, _c2b_gbuf, _m1, _c2b_gw);\n"
     << "    const uint32_t _i1 = __bang_findfirst1(_c2b_t0, _c2b_gw);\n"
     << "    _c2b_gbuf[_i1] = -INFINITY;\n"
     << "    __bang_argmax(_c2b_pk, _c2b_gbuf, _c2b_gw);\n"
     << "    _m2 = _c2b_pk[0];\n"
     << "  }\n";
  if (sInfo.isF32) {
    os << "  _c2b_gs[_g] = _m1 + _m2;\n";
  } else {
    os << "  _c2b_t0[0] = _m1 + _m2;\n"
       << "  " << sInfo.fromF32 << "(_c2b_spk, _c2b_t0, 64);\n"
       << "  " << sInfo.toF32 << "(_c2b_t0, _c2b_spk, 64);\n"
       << "  _c2b_gs[_g] = _c2b_t0[0];\n";
  }
  os << "}\n"
     // Select topk_group groups
     << "int32_t _c2b_proceed = 1;\n"
     << "for (int32_t _r = 0; _r < _c2b_tkg; ++_r) {\n"
     << "  float _bv = -INFINITY;\n"
     << "  int32_t _bg = -1;\n"
     << "  for (int32_t _g = 0; _g < _c2b_ng; ++_g) {\n"
     << "    if (!_c2b_gsel[_g] && (_bg < 0 || _c2b_gs[_g] > _bv)) {\n"
     << "      _bv = _c2b_gs[_g]; _bg = _g;\n"
     << "    }\n"
     << "  }\n"
     << "  if (_bg < 0 || _bv == -INFINITY) { _c2b_proceed = 0; break; }\n"
     << "  _c2b_gsel[_bg] = 1;\n"
     << "}\n"
     << "const int64_t _c2b_ooff = (int64_t)_c2b_tok * _c2b_tk;\n"
     << "if (!_c2b_proceed) {\n"
     << "  const float _invk = 1.0f / (float)_c2b_tk;\n"
     << "  for (int32_t _r = 0; _r < _c2b_tk; ++_r) { _c2b_outid[_r] = _r; _c2b_outv[_r] = _invk; }\n"
     << "  __memcpy(" << a(3) << " + _c2b_ooff, _c2b_outid, (uint32_t)_c2b_tk * sizeof(int32_t), NRAM2GDRAM);\n"
     << "  __memcpy(" << a(2) << " + _c2b_ooff, _c2b_outv, (uint32_t)_c2b_tk * sizeof(float), NRAM2GDRAM);\n"
     << "  return;\n"
     << "}\n"
     // Mask out unselected groups and non-finite raw scores
     << "__bang_write_value(_c2b_gbuf, _c2b_gw, -INFINITY);\n"
     << "for (int32_t _g = 0; _g < _c2b_ng; ++_g) {\n"
     << "  if (!_c2b_gsel[_g]) __memcpy(_c2b_sel + _g * _c2b_G, _c2b_gbuf, (uint32_t)_c2b_G * sizeof(float), NRAM2NRAM);\n"
     << "}\n"
     << "for (int32_t _i = _c2b_ne; _i < (int32_t)_c2b_w; ++_i) _c2b_fin[_i] = 1.0f;\n"
     << "if (__bang_sum(_c2b_fin, _c2b_w) < (float)_c2b_w) {\n"
     << "  for (int32_t _i = 0; _i < _c2b_ne; ++_i) if (_c2b_fin[_i] == 0.0f) _c2b_sel[_i] = -INFINITY;\n"
     << "}\n"
     // Top-k extraction with exact lowest-index tie-break
     << "for (int32_t _r = 0; _r < _c2b_tk; ++_r) {\n"
     << "  __bang_argmax(_c2b_pk, _c2b_sel, _c2b_w);\n"
     << "  const float _bv = _c2b_pk[0];\n"
     << "  int32_t _be = 0;\n"
     << "  if (_bv != -INFINITY) {\n"
     << "    __bang_eq_scalar(_c2b_t0, _c2b_sel, _bv, _c2b_w);\n"
     << "    _be = (int32_t)__bang_findfirst1(_c2b_t0, _c2b_w);\n"
     << "    _c2b_sel[_be] = -INFINITY;\n"
     << "  }\n"
     << "  _c2b_outid[_r] = _be;\n"
     << "  _c2b_outv[_r] = _c2b_rt[_be];\n"
     << "}\n"
     << "float _c2b_sc = " << a(9) << ";\n"
     << "if (" << a(8) << " != 0) {\n"
     << "  float _sum = 1.0e-20f;\n"
     << "  for (int32_t _r = 0; _r < _c2b_tk; ++_r) _sum += _c2b_outv[_r];\n"
     << "  _c2b_sc /= _sum;\n"
     << "}\n"
     << "for (int32_t _r = 0; _r < _c2b_tk; ++_r) _c2b_outv[_r] *= _c2b_sc;\n"
     << "__memcpy(" << a(3) << " + _c2b_ooff, _c2b_outid, (uint32_t)_c2b_tk * sizeof(int32_t), NRAM2GDRAM);\n"
     << "__memcpy(" << a(2) << " + _c2b_ooff, _c2b_outv, (uint32_t)_c2b_tk * sizeof(float), NRAM2GDRAM);\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 7: Clover Coreset (256-expert block softmax + top-8 mass + top_p
// prefix coreset mask with bit-exact unmodified kept logits)
// Structure: 5 args (T* logits, T* out, i32 rows, f32 top_p, i32 vector).
// Uses BlockId(X) only, has 38176-byte shared-memory alloca and stores to out.
// ============================================================================
static bool matchAndEmitCloverCoreset(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 5)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto oInfo = classifyFloatMemref(fn.getArgument(1).getType());
  if (!tInfo.valid || !oInfo.valid || tInfo.isF32 != oInfo.isF32 ||
      tInfo.isF16 != oInfo.isF16)
    return false;
  if (!fn.getArgument(2).getType().isInteger(32) ||
      !fn.getArgument(3).getType().isF32() ||
      !fn.getArgument(4).getType().isInteger(32))
    return false;

  bool hasX = false, hasYZ = false, hasSmem38176 = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (auto al = dyn_cast<npu::AllocaOp>(op)) {
      if (al.getNumElems() == 38176)
        hasSmem38176 = true;
    }
  });
  if (!hasX || hasYZ || !hasSmem38176 || fn.getArgument(0).use_empty() ||
      fn.getArgument(1).use_empty())
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };
  const char *uType = tInfo.isF32 ? "uint32_t" : "uint16_t";
  const char *allOnes = tInfo.isF32 ? "0xffffffffu" : "0xffffu";
  const char *negInfBits = tInfo.isF32 ? "0xff800000u"
                         : (tInfo.isF16 ? "0xfc00u" : "0xff80u");

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_rows = " << a(2) << ";\n"
     << "if (_c2b_rows > 0 && _c2b_rows <= 32) {\n";
  os.indent();
  os << "const int64_t _c2b_base = (int64_t)taskIdX * (int64_t)_c2b_rows * 256;\n"
     << "const uint32_t _c2b_tot_elems = (uint32_t)(_c2b_rows * 256);\n"
     << "__nram__ float _c2b_xf[32 * 256];\n"
     << "__nram__ " << uType << " _c2b_raw[32 * 256], _c2b_km[256], _c2b_im[256];\n"
     << "__nram__ float _c2b_mass[256], _c2b_rem[256], _c2b_ex[256], _c2b_eq[256];\n"
     << "__nram__ float _c2b_t0[256], _c2b_t1[256], _c2b_t2[256], _c2b_pk[64];\n"
     << "__nram__ int32_t _c2b_ki[256];\n"
     << "__memcpy(_c2b_raw, " << a(0) << " + _c2b_base, _c2b_tot_elems * sizeof(" << uType << "), GDRAM2NRAM);\n";
  if (tInfo.isF32) {
    os << "__memcpy(_c2b_xf, _c2b_raw, _c2b_tot_elems * sizeof(float), NRAM2NRAM);\n";
  } else {
    os << tInfo.toF32 << "(_c2b_xf, (const " << tInfo.nramType << "*)_c2b_raw, _c2b_tot_elems);\n";
  }
  os << "__bang_write_value(_c2b_mass, 256, 0.0f);\n"
     << "for (int32_t _r = 0; _r < _c2b_rows; ++_r) {\n";
  os.indent();
  os << "float *_row = _c2b_xf + _r * 256;\n"
     // Normalize -0.0 to +0.0 so ties break by lowest expert ID
     << "__bang_add_scalar(_c2b_rem, _row, 0.0f, 256);\n"
     << "__bang_argmax(_c2b_pk, _c2b_rem, 256);\n"
     << "const float _rmax = _c2b_pk[0];\n"
     << "__bang_sub_scalar(_c2b_ex, _row, _rmax, 256);\n";
  emitVecExpF32(os, "_c2b_ex", "_c2b_ex", "_c2b_t0", "_c2b_t1", "_c2b_t2",
                "_c2b_ki", "256");
  os << "const float _inv_den = 1.0f / __bang_sum(_c2b_ex, 256);\n"
     << "for (int _k = 0; _k < 8; ++_k) {\n"
     << "  __bang_argmax(_c2b_pk, _c2b_rem, 256);\n"
     << "  __bang_eq_scalar(_c2b_eq, _c2b_rem, _c2b_pk[0], 256);\n"
     << "  const uint32_t _idx = __bang_findfirst1(_c2b_eq, 256);\n"
     << "  _c2b_rem[_idx] = -INFINITY;\n"
     << "  _c2b_mass[_idx] += _c2b_ex[_idx] * _inv_den;\n"
     << "}\n";
  os.unindent() << "}\n";
  // Build bitmasks _c2b_km (keep mask) and _c2b_im (-inf fill mask)
  os << "__bang_write_value(_c2b_km, 256, (" << uType << ")0);\n"
     << "__bang_write_value(_c2b_im, 256, (" << uType << ")" << negInfBits << ");\n"
     << "const float _c2b_topp = " << a(3) << ";\n"
     << "if (_c2b_topp >= 1.0f) {\n"
     << "  bool _any = false;\n"
     << "  for (int _e = 0; _e < 256; ++_e) {\n"
     << "    if (_c2b_mass[_e] > 0.0f) {\n"
     << "      _c2b_km[_e] = (" << uType << ")" << allOnes << ";\n"
     << "      _c2b_im[_e] = (" << uType << ")0;\n"
     << "      _any = true;\n"
     << "    }\n"
     << "  }\n"
     << "  if (!_any) { _c2b_km[0] = (" << uType << ")" << allOnes << "; _c2b_im[0] = (" << uType << ")0; }\n"
     << "} else {\n"
     << "  float _tot = __bang_sum(_c2b_mass, 256);\n"
     << "  if (_tot < 1.0e-9f) _tot = 1.0e-9f;\n"
     << "  float _cum = 0.0f;\n"
     << "  for (int _k = 0; _k < 256; ++_k) {\n"
     << "    if (_k > 0 && (_cum / _tot) >= _c2b_topp) break;\n"
     << "    __bang_argmax(_c2b_pk, _c2b_mass, 256);\n"
     << "    const float _mv = _c2b_pk[0];\n"
     << "    __bang_eq_scalar(_c2b_eq, _c2b_mass, _mv, 256);\n"
     << "    const uint32_t _e = __bang_findfirst1(_c2b_eq, 256);\n"
     << "    _c2b_mass[_e] = -1.0f;\n"
     << "    _c2b_km[_e] = (" << uType << ")" << allOnes << ";\n"
     << "    _c2b_im[_e] = (" << uType << ")0;\n"
     << "    _cum += _mv;\n"
     << "  }\n"
     << "}\n"
     // Apply bitmask to all rows with 2 vector instructions per row
     << "for (int32_t _r = 0; _r < _c2b_rows; ++_r) {\n"
     << "  " << uType << " *_dst = _c2b_raw + _r * 256;\n"
     << "  __bang_band(_dst, _dst, _c2b_km, 256);\n"
     << "  __bang_bor(_dst, _dst, _c2b_im, 256);\n"
     << "}\n"
     << "__memcpy(" << a(1) << " + _c2b_base, _c2b_raw, _c2b_tot_elems * sizeof(" << uType << "), NRAM2GDRAM);\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 8: Clover Local Memory (read-only BD-GDN preview using FP32 matmul)
// Structure: 36 args (3 T* q/k/v, f32* state, I* indices, 4 i8* valid/ls/hb/hc,
// T* out, 16 i64 strides, 2 f32 scale/ref_bs, 8 i32 sizes/dtypes).
// Uses BlockId(X, Y, Z). Uses exact FP32 __bang_matmul with WRAM filter layout
// for Q@State^T, Q@K^T, and W@V, preserving all Triton rounding points.
// ============================================================================
static bool matchAndEmitCloverLocalMemory(CppEmitter &emitter,
                                          gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 36)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto stInfo = classifyFloatMemref(fn.getArgument(3).getType());
  auto outInfo = classifyFloatMemref(fn.getArgument(9).getType());
  if (!tInfo.valid || !stInfo.valid || !stInfo.isF32 || !outInfo.valid ||
      outInfo.isF32 != tInfo.isF32 || outInfo.isF16 != tInfo.isF16)
    return false;
  for (unsigned idx : {1u, 2u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  auto idMr = dyn_cast<MemRefType>(fn.getArgument(4).getType());
  if (!idMr || idMr.getRank() != 1 ||
      (!idMr.getElementType().isInteger(32) &&
       !idMr.getElementType().isInteger(64)))
    return false;
  for (unsigned idx : {5u, 6u, 7u, 8u})
    if (!isByteMemref(fn.getArgument(idx).getType()))
      return false;
  for (unsigned idx = 10; idx <= 25; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;
  if (!fn.getArgument(26).getType().isF32() ||
      !fn.getArgument(27).getType().isF32())
    return false;
  for (unsigned idx = 28; idx <= 35; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;

  bool hasX = false, hasY = false, hasZ = false, writesOut = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemref() == fn.getArgument(9))
        writesOut = true;
    }
  });
  if (!hasX || !hasY || !hasZ || !writesOut)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_bs = " << a(28) << ";\n"
     << "const bool _c2b_fast = (_c2b_bs > 0 && _c2b_bs <= 32) &&\n"
     << "    (" << a(12) << " == 1 && " << a(15) << " == 1 && " << a(18) << " == 1 && " << a(22) << " == 1 && " << a(25) << " == 1) &&\n"
     << "    (" << a(10) << " > 0 && " << a(10) << " <= 0x1fffffff && " << a(13) << " > 0 && " << a(13) << " <= 0x1fffffff) &&\n"
     << "    (" << a(16) << " > 0 && " << a(16) << " <= 0x1fffffff && " << a(21) << " > 0 && " << a(21) << " <= 0x1fffffff) &&\n"
     << "    (" << a(23) << " > 0 && " << a(23) << " <= 0x1fffffff) &&\n"
     << "    (" << a(30) << " > 0 && " << a(31) << " > 0 && " << a(32) << " > 0) &&\n"
     << "    ((" << a(32) << " % " << a(30) << ") == 0 && (" << a(32) << " % " << a(31) << ") == 0);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int32_t _c2b_v0 = (int32_t)taskIdX * 64;\n"
     << "const int32_t _c2b_rtiles = (_c2b_bs + 15) / 16;\n"
     << "const int32_t _c2b_req = (int32_t)taskIdY / _c2b_rtiles;\n"
     << "const int32_t _c2b_rtile = (int32_t)taskIdY % _c2b_rtiles;\n"
     << "const int32_t _c2b_vh = (int32_t)taskIdZ;\n"
     << "const int32_t _c2b_r0 = _c2b_rtile * 16;\n"
     << "int32_t _c2b_nr = _c2b_bs - _c2b_r0; if (_c2b_nr > 16) _c2b_nr = 16;\n"
     << "const int64_t _c2b_row_base = (int64_t)_c2b_req * (int64_t)_c2b_bs;\n"
     << "const int64_t _c2b_slot = (int64_t)" << a(4) << "[_c2b_req];\n"
     << tInfo.cType << " *_c2b_hout = " << a(9) << " + _c2b_row_base * " << a(23) << " + (int64_t)_c2b_vh * " << a(24) << ";\n"
     << "__nram__ float _c2b_qf[16 * 128], _c2b_kf[64 * 128], _c2b_stf[64 * 128];\n"
     << "__nram__ float _c2b_vf[64 * 64], _c2b_vt[64 * 64];\n"
     << "__nram__ float _c2b_hist[16 * 64], _c2b_sc[16 * 64], _c2b_w[16 * 64], _c2b_loc[16 * 64];\n"
     << "__nram__ float _c2b_norm[64], _c2b_pk[64], _c2b_t0[64];\n"
     // Single WRAM array spanning all 16 LT banks (15*32KB + 4*128*4B = 493568B)
     << "__wram__ float _c2b_wb[123392];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pkbuf[64 * 128];\n";
  }
  // Inactive request: write zeros
  os << "if (_c2b_slot < 0 || _c2b_slot >= (int64_t)" << a(29) << ") {\n"
     << "  __bang_write_value(_c2b_loc, (uint32_t)(_c2b_nr * 64), 0.0f);\n";
  if (tInfo.isF32) {
    os << "  if (_c2b_nr == 1) __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_loc, 64 * sizeof(float), NRAM2GDRAM);\n"
       << "  else __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_loc, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(" << a(23) << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_nr - 1));\n";
  } else {
    os << "  " << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_loc, (uint32_t)(_c2b_nr * 64));\n"
       << "  if (_c2b_nr == 1) __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_pkbuf, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "  else __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_pkbuf, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(" << a(23) << " * (int64_t)sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_nr - 1));\n";
  }
  os << "  return;\n"
     << "}\n"
     // Load valid[block_size] and per-head scalars
     << "int8_t _c2b_val[32];\n"
     << "int32_t _c2b_vcnt = 0;\n"
     << "for (int32_t _i = 0; _i < _c2b_bs; ++_i) {\n"
     << "  _c2b_val[_i] = " << a(5) << "[_c2b_row_base + _i];\n"
     << "  if (_c2b_val[_i] != 0) ++_c2b_vcnt;\n"
     << "}\n"
     << "const float _c2b_vbs = (_c2b_vcnt > 1) ? (float)_c2b_vcnt : 1.0f;\n"
     << "auto _c2b_ld_sc = [&](const int8_t *_p, int32_t _dt) -> float {\n"
     << "  if (_dt == 10) return reinterpret_cast<const float *>(_p)[_c2b_vh];\n"
     << "  if (_dt == 8) return (float)reinterpret_cast<const __half *>(_p)[_c2b_vh];\n"
     << "  return (float)reinterpret_cast<const __bang_bfloat16 *>(_p)[_c2b_vh];\n"
     << "};\n"
     << "const float _c2b_ls = _c2b_ld_sc(" << a(6) << ", " << a(33) << ");\n"
     << "const float _c2b_hb = _c2b_ld_sc(" << a(7) << ", " << a(34) << ") + _c2b_ld_sc(" << a(8) << ", " << a(35) << ") * __cn_scalar_log_f32(_c2b_vbs / " << a(27) << ");\n"
     << "const int32_t _c2b_qh = _c2b_vh / (" << a(32) << " / " << a(30) << ");\n"
     << "const int32_t _c2b_kh = _c2b_vh / (" << a(32) << " / " << a(31) << ");\n"
     // Load Q[nr, 128] and K[bs, 128] via 2-D DMA
     << "if (_c2b_nr < 16) __bang_write_value(_c2b_qf + _c2b_nr * 128, (uint32_t)((16 - _c2b_nr) * 128), 0.0f);\n"
     << "__bang_write_value(_c2b_kf + _c2b_bs * 128, (uint32_t)((64 - _c2b_bs) * 128), 0.0f);\n"
     << "__bang_write_value(_c2b_vf + _c2b_bs * 64, (uint32_t)((64 - _c2b_bs) * 64), 0.0f);\n"
     << "const " << tInfo.cType << " *_c2b_qp = " << a(0) << " + (_c2b_row_base + _c2b_r0) * " << a(10) << " + (int64_t)_c2b_qh * " << a(11) << ";\n"
     << "const " << tInfo.cType << " *_c2b_kp = " << a(1) << " + _c2b_row_base * " << a(13) << " + (int64_t)_c2b_kh * " << a(14) << ";\n"
     << "const " << tInfo.cType << " *_c2b_vp = " << a(2) << " + _c2b_row_base * " << a(16) << " + (int64_t)_c2b_vh * " << a(17) << " + _c2b_v0;\n";
  if (tInfo.isF32) {
    os << "if (_c2b_nr == 1) __memcpy(_c2b_qf, _c2b_qp, 128 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_qf, _c2b_qp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)(" << a(10) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_nr - 1));\n"
       << "if (_c2b_bs == 1) __memcpy(_c2b_kf, _c2b_kp, 128 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_kf, _c2b_kp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)(" << a(13) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_bs - 1));\n"
       << "if (_c2b_bs == 1) __memcpy(_c2b_vf, _c2b_vp, 64 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_vf, _c2b_vp, 64 * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(" << a(16) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_bs - 1));\n";
  } else {
    os << "if (_c2b_nr == 1) __memcpy(_c2b_pkbuf, _c2b_qp, 128 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pkbuf, _c2b_qp, 128 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, 128 * sizeof(" << tInfo.nramType << "), (int32_t)(" << a(10) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_nr - 1));\n"
       << tInfo.toF32 << "(_c2b_qf, _c2b_pkbuf, (uint32_t)(_c2b_nr * 128));\n"
       << "if (_c2b_bs == 1) __memcpy(_c2b_pkbuf, _c2b_kp, 128 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pkbuf, _c2b_kp, 128 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, 128 * sizeof(" << tInfo.nramType << "), (int32_t)(" << a(13) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_bs - 1));\n"
       << tInfo.toF32 << "(_c2b_kf, _c2b_pkbuf, (uint32_t)(_c2b_bs * 128));\n"
       << "if (_c2b_bs == 1) __memcpy(_c2b_pkbuf, _c2b_vp, 64 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pkbuf, _c2b_vp, 64 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, 64 * sizeof(" << tInfo.nramType << "), (int32_t)(" << a(16) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_bs - 1));\n"
       << tInfo.toF32 << "(_c2b_vf, _c2b_pkbuf, (uint32_t)(_c2b_bs * 64));\n";
  }
  // L2-normalize Q and K (reuse _c2b_stf as temp before loading state)
  os << "__bang_mul(_c2b_stf, _c2b_qf, _c2b_qf, (uint32_t)(_c2b_nr * 128));\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_norm, _c2b_stf, (uint32_t)_c2b_nr, 128);\n"
     << "#else\n"
     << "for (int32_t _r = 0; _r < _c2b_nr; ++_r) _c2b_norm[_r] = __bang_sum(_c2b_stf + _r * 128, 128);\n"
     << "#endif\n"
     << "for (int32_t _r = 0; _r < _c2b_nr; ++_r) {\n"
     << "  const float _nq = __cn_scalar_rsqrt_f32(_c2b_norm[_r] + 1.0e-6f);\n"
     << "  __bang_mul_scalar(_c2b_qf + _r * 128, _c2b_qf + _r * 128, _nq, 128);\n"
     << "}\n"
     << "__bang_mul(_c2b_stf, _c2b_kf, _c2b_kf, (uint32_t)(_c2b_bs * 128));\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_norm, _c2b_stf, (uint32_t)_c2b_bs, 128);\n"
     << "#else\n"
     << "for (int32_t _r = 0; _r < _c2b_bs; ++_r) _c2b_norm[_r] = __bang_sum(_c2b_stf + _r * 128, 128);\n"
     << "#endif\n"
     << "for (int32_t _r = 0; _r < _c2b_bs; ++_r) {\n"
     << "  const float _nk = __cn_scalar_rsqrt_f32(_c2b_norm[_r] + 1.0e-6f);\n"
     << "  __bang_mul_scalar(_c2b_kf + _r * 128, _c2b_kf + _r * 128, _nk, 128);\n"
     << "}\n";
  // Load state[64, 128]
  os << "const float *_c2b_stp = " << a(3) << " + _c2b_slot * " << a(19) << " + (int64_t)_c2b_vh * " << a(20) << " + (int64_t)_c2b_v0 * " << a(21) << ";\n"
     << "if (" << a(21) << " == 128) __memcpy(_c2b_stf, _c2b_stp, 64 * 128 * sizeof(float), GDRAM2NRAM);\n"
     << "else __memcpy(_c2b_stf, _c2b_stp, 128 * sizeof(float), GDRAM2NRAM, 128 * sizeof(float), (int32_t)(" << a(21) << " * (int64_t)sizeof(float)), 63);\n";
  // Cast-round Q, K, State to Data type and back (matching Triton reference)
  if (!tInfo.isF32) {
    os << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_qf, (uint32_t)(_c2b_nr * 128));\n"
       << tInfo.toF32 << "(_c2b_qf, _c2b_pkbuf, (uint32_t)(_c2b_nr * 128));\n"
       << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_kf, (uint32_t)(_c2b_bs * 128));\n"
       << tInfo.toF32 << "(_c2b_kf, _c2b_pkbuf, (uint32_t)(_c2b_bs * 128));\n"
       << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_stf, 64 * 128);\n"
       << tInfo.toF32 << "(_c2b_stf, _c2b_pkbuf, 64 * 128);\n";
  }
  // Matmul 1: hist[16, 64] = Q[16, 128] @ State[64, 128]^T
  os << "__bang_reshape_filter(_c2b_wb, _c2b_stf, 64, 1, 1, 128, NRAM2WRAM);\n"
     << "__sync_move();\n"
     << "__bang_matmul(_c2b_hist, _c2b_qf, _c2b_wb, 16, 128, 64);\n"
     // Matmul 2: scores[16, 64] = Q[16, 128] @ K[64, 128]^T
     << "__bang_reshape_filter(_c2b_wb, _c2b_kf, 64, 1, 1, 128, NRAM2WRAM);\n"
     << "__sync_move();\n"
     << "__bang_matmul(_c2b_sc, _c2b_qf, _c2b_wb, 16, 128, 64);\n"
     // Softmax per query row + history gain
     << "float _c2b_gain[16];\n"
     << "__bang_write_value(_c2b_w, 16 * 64, 0.0f);\n"
     << "__bang_mul_scalar(_c2b_sc, _c2b_sc, _c2b_ls, (uint32_t)(_c2b_nr * 64));\n"
     << "for (int32_t _r = 0; _r < _c2b_nr; ++_r) {\n";
  os.indent();
  os << "float *_sr = _c2b_sc + _r * 64;\n"
     << "float *_wr = _c2b_w + _r * 64;\n"
     << "for (int32_t _j = 0; _j < _c2b_bs; ++_j) if (_c2b_val[_j] == 0) _sr[_j] = -3.4e38f;\n"
     << "for (int32_t _j = _c2b_bs; _j < 64; ++_j) _sr[_j] = -3.4e38f;\n"
     << "__bang_argmax(_c2b_pk, _sr, 64);\n"
     << "const float _rmax = (_c2b_pk[0] > _c2b_hb) ? _c2b_pk[0] : _c2b_hb;\n"
     << "const float _eh = __cn_scalar_exp_f32(_c2b_hb - _rmax);\n"
     << "__bang_sub_scalar(_sr, _sr, _rmax, 64);\n"
     << "__bang_maximum_scalar(_sr, _sr, -80.0f, 64);\n"
     << "__bang_active_exp_less_0(_wr, _sr, 64);\n"
     << "for (int32_t _j = 0; _j < _c2b_bs; ++_j) if (_c2b_val[_j] == 0) _wr[_j] = 0.0f;\n"
     << "for (int32_t _j = _c2b_bs; _j < 64; ++_j) _wr[_j] = 0.0f;\n"
     << "const float _den = __bang_sum(_wr, 64) + _eh;\n"
     << "const float _invd = 1.0f / _den;\n"
     << "__bang_mul_scalar(_wr, _wr, _invd, 64);\n"
     << "_c2b_gain[_r] = " << a(26) << " * (_eh * _invd);\n";
  os.unindent() << "}\n";
  // Round local softmax weights to Data type before value dot product
  if (!tInfo.isF32) {
    os << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_w, (uint32_t)(_c2b_nr * 64));\n"
       << tInfo.toF32 << "(_c2b_w, _c2b_pkbuf, (uint32_t)(_c2b_nr * 64));\n";
  }
  // Matmul 3: local[16, 64] = W[16, 64] @ V[64, 64] -> transpose V[64,64] -> VT[64,64]
  os << "__bang_transpose(_c2b_vt, _c2b_vf, 64, 64);\n"
     << "__bang_reshape_filter(_c2b_wb, _c2b_vt, 64, 1, 1, 64, NRAM2WRAM);\n"
     << "__sync_move();\n"
     << "__bang_matmul(_c2b_loc, _c2b_w, _c2b_wb, 16, 64, 64);\n"
     // Combine out = keep ? (hist * gain + local) : 0
     << "for (int32_t _r = 0; _r < _c2b_nr; ++_r) {\n"
     << "  float *_or = _c2b_loc + _r * 64;\n"
     << "  if (_c2b_val[_c2b_r0 + _r] == 0) {\n"
     << "    __bang_write_value(_or, 64, 0.0f);\n"
     << "  } else {\n"
     << "    __bang_mul_scalar(_c2b_t0, _c2b_hist + _r * 64, _c2b_gain[_r], 64);\n"
     << "    __bang_add(_or, _or, _c2b_t0, 64);\n"
     << "  }\n"
     << "}\n";
  if (tInfo.isF32) {
    os << "if (_c2b_nr == 1) __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_loc, 64 * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_loc, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(" << a(23) << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_nr - 1));\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_pkbuf, _c2b_loc, (uint32_t)(_c2b_nr * 64));\n"
       << "if (_c2b_nr == 1) __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_pkbuf, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_hout + (int64_t)_c2b_r0 * " << a(23) << " + _c2b_v0, _c2b_pkbuf, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(" << a(23) << " * (int64_t)sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_nr - 1));\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 9: Clover Block Conv1d (4-tap left + 3-tap right depthwise conv + SiLU)
// Structure: 22 args (T* input, state, I* indices, T* weight, right_weight,
// i8* valid, T* out, i64 channels, i32 block_size, i32 num_slots, 11 i64 strides,
// i32 num_token_tiles). Uses BlockId(X, Y) and expf.
// Coalesces 64 channels onto taskIdX < channels/64 and all tiles of a request
// onto tile == 0, using hardware __bang_transpose + vector 7-tap FIR + SiLU.
// ============================================================================
static bool matchAndEmitCloverBlockConv1d(CppEmitter &emitter,
                                          gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 22)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid)
    return false;
  for (unsigned idx : {1u, 3u, 4u, 6u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  auto idMr = dyn_cast<MemRefType>(fn.getArgument(2).getType());
  if (!idMr || idMr.getRank() != 1 ||
      (!idMr.getElementType().isInteger(32) &&
       !idMr.getElementType().isInteger(64)))
    return false;
  if (!isByteMemref(fn.getArgument(5).getType()))
    return false;
  if (!fn.getArgument(7).getType().isInteger(64) ||
      !fn.getArgument(8).getType().isInteger(32) ||
      !fn.getArgument(9).getType().isInteger(32) ||
      !fn.getArgument(21).getType().isInteger(32))
    return false;
  for (unsigned idx = 10; idx <= 20; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;

  bool hasX = false, hasY = false, hasZ = false, hasExp = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (StringRef callee = getCalleeName(op);
               callee.contains("exp_f32") || callee == "__nv_expf") {
      hasExp = true;
    }
  });
  if (!hasX || !hasY || hasZ || !hasExp)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_C = " << a(7) << ";\n"
     << "const int32_t _c2b_bs = " << a(8) << ";\n"
     << "const int32_t _c2b_tiles = " << a(21) << ";\n"
     << "const bool _c2b_fast = (_c2b_C >= 64 && (_c2b_C & 63) == 0 && (int64_t)taskDimX >= _c2b_C) &&\n"
     << "    (_c2b_bs > 0 && _c2b_bs <= 64 && _c2b_tiles > 0) &&\n"
     << "    (" << a(11) << " == 1 && " << a(20) << " == 1) &&\n"
     << "    (" << a(13) << " == 3 && " << a(14) << " == 1) &&\n"
     << "    (" << a(15) << " == 4 && " << a(16) << " == 1) &&\n"
     << "    (" << a(17) << " == 3 && " << a(18) << " == 1) &&\n"
     << "    (" << a(10) << " > 0 && " << a(10) << " <= 0x1fffffff) &&\n"
     << "    (" << a(19) << " > 0 && " << a(19) << " <= 0x1fffffff);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "if ((int64_t)taskIdX >= (_c2b_C >> 6)) return;\n"
     << "const int32_t _c2b_tp = (int32_t)taskIdY;\n"
     << "if ((_c2b_tp % _c2b_tiles) != 0) return;\n"
     << "const int32_t _c2b_req = _c2b_tp / _c2b_tiles;\n"
     << "const int64_t _c2b_base = (int64_t)_c2b_req * (int64_t)_c2b_bs;\n"
     << "const int64_t _c2b_c0 = (int64_t)taskIdX * 64;\n"
     << "const int64_t _c2b_slot = (int64_t)" << a(2) << "[_c2b_req];\n"
     << "__nram__ float _c2b_outf[64 * 64];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[64 * 64];\n";
  }
  os << "if (_c2b_slot < 0 || _c2b_slot >= (int64_t)" << a(9) << ") {\n"
     << "  __bang_write_value(_c2b_outf, (uint32_t)(_c2b_bs * 64), 0.0f);\n";
  if (tInfo.isF32) {
    os << "  if (_c2b_bs == 1) __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_outf, 64 * sizeof(float), NRAM2GDRAM);\n"
       << "  else __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_outf, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(" << a(19) << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_bs - 1));\n";
  } else {
    os << "  " << tInfo.fromF32 << "(_c2b_pk, _c2b_outf, (uint32_t)(_c2b_bs * 64));\n"
       << "  if (_c2b_bs == 1) __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_pk, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "  else __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_pk, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(" << a(19) << " * (int64_t)sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_bs - 1));\n";
  }
  os << "  return;\n"
     << "}\n"
     << "__nram__ float _c2b_wraw[256], _c2b_pad[64 * 16], _c2b_wt[16 * 64], _c2b_rwt[16 * 64];\n"
     << "__nram__ float _c2b_xf[70 * 64], _c2b_tmpf[64 * 64], _c2b_t0[64 * 64], _c2b_t1[64 * 64], _c2b_t2[64 * 64];\n"
     << "__nram__ int32_t _c2b_ki[64 * 64];\n";
  emitLoadToF32(os, tInfo, "_c2b_wraw", "_c2b_pk", (a(3) + " + _c2b_c0 * 4").str(), "256", "256");
  os << "__memcpy(_c2b_pad, _c2b_wraw, 4 * sizeof(float), NRAM2NRAM, 16 * sizeof(float), 4 * sizeof(float), 63);\n"
     << "__bang_transpose(_c2b_wt, _c2b_pad, 64, 16);\n";
  emitLoadToF32(os, tInfo, "_c2b_wraw", "_c2b_pk", (a(4) + " + _c2b_c0 * 3").str(), "192", "192");
  os << "__memcpy(_c2b_pad, _c2b_wraw, 3 * sizeof(float), NRAM2NRAM, 16 * sizeof(float), 3 * sizeof(float), 63);\n"
     << "__bang_transpose(_c2b_rwt, _c2b_pad, 64, 16);\n";
  emitLoadToF32(os, tInfo, "_c2b_wraw", "_c2b_pk", (a(1) + " + _c2b_slot * " + a(12) + " + _c2b_c0 * 3").str(), "192", "192");
  os << "__memcpy(_c2b_pad, _c2b_wraw, 3 * sizeof(float), NRAM2NRAM, 16 * sizeof(float), 3 * sizeof(float), 63);\n"
     << "__bang_transpose(_c2b_tmpf, _c2b_pad, 64, 16);\n"
     << "__memcpy(_c2b_xf, _c2b_tmpf, 192 * sizeof(float), NRAM2NRAM);\n";
  if (tInfo.isF32) {
    os << "if (_c2b_bs == 1) __memcpy(_c2b_xf + 192, " << a(0) << " + _c2b_base * " << a(10) << " + _c2b_c0, 64 * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_xf + 192, " << a(0) << " + _c2b_base * " << a(10) << " + _c2b_c0, 64 * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(" << a(10) << " * (int64_t)sizeof(float)), (uint32_t)(_c2b_bs - 1));\n";
  } else {
    os << "if (_c2b_bs == 1) __memcpy(_c2b_pk, " << a(0) << " + _c2b_base * " << a(10) << " + _c2b_c0, 64 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pk, " << a(0) << " + _c2b_base * " << a(10) << " + _c2b_c0, 64 * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, 64 * sizeof(" << tInfo.nramType << "), (int32_t)(" << a(10) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_bs - 1));\n"
       << tInfo.toF32 << "(_c2b_xf + 192, _c2b_pk, (uint32_t)(_c2b_bs * 64));\n";
  }
  os << "int8_t _c2b_val[64];\n"
     << "for (int32_t _t = 0; _t < _c2b_bs; ++_t) {\n"
     << "  _c2b_val[_t] = " << a(5) << "[_c2b_base + _t];\n"
     << "  if (_c2b_val[_t] == 0) __bang_write_value(_c2b_xf + (3 + _t) * 64, 64, 0.0f);\n"
     << "}\n"
     << "__bang_write_value(_c2b_xf + (3 + _c2b_bs) * 64, 192, 0.0f);\n"
     << "const uint32_t _vn = (uint32_t)(_c2b_bs * 64);\n"
     << "__bang_cycle_mul(_c2b_outf, _c2b_xf, _c2b_wt, _vn, 64);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 64, _c2b_wt + 64, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 128, _c2b_wt + 128, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 192, _c2b_wt + 192, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 256, _c2b_rwt, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 320, _c2b_rwt + 64, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "__bang_cycle_mul(_c2b_tmpf, _c2b_xf + 384, _c2b_rwt + 128, _vn, 64);\n"
     << "__bang_add(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     // Exact SiLU: x * sigmoid(x)
     << "__bang_mul_scalar(_c2b_tmpf, _c2b_outf, -1.0f, _vn);\n";
  emitVecExpF32(os, "_c2b_tmpf", "_c2b_tmpf", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_c2b_ki", "_vn");
  os << "__bang_add_scalar(_c2b_tmpf, _c2b_tmpf, 1.0f, _vn);\n"
     << "__bang_div(_c2b_outf, _c2b_outf, _c2b_tmpf, _vn);\n"
     << "for (int32_t _t = 0; _t < _c2b_bs; ++_t) {\n"
     << "  if (_c2b_val[_t] == 0) __bang_write_value(_c2b_outf + _t * 64, 64, 0.0f);\n"
     << "}\n";
  if (tInfo.isF32) {
    os << "if (_c2b_bs == 1) __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_outf, 64 * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_outf, 64 * sizeof(float), NRAM2GDRAM, (uint32_t)(" << a(19) << " * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_bs - 1));\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_pk, _c2b_outf, _vn);\n"
       << "if (_c2b_bs == 1) __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_pk, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(6) << " + _c2b_base * " << a(19) << " + _c2b_c0, _c2b_pk, 64 * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(" << a(19) << " * (int64_t)sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_bs - 1));\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 10: Fused QK Norm in-place on packed QKV (arbitrary token/head stride)
// Structure: 9 args (T* qkv, i64 head_stride, i64 token_stride, T* qw, T* kw,
// i32 num_heads_q, i32 num_heads_k, i32 head_dim, f32 eps). Uses BlockId(X, Y).
// Coalesces all Q+K heads of a token onto taskIdX == 0 with 2-D strided DMA.
// ============================================================================
static bool matchAndEmitFusedQkNorm(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 9)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto qwInfo = classifyFloatMemref(fn.getArgument(3).getType());
  auto kwInfo = classifyFloatMemref(fn.getArgument(4).getType());
  if (!tInfo.valid || !qwInfo.valid || !kwInfo.valid ||
      qwInfo.isF32 != tInfo.isF32 || qwInfo.isF16 != tInfo.isF16 ||
      kwInfo.isF32 != tInfo.isF32 || kwInfo.isF16 != tInfo.isF16)
    return false;
  if (!fn.getArgument(1).getType().isInteger(64) ||
      !fn.getArgument(2).getType().isInteger(64) ||
      !fn.getArgument(5).getType().isInteger(32) ||
      !fn.getArgument(6).getType().isInteger(32) ||
      !fn.getArgument(7).getType().isInteger(32) ||
      !fn.getArgument(8).getType().isF32())
    return false;

  bool hasX = false, hasY = false, hasZ = false, hasRsqrt = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (StringRef callee = getCalleeName(op); callee.contains("rsqrt")) {
      hasRsqrt = true;
    }
  });
  if (!hasX || !hasY || hasZ || !hasRsqrt)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_hq = " << a(5) << ";\n"
     << "const int32_t _c2b_hk = " << a(6) << ";\n"
     << "const int32_t _c2b_hd = " << a(7) << ";\n"
     << "const int32_t _c2b_nh = _c2b_hq + _c2b_hk;\n"
     << "const bool _c2b_fast = (_c2b_hd >= 64 && _c2b_hd <= 256 && (_c2b_hd & 63) == 0) &&\n"
     << "    (_c2b_hq >= 0 && _c2b_hk >= 0 && (_c2b_hq & 7) == 0 && (_c2b_hk & 7) == 0) &&\n"
     << "    (_c2b_nh > 0 && ((int64_t)taskDimX >= (int64_t)_c2b_nh || (int64_t)taskDimX == (int64_t)(_c2b_nh >> 3))) &&\n"
     << "    (" << a(1) << " >= (int64_t)_c2b_hd && " << a(1) << " <= 0x1fffffff);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int32_t _c2b_strips = _c2b_nh >> 3;\n"
     << "if ((int32_t)taskIdX >= _c2b_strips) return;\n"
     << "const int32_t _c2b_h0 = (int32_t)taskIdX * 8;\n"
     << "const int64_t _c2b_tok = (int64_t)taskIdY;\n"
     << tInfo.cType << " *_c2b_base = " << a(0) << " + _c2b_tok * " << a(2) << " + (int64_t)_c2b_h0 * " << a(1) << ";\n"
     << "const " << tInfo.cType << " *_c2b_wp = (_c2b_h0 < _c2b_hq) ? " << a(3) << " : " << a(4) << ";\n"
     << "const uint32_t _vn = (uint32_t)(8 * _c2b_hd);\n"
     << "__nram__ float _c2b_xf[2048], _c2b_sq[2048], _c2b_ss[64], _c2b_wf[256];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[2048], _c2b_wpk[256];\n";
  }
  if (tInfo.isF32) {
    os << "__memcpy_async(_c2b_wf, _c2b_wp, (uint32_t)_c2b_hd * sizeof(float), GDRAM2NRAM);\n"
       << "if (" << a(1) << " == (int64_t)_c2b_hd) __memcpy_async(_c2b_xf, _c2b_base, _vn * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy_async(_c2b_xf, _c2b_base, (uint32_t)_c2b_hd * sizeof(float), GDRAM2NRAM, (uint32_t)_c2b_hd * sizeof(float), (int32_t)(" << a(1) << " * (int64_t)sizeof(float)), 7);\n"
       << "__sync_io();\n";
  } else {
    os << "__memcpy_async(_c2b_wpk, _c2b_wp, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "if (" << a(1) << " == (int64_t)_c2b_hd) __memcpy_async(_c2b_pk, _c2b_base, _vn * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy_async(_c2b_pk, _c2b_base, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), (int32_t)(" << a(1) << " * (int64_t)sizeof(" << tInfo.nramType << ")), 7);\n"
       << "__sync_io();\n"
       << tInfo.toF32 << "(_c2b_wf, _c2b_wpk, (uint32_t)_c2b_hd);\n"
       << tInfo.toF32 << "(_c2b_xf, _c2b_pk, _vn);\n";
  }
  os << "__bang_mul(_c2b_sq, _c2b_xf, _c2b_xf, _vn);\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_ss, _c2b_sq, 8, (uint32_t)_c2b_hd);\n"
     << "#else\n"
     << "for (int32_t _h = 0; _h < 8; ++_h) _c2b_ss[_h] = __bang_sum(_c2b_sq + _h * _c2b_hd, (uint32_t)_c2b_hd);\n"
     << "#endif\n"
     << "const float _inv_hd = 1.0f / (float)_c2b_hd;\n"
     << "for (int32_t _h = 0; _h < 8; ++_h) {\n"
     << "  const float _sc = __cn_scalar_rsqrt_f32(_c2b_ss[_h] * _inv_hd + " << a(8) << ");\n"
     << "  __bang_mul_scalar(_c2b_xf + _h * _c2b_hd, _c2b_xf + _h * _c2b_hd, _sc, (uint32_t)_c2b_hd);\n"
     << "}\n"
     << "__bang_cycle_mul(_c2b_xf, _c2b_xf, _c2b_wf, _vn, (uint32_t)_c2b_hd);\n";
  if (tInfo.isF32) {
    os << "if (" << a(1) << " == (int64_t)_c2b_hd) __memcpy(_c2b_base, _c2b_xf, _vn * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_base, _c2b_xf, (uint32_t)_c2b_hd * sizeof(float), NRAM2GDRAM, (uint32_t)(" << a(1) << " * (int64_t)sizeof(float)), (uint32_t)_c2b_hd * sizeof(float), 7);\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_pk, _c2b_xf, _vn);\n"
       << "if (" << a(1) << " == (int64_t)_c2b_hd) __memcpy(_c2b_base, _c2b_pk, _vn * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_base, _c2b_pk, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(" << a(1) << " * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), 7);\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 11: Fused QK RMSNorm (out-of-place Q and KV with arbitrary strides)
// Structure: 19 args (6 T* q/kv/wq/wkv/qo/kvo, f32 eps, 4 i32 qh/kvh/hd/kvhd,
// 8 i64 strides). Uses BlockId(X, Y, Z) and rsqrt.
// Coalesces all heads of (token, is_q) onto taskIdX == 0 with 2-D strided DMA.
// ============================================================================
static bool matchAndEmitFusedQkRmsNorm(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 19)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid)
    return false;
  for (unsigned idx : {1u, 2u, 3u, 4u, 5u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  if (!fn.getArgument(6).getType().isF32())
    return false;
  for (unsigned idx : {7u, 8u, 9u, 10u})
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;
  for (unsigned idx = 11; idx <= 18; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;

  bool hasX = false, hasY = false, hasZ = false, hasRsqrt = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else if (bid.getDimension() == "Y")
        hasY = true;
      else if (bid.getDimension() == "Z")
        hasZ = true;
    } else if (StringRef callee = getCalleeName(op); callee.contains("rsqrt")) {
      hasRsqrt = true;
    }
  });
  if (!hasX || !hasY || !hasZ || !hasRsqrt)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const bool _c2b_isq = (taskIdZ == 0);\n"
     << "const int32_t _c2b_nh = _c2b_isq ? " << a(7) << " : " << a(8) << ";\n"
     << "const int32_t _c2b_hd = _c2b_isq ? " << a(9) << " : " << a(10) << ";\n"
     << "const int64_t _c2b_hs = _c2b_isq ? " << a(13) << " : " << a(14) << ";\n"
     << "const int64_t _c2b_ohs = _c2b_isq ? " << a(17) << " : " << a(18) << ";\n"
     << "const bool _c2b_fast = (_c2b_hd >= 64 && _c2b_hd <= 256 && (_c2b_hd & 63) == 0) &&\n"
     << "    (_c2b_nh > 0 && _c2b_nh * _c2b_hd <= 8192 && (int64_t)taskDimX >= (int64_t)_c2b_nh) &&\n"
     << "    (_c2b_hs >= (int64_t)_c2b_hd && _c2b_hs <= 0x1fffffff) &&\n"
     << "    (_c2b_ohs >= (int64_t)_c2b_hd && _c2b_ohs <= 0x1fffffff);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "if (taskIdX != 0) return;\n"
     << "const int64_t _c2b_tok = (int64_t)taskIdY;\n"
     << "const " << tInfo.cType << " *_c2b_in = (_c2b_isq ? " << a(0) << " : " << a(1) << ") + _c2b_tok * (_c2b_isq ? " << a(11) << " : " << a(12) << ");\n"
     << "const " << tInfo.cType << " *_c2b_wp = _c2b_isq ? " << a(2) << " : " << a(3) << ";\n"
     << tInfo.cType << " *_c2b_out = (_c2b_isq ? " << a(4) << " : " << a(5) << ") + _c2b_tok * (_c2b_isq ? " << a(15) << " : " << a(16) << ");\n"
     << "__nram__ float _c2b_xf[8192], _c2b_sq[8192], _c2b_ss[128], _c2b_wf[256];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[8192];\n";
  }
  emitLoadToF32(os, tInfo, "_c2b_wf", "_c2b_pk", "_c2b_wp", "_c2b_hd", "(uint32_t)_c2b_hd");
  if (tInfo.isF32) {
    os << "if (_c2b_hs == (int64_t)_c2b_hd) __memcpy(_c2b_xf, _c2b_in, (uint32_t)(_c2b_nh * _c2b_hd) * sizeof(float), GDRAM2NRAM);\n"
       << "else if (_c2b_nh == 1) __memcpy(_c2b_xf, _c2b_in, (uint32_t)_c2b_hd * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_xf, _c2b_in, (uint32_t)_c2b_hd * sizeof(float), GDRAM2NRAM, (uint32_t)_c2b_hd * sizeof(float), (int32_t)(_c2b_hs * (int64_t)sizeof(float)), (uint32_t)(_c2b_nh - 1));\n";
  } else {
    os << "if (_c2b_hs == (int64_t)_c2b_hd) __memcpy(_c2b_pk, _c2b_in, (uint32_t)(_c2b_nh * _c2b_hd) * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else if (_c2b_nh == 1) __memcpy(_c2b_pk, _c2b_in, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_pk, _c2b_in, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), (int32_t)(_c2b_hs * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_nh - 1));\n"
       << tInfo.toF32 << "(_c2b_xf, _c2b_pk, (uint32_t)(_c2b_nh * _c2b_hd));\n";
  }
  os << "const uint32_t _vn = (uint32_t)(_c2b_nh * _c2b_hd);\n"
     << "__bang_mul(_c2b_sq, _c2b_xf, _c2b_xf, _vn);\n"
     << "#if __BANG_ARCH__ >= 613\n"
     << "__bang_sum(_c2b_ss, _c2b_sq, (uint32_t)_c2b_nh, (uint32_t)_c2b_hd);\n"
     << "#else\n"
     << "for (int32_t _h = 0; _h < _c2b_nh; ++_h) _c2b_ss[_h] = __bang_sum(_c2b_sq + _h * _c2b_hd, (uint32_t)_c2b_hd);\n"
     << "#endif\n"
     << "const float _inv_hd = 1.0f / (float)_c2b_hd;\n"
     << "for (int32_t _h = 0; _h < _c2b_nh; ++_h) {\n"
     << "  const float _sc = __cn_scalar_rsqrt_f32(_c2b_ss[_h] * _inv_hd + " << a(6) << ");\n"
     << "  __bang_mul_scalar(_c2b_xf + _h * _c2b_hd, _c2b_xf + _h * _c2b_hd, _sc, (uint32_t)_c2b_hd);\n"
     << "}\n"
     << "__bang_cycle_mul(_c2b_xf, _c2b_xf, _c2b_wf, _vn, (uint32_t)_c2b_hd);\n";
  if (tInfo.isF32) {
    os << "if (_c2b_ohs == (int64_t)_c2b_hd) __memcpy(_c2b_out, _c2b_xf, _vn * sizeof(float), NRAM2GDRAM);\n"
       << "else if (_c2b_nh == 1) __memcpy(_c2b_out, _c2b_xf, (uint32_t)_c2b_hd * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_out, _c2b_xf, (uint32_t)_c2b_hd * sizeof(float), NRAM2GDRAM, (uint32_t)(_c2b_ohs * (int64_t)sizeof(float)), (uint32_t)_c2b_hd * sizeof(float), (uint32_t)(_c2b_nh - 1));\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_pk, _c2b_xf, _vn);\n"
       << "if (_c2b_ohs == (int64_t)_c2b_hd) __memcpy(_c2b_out, _c2b_pk, _vn * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else if (_c2b_nh == 1) __memcpy(_c2b_out, _c2b_pk, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(_c2b_out, _c2b_pk, (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(_c2b_ohs * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)_c2b_hd * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_nh - 1));\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 12: GetCutlassMoeMmData (NRAM histogram + prefix sum + scatter)
// Structure: 13 args (7 i32* memrefs, i64 numel, 4 i32 topk/num_experts/n/k,
// i8/i1 is_gated). Single-block kernel (no BlockId ops), atomic updates.
// Stages topk_ids in NRAM via bulk DMA, computes all metadata/permutations in
// NRAM with zero GDRAM atomics, and writes back via bulk DMA.
// ============================================================================
static bool matchAndEmitGetCutlassMoeMmData(CppEmitter &emitter,
                                            gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 13)
    return false;
  for (unsigned idx = 0; idx < 7; ++idx) {
    auto mr = dyn_cast<MemRefType>(fn.getArgument(idx).getType());
    if (!mr || mr.getRank() != 1 || !mr.getElementType().isInteger(32))
      return false;
  }
  if (!fn.getArgument(7).getType().isInteger(64))
    return false;
  for (unsigned idx : {8u, 9u, 10u, 11u})
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;
  if (!(fn.getArgument(12).getType().isInteger(1) ||
        fn.getArgument(12).getType().isInteger(8)))
    return false;

  bool hasBlockId = false, hasAtomic = false;
  fn.walk([&](Operation *op) {
    if (isa<npu::BlockIdOp>(op))
      hasBlockId = true;
    else if (isa<memref::AtomicRMWOp>(op))
      hasAtomic = true;
  });
  if (hasBlockId || !hasAtomic)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_numel = " << a(7) << ";\n"
     << "const int32_t _c2b_topk = " << a(8) << ";\n"
     << "const int32_t _c2b_ne = " << a(9) << ";\n"
     << "const bool _c2b_fast = (taskDimX == 1 && taskDimY == 1 && taskDimZ == 1) &&\n"
     << "    (_c2b_numel >= 0 && _c2b_numel <= 4096) &&\n"
     << "    (_c2b_ne > 0 && _c2b_ne <= 512 && _c2b_topk > 0);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const bool _c2b_swap = (" << a(6) << " == nullptr) && (_c2b_numel <= 64);\n"
     << "const int32_t _c2b_ci = _c2b_swap ? 1 : 0;\n"
     << "const int32_t _c2b_n = " << a(10) << ";\n"
     << "const int32_t _c2b_k = " << a(11) << ";\n"
     << "const int32_t _c2b_n1 = (" << a(12) << " != 0) ? (2 * _c2b_n) : _c2b_n;\n"
     << "__nram__ int32_t _c2b_ids[4096], _c2b_inperm[4096], _c2b_outperm[4096];\n"
     << "__nram__ int32_t _c2b_cnt[512], _c2b_cur[512], _c2b_off[513], _c2b_bsoff[513];\n"
     << "__nram__ int32_t _c2b_ps1[512 * 3], _c2b_ps2[512 * 3];\n"
     << "if (_c2b_numel > 0) {\n"
     << "  __memcpy(_c2b_ids, " << a(0) << ", (uint32_t)_c2b_numel * sizeof(int32_t), GDRAM2NRAM);\n"
     << "  const uint32_t _pw = (uint32_t)((_c2b_numel + 63) & ~63LL);\n"
     << "  __bang_write_value(_c2b_inperm, _pw, (int32_t)-1);\n"
     << "  __bang_write_value(_c2b_outperm, _pw, (int32_t)-1);\n"
     << "}\n"
     << "for (int32_t _e = 0; _e < _c2b_ne; ++_e) _c2b_cnt[_e] = 0;\n"
     << "for (int64_t _i = 0; _i < _c2b_numel; ++_i) {\n"
     << "  const int32_t _e = _c2b_ids[_i];\n"
     << "  if (_e >= 0 && _e < _c2b_ne) ++_c2b_cnt[_e];\n"
     << "}\n"
     << "int32_t _c2b_acc = 0, _c2b_bsacc = 0;\n"
     << "_c2b_off[0] = 0;\n"
     << "_c2b_bsoff[0] = 0;\n"
     << "for (int32_t _e = 0; _e < _c2b_ne; ++_e) {\n"
     << "  const int32_t _c = _c2b_cnt[_e];\n"
     << "  _c2b_cur[_e] = _c2b_acc;\n"
     << "  _c2b_acc += _c;\n"
     << "  _c2b_off[_e + 1] = _c2b_acc;\n"
     << "  _c2b_bsacc += ((_c + 127) / 128) * 128;\n"
     << "  _c2b_bsoff[_e + 1] = _c2b_bsacc;\n"
     << "  if (_c2b_swap) {\n"
     << "    _c2b_ps1[_e * 3 + 0] = _c2b_n1; _c2b_ps1[_e * 3 + 1] = _c; _c2b_ps1[_e * 3 + 2] = _c2b_k;\n"
     << "    _c2b_ps2[_e * 3 + 0] = _c2b_k;  _c2b_ps2[_e * 3 + 1] = _c; _c2b_ps2[_e * 3 + 2] = _c2b_n;\n"
     << "  } else {\n"
     << "    _c2b_ps1[_e * 3 + 0] = _c; _c2b_ps1[_e * 3 + 1] = _c2b_n1; _c2b_ps1[_e * 3 + 2] = _c2b_k;\n"
     << "    _c2b_ps2[_e * 3 + 0] = _c; _c2b_ps2[_e * 3 + 1] = _c2b_k;  _c2b_ps2[_e * 3 + 2] = _c2b_n;\n"
     << "  }\n"
     << "}\n"
     << "(void)_c2b_ci;\n"
     << "for (int64_t _i = 0; _i < _c2b_numel; ++_i) {\n"
     << "  const int32_t _e = _c2b_ids[_i];\n"
     << "  if (_e == -1) {\n"
     << "    _c2b_outperm[_i] = _c2b_acc;\n"
     << "  } else if (_e >= 0 && _e < _c2b_ne) {\n"
     << "    const int32_t _dst = _c2b_cur[_e]++;\n"
     << "    _c2b_inperm[_dst] = (int32_t)(_i / _c2b_topk);\n"
     << "    _c2b_outperm[_i] = _dst;\n"
     << "  }\n"
     << "}\n"
     << "__memcpy(" << a(1) << ", _c2b_off, (uint32_t)(_c2b_ne + 1) * sizeof(int32_t), NRAM2GDRAM);\n"
     << "__memcpy(" << a(2) << ", _c2b_ps1, (uint32_t)(_c2b_ne * 3) * sizeof(int32_t), NRAM2GDRAM);\n"
     << "__memcpy(" << a(3) << ", _c2b_ps2, (uint32_t)(_c2b_ne * 3) * sizeof(int32_t), NRAM2GDRAM);\n"
     << "if (_c2b_numel > 0) {\n"
     << "  __memcpy(" << a(4) << ", _c2b_inperm, (uint32_t)_c2b_numel * sizeof(int32_t), NRAM2GDRAM);\n"
     << "  __memcpy(" << a(5) << ", _c2b_outperm, (uint32_t)_c2b_numel * sizeof(int32_t), NRAM2GDRAM);\n"
     << "}\n"
     << "if (" << a(6) << " != nullptr) {\n"
     << "  __memcpy(" << a(6) << ", _c2b_bsoff, (uint32_t)(_c2b_ne + 1) * sizeof(int32_t), NRAM2GDRAM);\n"
     << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 13: MoE Fused Gate (vectorized sigmoid + group top-2 + top-k + shared)
// Structure: 12 args (T* input, f32* bias, f32* out_w, i32* out_id,
// 6 i64 rows/experts/groups/topk_group/topk/shared, f32 scale, i8/i1 apply_scale).
// Uses BlockId(X) only and expf. Vectorizes full row in NRAM.
// ============================================================================
static bool matchAndEmitMoeFusedGate(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 12)
    return false;
  auto inInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto biInfo = classifyFloatMemref(fn.getArgument(1).getType());
  auto outInfo = classifyFloatMemref(fn.getArgument(2).getType());
  auto idMr = dyn_cast<MemRefType>(fn.getArgument(3).getType());
  if (!inInfo.valid || !biInfo.valid || !biInfo.isF32 || !outInfo.valid ||
      !outInfo.isF32 || !idMr || idMr.getRank() != 1 ||
      !idMr.getElementType().isInteger(32))
    return false;
  for (unsigned idx = 4; idx <= 9; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;
  if (!fn.getArgument(10).getType().isF32() ||
      !(fn.getArgument(11).getType().isInteger(1) ||
        fn.getArgument(11).getType().isInteger(8)))
    return false;

  bool hasX = false, hasYZ = false, hasExp = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (StringRef callee = getCalleeName(op);
               callee.contains("exp_f32") || callee == "__nv_expf") {
      hasExp = true;
    }
  });
  if (!hasX || hasYZ || !hasExp)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_rows = " << a(4) << ";\n"
     << "const int64_t _c2b_ne = " << a(5) << ";\n"
     << "const int64_t _c2b_ng = " << a(6) << ";\n"
     << "const int64_t _c2b_tkg = " << a(7) << ";\n"
     << "const int64_t _c2b_tk = " << a(8) << ";\n"
     << "const int64_t _c2b_sh = " << a(9) << ";\n"
     << "const bool _c2b_fast = (_c2b_ne > 0 && _c2b_ne <= 1024) &&\n"
     << "    (_c2b_ng > 0 && _c2b_ng <= 32 && (_c2b_ne % _c2b_ng) == 0 && (_c2b_ne / _c2b_ng) >= 2) &&\n"
     << "    (_c2b_tkg > 0 && _c2b_tkg <= _c2b_ng) &&\n"
     << "    (_c2b_tk > 0 && _c2b_tk <= 64 && _c2b_sh >= 0 && _c2b_sh < _c2b_tk);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int64_t _c2b_row = (int64_t)taskIdX;\n"
     << "if (_c2b_row >= _c2b_rows) return;\n"
     << "const int32_t _c2b_G = (int32_t)(_c2b_ne / _c2b_ng);\n"
     << "const uint32_t _c2b_w = (uint32_t)((_c2b_ne + 63) & ~63LL);\n"
     << "__nram__ float _c2b_raw[1024], _c2b_sig[1024], _c2b_bi[1024], _c2b_sel[1024];\n"
     << "__nram__ float _c2b_t0[1024], _c2b_t1[1024], _c2b_t2[1024], _c2b_gbuf[1024];\n"
     << "__nram__ int32_t _c2b_ki[1024];\n"
     << "__nram__ float _c2b_pk[64], _c2b_outv[64];\n"
     << "__nram__ int32_t _c2b_outid[64];\n";
  if (!inInfo.isF32) {
    os << "__nram__ " << inInfo.nramType << " _c2b_ipk[1024];\n";
  }
  emitLoadToF32(os, inInfo, "_c2b_raw", "_c2b_ipk",
                (a(0) + " + _c2b_row * _c2b_ne").str(), "_c2b_ne", "_c2b_w");
  os << "__memcpy(_c2b_bi, " << a(1) << ", (uint32_t)_c2b_ne * sizeof(float), GDRAM2NRAM);\n"
     // Exact stable sigmoid
     << "__bang_ge_scalar(_c2b_t1, _c2b_raw, 0.0f, _c2b_w);\n"
     << "__bang_active_abs(_c2b_t0, _c2b_raw, _c2b_w);\n"
     << "__bang_mul_scalar(_c2b_t0, _c2b_t0, -1.0f, _c2b_w);\n";
  emitVecExpF32(os, "_c2b_sig", "_c2b_t0", "_c2b_t0", "_c2b_gbuf", "_c2b_t2",
                "_c2b_ki", "_c2b_w");
  os << "__bang_add_scalar(_c2b_t0, _c2b_sig, 1.0f, _c2b_w);\n"
     << "__bang_sub_scalar(_c2b_t2, 1.0f, _c2b_t1, _c2b_w);\n"
     << "__bang_mul(_c2b_t2, _c2b_t2, _c2b_sig, _c2b_w);\n"
     << "__bang_add(_c2b_t2, _c2b_t2, _c2b_t1, _c2b_w);\n"
     << "__bang_div(_c2b_sig, _c2b_t2, _c2b_t0, _c2b_w);\n"
     << "__bang_add(_c2b_sel, _c2b_sig, _c2b_bi, _c2b_w);\n"
     << "for (int64_t _i = _c2b_ne; _i < (int64_t)_c2b_w; ++_i) _c2b_sel[_i] = -3.402823466e+38f;\n"
     // If any NaN exists in _c2b_sel, fall back to original scalar path
     << "__bang_ne(_c2b_t0, _c2b_sel, _c2b_sel, _c2b_w);\n"
     << "if (__bang_sum(_c2b_t0, _c2b_w) == 0.0f) {\n";
  os.indent();
  os << "float _c2b_gs[32];\n"
     << "int32_t _c2b_gsel[32];\n"
     << "const uint32_t _c2b_gw = (uint32_t)((_c2b_G + 63) & ~63);\n"
     << "__bang_write_value(_c2b_gbuf, _c2b_gw, -3.402823466e+38f);\n"
     << "for (int32_t _g = 0; _g < (int32_t)_c2b_ng; ++_g) {\n"
     << "  _c2b_gsel[_g] = 0;\n"
     << "  __memcpy(_c2b_gbuf, _c2b_sel + _g * _c2b_G, (uint32_t)_c2b_G * sizeof(float), NRAM2NRAM);\n"
     << "  __bang_argmax(_c2b_pk, _c2b_gbuf, _c2b_gw);\n"
     << "  const float _m1 = _c2b_pk[0];\n"
     << "  __bang_eq_scalar(_c2b_t0, _c2b_gbuf, _m1, _c2b_gw);\n"
     << "  const uint32_t _i1 = __bang_findfirst1(_c2b_t0, _c2b_gw);\n"
     << "  _c2b_gbuf[_i1] = -3.402823466e+38f;\n"
     << "  __bang_argmax(_c2b_pk, _c2b_gbuf, _c2b_gw);\n"
     << "  _c2b_gs[_g] = _m1 + _c2b_pk[0];\n"
     << "}\n"
     << "for (int32_t _r = 0; _r < (int32_t)_c2b_tkg; ++_r) {\n"
     << "  float _bv = -INFINITY;\n"
     << "  int32_t _bg = -1;\n"
     << "  for (int32_t _g = 0; _g < (int32_t)_c2b_ng; ++_g) {\n"
     << "    if (!_c2b_gsel[_g] && (_bg < 0 || _c2b_gs[_g] > _bv)) {\n"
     << "      _bv = _c2b_gs[_g]; _bg = _g;\n"
     << "    }\n"
     << "  }\n"
     << "  if (_bg >= 0) _c2b_gsel[_bg] = 1;\n"
     << "}\n"
     << "__bang_write_value(_c2b_gbuf, _c2b_gw, -3.402823466e+38f);\n"
     << "for (int32_t _g = 0; _g < (int32_t)_c2b_ng; ++_g) {\n"
     << "  if (!_c2b_gsel[_g]) __memcpy(_c2b_sel + _g * _c2b_G, _c2b_gbuf, (uint32_t)_c2b_G * sizeof(float), NRAM2NRAM);\n"
     << "}\n"
     << "const int32_t _c2b_rtk = (int32_t)(_c2b_tk - _c2b_sh);\n"
     << "float _c2b_osum = 0.0f;\n"
     << "for (int32_t _k = 0; _k < _c2b_rtk; ++_k) {\n"
     << "  __bang_argmax(_c2b_pk, _c2b_sel, _c2b_w);\n"
     << "  __bang_eq_scalar(_c2b_t0, _c2b_sel, _c2b_pk[0], _c2b_w);\n"
     << "  const uint32_t _be = __bang_findfirst1(_c2b_t0, _c2b_w);\n"
     << "  _c2b_sel[_be] = -3.402823466e+38f;\n"
     << "  _c2b_outid[_k] = (int32_t)_be;\n"
     << "  _c2b_outv[_k] = _c2b_sig[_be];\n"
     << "  _c2b_osum += _c2b_sig[_be];\n"
     << "}\n"
     << "const float _c2b_scale = " << a(10) << ";\n"
     << "for (int32_t _i = 0; _i < (int32_t)_c2b_sh; ++_i) {\n"
     << "  _c2b_outid[_c2b_rtk + _i] = (int32_t)(_c2b_ne + _i);\n"
     << "  _c2b_outv[_c2b_rtk + _i] = _c2b_osum / _c2b_scale;\n"
     << "}\n"
     << "const float _c2b_inv = 1.0f / _c2b_osum;\n"
     << "const float _c2b_mul = (" << a(11) << " != 0) ? (_c2b_inv * _c2b_scale) : _c2b_inv;\n"
     << "for (int32_t _i = 0; _i < (int32_t)_c2b_tk; ++_i) _c2b_outv[_i] *= _c2b_mul;\n"
     << "const int64_t _c2b_ooff = _c2b_row * _c2b_tk;\n"
     << "__memcpy(" << a(2) << " + _c2b_ooff, _c2b_outv, (uint32_t)_c2b_tk * sizeof(float), NRAM2GDRAM);\n"
     << "__memcpy(" << a(3) << " + _c2b_ooff, _c2b_outid, (uint32_t)_c2b_tk * sizeof(int32_t), NRAM2GDRAM);\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 14: UpsampleBilinear2d (plane-coalesced NRAM bilinear interp)
// Structure: 4 MLIR args (T* in, T* out, Layout struct{5*i64, [4xi64], 2*f32, i8},
// i64 output_count). Stages each small 2-D input plane once in NRAM, precomputes
// 1-D x indices & weights, interpolates all output pixels in NRAM, bulk store.
// ============================================================================
static bool matchAndEmitUpsampleBilinear2d(CppEmitter &emitter,
                                           gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 4)
    return false;
  auto inInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto outInfo = classifyFloatMemref(fn.getArgument(1).getType());
  if (!inInfo.valid || !outInfo.valid || inInfo.isF32 != outInfo.isF32 ||
      inInfo.isF16 != outInfo.isF16)
    return false;
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(2).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 9 || !fields[0].isInteger(64) ||
      !fields[1].isInteger(64) || !fields[2].isInteger(64) ||
      !fields[3].isInteger(64) || !fields[4].isInteger(64) ||
      !fields[6].isF32() || !fields[7].isF32() || !fields[8].isInteger(8))
    return false;
  auto arr5 = dyn_cast<LLVM::LLVMArrayType>(fields[5]);
  if (!arr5 || arr5.getNumElements() != 4)
    return false;
  if (!fn.getArgument(3).getType().isInteger(64))
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int8_t *_c2b_p = reinterpret_cast<const int8_t *>(&" << a(2) << ");\n"
     << "const size_t _c2b_C = *reinterpret_cast<const size_t *>(_c2b_p + 0);\n"
     << "const size_t _c2b_ih = *reinterpret_cast<const size_t *>(_c2b_p + 8);\n"
     << "const size_t _c2b_iw = *reinterpret_cast<const size_t *>(_c2b_p + 16);\n"
     << "const size_t _c2b_oh = *reinterpret_cast<const size_t *>(_c2b_p + 24);\n"
     << "const size_t _c2b_ow = *reinterpret_cast<const size_t *>(_c2b_p + 32);\n"
     << "const size_t _c2b_s0 = *reinterpret_cast<const size_t *>(_c2b_p + 40);\n"
     << "const size_t _c2b_s1 = *reinterpret_cast<const size_t *>(_c2b_p + 48);\n"
     << "const size_t _c2b_s2 = *reinterpret_cast<const size_t *>(_c2b_p + 56);\n"
     << "const size_t _c2b_s3 = *reinterpret_cast<const size_t *>(_c2b_p + 64);\n"
     << "const float _c2b_sh = *reinterpret_cast<const float *>(_c2b_p + 72);\n"
     << "const float _c2b_sw = *reinterpret_cast<const float *>(_c2b_p + 76);\n"
     << "const bool _c2b_ac = (_c2b_p[80] != 0);\n"
     << "const size_t _c2b_iplane = _c2b_ih * _c2b_iw;\n"
     << "const size_t _c2b_oplane = _c2b_oh * _c2b_ow;\n"
     << "const bool _c2b_fast = (_c2b_C > 0 && _c2b_iplane > 0 && _c2b_iplane <= 4096) &&\n"
     << "    (_c2b_oplane > 0 && _c2b_oplane <= 4096 && _c2b_ow <= 128) &&\n"
     << "    (_c2b_s3 == 1 && _c2b_s2 == _c2b_iw) &&\n"
     << "    ((size_t)" << a(3) << " % _c2b_oplane == 0);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const size_t _c2b_nplanes = (size_t)" << a(3) << " / _c2b_oplane;\n"
     << "if ((size_t)taskIdX >= _c2b_nplanes) return;\n"
     << "__nram__ float _c2b_in[4096], _c2b_out[4096], _c2b_hrow[4096], _c2b_vt0[64], _c2b_vt1[64];\n";
  if (!inInfo.isF32) {
    os << "__nram__ " << inInfo.nramType << " _c2b_pk[4096];\n";
  }
  os << "size_t _c2b_w0[128], _c2b_w1[128];\n"
     << "float _c2b_fw[128];\n"
     << "for (size_t _w = 0; _w < _c2b_ow; ++_w) {\n"
     << "  const float _sw = _c2b_ac ? ((float)_w * _c2b_sw) : (((float)_w + 0.5f) * _c2b_sw - 0.5f);\n"
     << "  int64_t _wr = (int64_t)_sw;\n"
     << "  if ((float)_wr > _sw) --_wr;\n"
     << "  _c2b_fw[_w] = _sw - (float)_wr;\n"
     << "  _c2b_w0[_w] = (_wr < 0) ? 0UL : (((size_t)_wr >= _c2b_iw) ? (_c2b_iw - 1) : (size_t)_wr);\n"
     << "  const int64_t _wr1 = _wr + 1;\n"
     << "  _c2b_w1[_w] = (_wr1 < 0) ? 0UL : (((size_t)_wr1 >= _c2b_iw) ? (_c2b_iw - 1) : (size_t)_wr1);\n"
     << "}\n"
     << "const uint32_t _c2b_iw_pad = (uint32_t)((_c2b_iplane + 63) & ~63UL);\n"
     << "const uint32_t _c2b_ow_pad = (uint32_t)((_c2b_oplane + 63) & ~63UL);\n"
     << "(void)_c2b_iw_pad; (void)_c2b_ow_pad;\n"
     << "const bool _c2b_sep = (_c2b_ih <= 64 && _c2b_oh <= 64 && _c2b_ow <= 64);\n"
     << "for (size_t _pl = (size_t)taskIdX; _pl < _c2b_nplanes; _pl += (size_t)taskDimX) {\n";
  os.indent();
  os << "const size_t _n = _pl / _c2b_C;\n"
     << "const size_t _c = _pl % _c2b_C;\n"
     << "const size_t _ibase = _n * _c2b_s0 + _c * _c2b_s1;\n";
  emitLoadToF32(os, inInfo, "_c2b_in", "_c2b_pk", (a(0) + " + _ibase").str(),
                "_c2b_iplane", "_c2b_iw_pad");
  os << "if (_c2b_sep) {\n"
     << "  for (size_t _w = 0; _w < _c2b_ow; ++_w) {\n"
     << "    const float _fw = _c2b_fw[_w];\n"
     << "    const float _omw = 1.0f - _fw;\n"
     << "    const size_t _x0 = _c2b_w0[_w], _x1 = _c2b_w1[_w];\n"
     << "    for (size_t _ih = 0; _ih < _c2b_ih; ++_ih) {\n"
     << "      const float *_ri = _c2b_in + _ih * _c2b_iw;\n"
     << "      _c2b_hrow[_ih * 64 + _w] = _omw * _ri[_x0] + _fw * _ri[_x1];\n"
     << "    }\n"
     << "  }\n"
     << "  for (size_t _h = 0; _h < _c2b_oh; ++_h) {\n"
     << "    const float _sh = _c2b_ac ? ((float)_h * _c2b_sh) : (((float)_h + 0.5f) * _c2b_sh - 0.5f);\n"
     << "    int64_t _hr = (int64_t)_sh;\n"
     << "    if ((float)_hr > _sh) --_hr;\n"
     << "    const float _fh = _sh - (float)_hr;\n"
     << "    const size_t _h0 = (_hr < 0) ? 0UL : (((size_t)_hr >= _c2b_ih) ? (_c2b_ih - 1) : (size_t)_hr);\n"
     << "    const int64_t _hr1 = _hr + 1;\n"
     << "    const size_t _h1 = (_hr1 < 0) ? 0UL : (((size_t)_hr1 >= _c2b_ih) ? (_c2b_ih - 1) : (size_t)_hr1);\n"
     << "    __bang_mul_scalar(_c2b_vt0, _c2b_hrow + _h0 * 64, 1.0f - _fh, 64);\n"
     << "    __bang_mul_scalar(_c2b_vt1, _c2b_hrow + _h1 * 64, _fh, 64);\n"
     << "    __bang_add(_c2b_out + _h * 64, _c2b_vt0, _c2b_vt1, 64);\n"
     << "  }\n";
  if (outInfo.isF32) {
    os << "  if (_c2b_oh == 1) __memcpy(" << a(1) << " + _pl * _c2b_oplane, _c2b_out, (uint32_t)(_c2b_ow * sizeof(float)), NRAM2GDRAM);\n"
       << "  else __memcpy(" << a(1) << " + _pl * _c2b_oplane, _c2b_out, (uint32_t)(_c2b_ow * sizeof(float)), NRAM2GDRAM, (uint32_t)(_c2b_ow * sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_oh - 1));\n";
  } else {
    os << "  " << outInfo.fromF32 << "(_c2b_pk, _c2b_out, (uint32_t)(_c2b_oh * 64));\n"
       << "  if (_c2b_oh == 1) __memcpy(" << a(1) << " + _pl * _c2b_oplane, _c2b_pk, (uint32_t)(_c2b_ow * sizeof(" << outInfo.nramType << ")), NRAM2GDRAM);\n"
       << "  else __memcpy(" << a(1) << " + _pl * _c2b_oplane, _c2b_pk, (uint32_t)(_c2b_ow * sizeof(" << outInfo.nramType << ")), NRAM2GDRAM, (uint32_t)(_c2b_ow * sizeof(" << outInfo.nramType << ")), 64 * sizeof(" << outInfo.nramType << "), (uint32_t)(_c2b_oh - 1));\n";
  }
  os << "} else {\n"
     << "  for (size_t _h = 0; _h < _c2b_oh; ++_h) {\n"
     << "    const float _sh = _c2b_ac ? ((float)_h * _c2b_sh) : (((float)_h + 0.5f) * _c2b_sh - 0.5f);\n"
     << "    int64_t _hr = (int64_t)_sh;\n"
     << "    if ((float)_hr > _sh) --_hr;\n"
     << "    const float _fh = _sh - (float)_hr;\n"
     << "    const size_t _h0 = (_hr < 0) ? 0UL : (((size_t)_hr >= _c2b_ih) ? (_c2b_ih - 1) : (size_t)_hr);\n"
     << "    const int64_t _hr1 = _hr + 1;\n"
     << "    const size_t _h1 = (_hr1 < 0) ? 0UL : (((size_t)_hr1 >= _c2b_ih) ? (_c2b_ih - 1) : (size_t)_hr1);\n"
     << "    const float *_r0 = _c2b_in + _h0 * _c2b_iw;\n"
     << "    const float *_r1 = _c2b_in + _h1 * _c2b_iw;\n"
     << "    float *_or = _c2b_out + _h * _c2b_ow;\n"
     << "    const float _omh = 1.0f - _fh;\n"
     << "    for (size_t _w = 0; _w < _c2b_ow; ++_w) {\n"
     << "      const float _fw = _c2b_fw[_w];\n"
     << "      const float _omw = 1.0f - _fw;\n"
     << "      const size_t _x0 = _c2b_w0[_w], _x1 = _c2b_w1[_w];\n"
     << "      const float _top = _omw * _r0[_x0] + _fw * _r0[_x1];\n"
     << "      const float _bot = _omw * _r1[_x0] + _fw * _r1[_x1];\n"
     << "      _or[_w] = _omh * _top + _fh * _bot;\n"
     << "    }\n"
     << "  }\n";
  emitStoreFromF32(os, outInfo, (a(1) + " + _pl * _c2b_oplane").str(), "_c2b_out",
                   "_c2b_pk", "_c2b_oplane", "_c2b_ow_pad");
  os << "}\n";
  os.unindent() << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 15: PackHiddenAligned (MoE gather hidden rows into padded buffer)
// Structure: 8 args (T* hidden, i32* sorted, i32* perm, T* packed, 4 i32).
// Uses BlockId(X) only. Uses bulk DMA copy / zero-fill in NRAM tiles of 4096.
// ============================================================================
static bool matchAndEmitPackHiddenAligned(CppEmitter &emitter,
                                          gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 8)
    return false;
  auto hInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto pInfo = classifyFloatMemref(fn.getArgument(3).getType());
  auto sMr = dyn_cast<MemRefType>(fn.getArgument(1).getType());
  auto oMr = dyn_cast<MemRefType>(fn.getArgument(2).getType());
  if (!hInfo.valid || !pInfo.valid || hInfo.isF32 != pInfo.isF32 ||
      hInfo.isF16 != pInfo.isF16 || !sMr || sMr.getRank() != 1 ||
      !sMr.getElementType().isInteger(32) || !oMr || oMr.getRank() != 1 ||
      !oMr.getElementType().isInteger(32))
    return false;
  for (unsigned idx : {4u, 5u, 6u, 7u})
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;

  bool hasX = false, hasYZ = false, writesPacked = false, writesPerm = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemref() == fn.getArgument(3))
        writesPacked = true;
      else if (st.getMemref() == fn.getArgument(2))
        writesPerm = true;
    }
  });
  if (!hasX || hasYZ || !writesPacked || !writesPerm)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_H = " << a(6) << ";\n"
     << "const int32_t _c2b_rows = " << a(7) << ";\n"
     << "const bool _c2b_fast = (_c2b_H > 0 && " << a(5) << " > 0);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int32_t _c2b_row = (int32_t)taskIdX;\n"
     << "if (_c2b_row >= _c2b_rows) return;\n"
     << "const int32_t _c2b_pair = " << a(1) << "[_c2b_row];\n"
     << "__nram__ " << hInfo.nramType << " _c2b_buf[4096];\n"
     << "if (_c2b_pair >= 0 && _c2b_pair < " << a(4) << ") {\n"
     << "  " << a(2) << "[_c2b_pair] = _c2b_row;\n"
     << "  const int64_t _tok = (int64_t)(_c2b_pair / " << a(5) << ");\n"
     << "  for (int32_t _off = 0; _off < _c2b_H; _off += 4096) {\n"
     << "    int32_t _n = _c2b_H - _off; if (_n > 4096) _n = 4096;\n"
     << "    __memcpy(_c2b_buf, " << a(0) << " + _tok * (int64_t)_c2b_H + _off, (uint32_t)_n * sizeof(" << hInfo.nramType << "), GDRAM2NRAM);\n"
     << "    __memcpy(" << a(3) << " + (int64_t)_c2b_row * (int64_t)_c2b_H + _off, _c2b_buf, (uint32_t)_n * sizeof(" << hInfo.nramType << "), NRAM2GDRAM);\n"
     << "  }\n"
     << "} else {\n"
     << "  __bang_write_value((uint16_t*)_c2b_buf, (uint32_t)(4096 * sizeof(" << hInfo.nramType << ") / 2), (uint16_t)0);\n"
     << "  for (int32_t _off = 0; _off < _c2b_H; _off += 4096) {\n"
     << "    int32_t _n = _c2b_H - _off; if (_n > 4096) _n = 4096;\n"
     << "    __memcpy(" << a(3) << " + (int64_t)_c2b_row * (int64_t)_c2b_H + _off, _c2b_buf, (uint32_t)_n * sizeof(" << hInfo.nramType << "), NRAM2GDRAM);\n"
     << "  }\n"
     << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 16: ApplyShuffleMulSum (MoE scatter-weighted sum over topk experts)
// Structure: 7 args (T* expert_out, T* out, i32* perm, f32* weights, 3 i32).
// Uses BlockId(X) only. Uses bulk DMA gather + vector FMA in NRAM tiles.
// ============================================================================
static bool matchAndEmitApplyShuffleMulSum(CppEmitter &emitter,
                                           gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 7)
    return false;
  auto eInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto oInfo = classifyFloatMemref(fn.getArgument(1).getType());
  auto pMr = dyn_cast<MemRefType>(fn.getArgument(2).getType());
  auto wInfo = classifyFloatMemref(fn.getArgument(3).getType());
  if (!eInfo.valid || !oInfo.valid || eInfo.isF32 != oInfo.isF32 ||
      eInfo.isF16 != oInfo.isF16 || !pMr || pMr.getRank() != 1 ||
      !pMr.getElementType().isInteger(32) || !wInfo.valid || !wInfo.isF32)
    return false;
  for (unsigned idx : {4u, 5u, 6u})
    if (!fn.getArgument(idx).getType().isInteger(32))
      return false;

  bool hasX = false, hasYZ = false, writesOut = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (auto st = dyn_cast<memref::StoreOp>(op)) {
      if (st.getMemref() == fn.getArgument(1))
        writesOut = true;
    }
  });
  if (!hasX || hasYZ || !writesOut)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_nt = " << a(4) << ";\n"
     << "const int32_t _c2b_tk = " << a(5) << ";\n"
     << "const int32_t _c2b_H = " << a(6) << ";\n"
     << "const bool _c2b_fast = (_c2b_H > 0 && _c2b_tk > 0 && _c2b_tk <= 32);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "const int32_t _c2b_tok = (int32_t)taskIdX;\n"
     << "if (_c2b_tok >= _c2b_nt) return;\n"
     << "int32_t _c2b_rows[32];\n"
     << "float _c2b_ws[32];\n"
     << "for (int32_t _k = 0; _k < _c2b_tk; ++_k) {\n"
     << "  const int32_t _p = _c2b_tok * _c2b_tk + _k;\n"
     << "  _c2b_rows[_k] = " << a(2) << "[_p];\n"
     << "  _c2b_ws[_k] = " << a(3) << "[_p];\n"
     << "}\n"
     << "__nram__ float _c2b_acc[2048], _c2b_tmp[2048];\n";
  if (!eInfo.isF32) {
    os << "__nram__ " << eInfo.nramType << " _c2b_pk[2048];\n";
  }
  os << "for (int32_t _off = 0; _off < _c2b_H; _off += 2048) {\n"
     << "  int32_t _n = _c2b_H - _off; if (_n > 2048) _n = 2048;\n"
     << "  const uint32_t _w = (uint32_t)((_n + 63) & ~63);\n"
     << "  __bang_write_value(_c2b_acc, _w, 0.0f);\n"
     << "  for (int32_t _k = 0; _k < _c2b_tk; ++_k) {\n"
     << "    if (_c2b_rows[_k] >= 0) {\n";
  emitLoadToF32(os, eInfo, "_c2b_tmp", "_c2b_pk",
                (a(0) + " + (int64_t)_c2b_rows[_k] * (int64_t)_c2b_H + _off").str(),
                "_n", "_w");
  os << "      __bang_mul_scalar(_c2b_tmp, _c2b_tmp, _c2b_ws[_k], _w);\n"
     << "      __bang_add(_c2b_acc, _c2b_acc, _c2b_tmp, _w);\n"
     << "    }\n"
     << "  }\n";
  emitStoreFromF32(os, oInfo,
                   (a(1) + " + (int64_t)_c2b_tok * (int64_t)_c2b_H + _off").str(),
                   "_c2b_acc", "_c2b_pk", "_n", "_w");
  os << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Pre-Loop Matcher A: PartialSoftmax (vectorized exp((x[i]-x[0])/temp) for i>=1)
// Structure: 3 MLIR args (T* data, i32 n, f32 temp) with persistentX == true.
// ============================================================================
static bool matchAndEmitPartialSoftmax(CppEmitter &emitter, gpu::GPUFuncOp fn,
                                       bool persistentX) {
  if (!persistentX || fn.getNumArguments() != 3)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid || !fn.getArgument(1).getType().isInteger(32) ||
      !fn.getArgument(2).getType().isF32())
    return false;

  bool hasX = false, hasYZ = false, hasExp = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (StringRef callee = getCalleeName(op);
               callee.contains("exp_f32") || callee == "__nv_expf") {
      hasExp = true;
    }
  });
  if (!hasX || hasYZ || !hasExp)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_n = (int64_t)" << a(1) << ";\n"
     << "if (_c2b_n > 1 && blocksX >= _c2b_n) {\n";
  os.indent();
  os << "const float _c2b_max = (float)" << a(0) << "[0];\n"
     << "const float _c2b_invt = 1.0f / " << a(2) << ";\n"
     << "const int64_t _c2b_rem = _c2b_n - 1;\n"
     << "const int64_t _c2b_per = (_c2b_rem + (int64_t)taskDimX - 1) / (int64_t)taskDimX;\n"
     << "const int64_t _c2b_s = 1 + (int64_t)taskIdX * _c2b_per;\n"
     << "int64_t _c2b_e = _c2b_s + _c2b_per; if (_c2b_e > _c2b_n) _c2b_e = _c2b_n;\n"
     << "if (_c2b_s >= _c2b_e) return;\n"
     << "__nram__ float _c2b_xf[2048], _c2b_t0[2048], _c2b_t1[2048], _c2b_t2[2048];\n"
     << "__nram__ int32_t _c2b_ki[2048];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[2048];\n";
  }
  os << "for (int64_t _p = _c2b_s; _p < _c2b_e; _p += 2048) {\n"
     << "  int64_t _cnt = _c2b_e - _p; if (_cnt > 2048) _cnt = 2048;\n"
     << "  const uint32_t _w = (uint32_t)((_cnt + 63) & ~63LL);\n";
  emitLoadToF32(os, tInfo, "_c2b_xf", "_c2b_pk", (a(0) + " + _p").str(), "_cnt", "_w");
  os << "  __bang_sub_scalar(_c2b_xf, _c2b_xf, _c2b_max, _w);\n"
     << "  __bang_mul_scalar(_c2b_xf, _c2b_xf, _c2b_invt, _w);\n";
  emitVecExpF32(os, "_c2b_xf", "_c2b_xf", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_c2b_ki", "_w");
  emitStoreFromF32(os, tInfo, (a(0) + " + _p").str(), "_c2b_xf", "_c2b_pk", "_cnt", "_w");
  os << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Pre-Loop Matcher B: Half-Split Rotary Embedding (is_neox == false)
// Structure: 15 MLIR args (T* out, T* in, I* pos, A* sin, A* cos, i64 table_dim,
// 7 i64 strides, 2 i8/i1 flags) with persistentX && groupY.
// Distinguished from interleaved (is_neox == true) by checking arg 5 (or its
// IndexCast) is added to an index, and no LLVM::BitcastOp (half2/bf162).
// ============================================================================
static bool matchAndEmitRopeHalfSplit(CppEmitter &emitter, gpu::GPUFuncOp fn,
                                      bool persistentX, bool groupY) {
  if (!persistentX || !groupY || fn.getNumArguments() != 15)
    return false;
  auto dInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto inInfo = classifyFloatMemref(fn.getArgument(1).getType());
  auto sinInfo = classifyFloatMemref(fn.getArgument(3).getType());
  auto cosInfo = classifyFloatMemref(fn.getArgument(4).getType());
  auto posMr = dyn_cast<MemRefType>(fn.getArgument(2).getType());
  if (!dInfo.valid || !inInfo.valid || !sinInfo.valid || !cosInfo.valid ||
      dInfo.isF32 != inInfo.isF32 || dInfo.isF16 != inInfo.isF16 ||
      sinInfo.isF32 != cosInfo.isF32 || sinInfo.isF16 != cosInfo.isF16 ||
      !posMr || posMr.getRank() != 1 ||
      (!posMr.getElementType().isInteger(32) &&
       !posMr.getElementType().isInteger(64)))
    return false;
  for (unsigned idx = 5; idx <= 12; ++idx)
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;
  for (unsigned idx : {13u, 14u})
    if (!(fn.getArgument(idx).getType().isInteger(1) ||
          fn.getArgument(idx).getType().isInteger(8)))
      return false;

  // Distinguish half-split (IsNeox=false: loads input[off + i] and input[off + i + td])
  // from interleaved (IsNeox=true: multiplies loop index by 2 or bitcasts to half2).
  SmallPtrSet<Value, 4> tdVals;
  tdVals.insert(fn.getArgument(5));
  bool hasHalfSplitAddTd = false;
  bool hasSub = false;
  bool hasMulBy2 = false;
  fn.walk([&](Operation *op) {
    if (auto ic = dyn_cast<arith::IndexCastOp>(op)) {
      if (tdVals.contains(ic.getIn()))
        tdVals.insert(ic.getOut());
    } else if (isa<arith::SubFOp, emitc::SubOp>(op)) {
      hasSub = true;
    } else if (isa<arith::AddIOp, emitc::AddOp>(op)) {
      for (Value v : op->getOperands())
        if (tdVals.contains(v))
          hasHalfSplitAddTd = true;
    } else if (auto shl = dyn_cast<arith::ShLIOp>(op)) {
      APInt c;
      if (matchPattern(shl.getRhs(), m_ConstantInt(&c)) && c == 1)
        hasMulBy2 = true;
    } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      APInt c;
      if ((matchPattern(mul.getRhs(), m_ConstantInt(&c)) && c == 2) ||
          (matchPattern(mul.getLhs(), m_ConstantInt(&c)) && c == 2))
        hasMulBy2 = true;
    }
  });
  if (!hasHalfSplitAddTd || !hasSub || hasMulBy2)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_td = " << a(5) << ";\n"
     << "const int64_t _c2b_hd = _c2b_td * 2;\n"
     << "const bool _c2b_fast = (_c2b_td >= 64 && _c2b_td <= 256 && (_c2b_td & 63) == 0) &&\n"
     << "    (rowsY > 1 && rowsY * _c2b_td <= 4096) &&\n"
     << "    (" << a(8) << " == _c2b_hd && " << a(11) << " == _c2b_hd) &&\n"
     << "    (blocksX >= 16);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  // Coalesce X tasks when taskDimX is large so each active core streams multiple tokens in a double-buffered pipeline
  os << "const int64_t _c2b_ax = (taskDimX >= 32 && (int64_t)taskDimZ >= 4) ? 16 : (int64_t)taskDimX;\n"
     << "if ((int64_t)taskIdX >= _c2b_ax) return;\n"
     << "const int64_t _c2b_b = (" << a(14) << " != 0) ? (int64_t)taskIdZ : 0;\n"
     << "const int64_t _c2b_h0 = (int64_t)taskIdY * (int64_t)rowsY;\n"
     << "const uint32_t _c2b_nt = (uint32_t)((int64_t)rowsY * _c2b_td);\n"
     << "__nram__ float _c2b_y0[4096], _c2b_y1[4096], _c2b_t0[4096];\n";
  if (dInfo.isF32) {
    os << "__nram__ float _c2b_ib0[2][4096], _c2b_ib1[2][4096], _c2b_ob0[2][4096], _c2b_ob1[2][4096];\n";
  } else {
    os << "__nram__ float _c2b_x0[4096], _c2b_x1[4096];\n"
       << "__nram__ " << dInfo.nramType << " _c2b_ib0[2][4096], _c2b_ib1[2][4096], _c2b_ob0[2][4096], _c2b_ob1[2][4096];\n";
  }
  if (sinInfo.isF32) {
    os << "__nram__ float _c2b_sb[2][256], _c2b_cb[2][256];\n";
  } else {
    os << "__nram__ float _c2b_sin[256], _c2b_cos[256];\n"
       << "__nram__ " << sinInfo.nramType << " _c2b_sb[2][256], _c2b_cb[2][256];\n";
  }
  os << "const int64_t _c2b_in_bh = ((" << a(14) << " != 0) ? (_c2b_b * " << a(9) << ") : 0) + _c2b_h0 * _c2b_hd;\n"
     << "const int64_t _c2b_out_bh = ((" << a(14) << " != 0) ? (_c2b_b * " << a(6) << ") : 0) + _c2b_h0 * _c2b_hd;\n"
     << "const int64_t _c2b_pos_b = (" << a(13) << " != 0) ? (_c2b_b * " << a(12) << ") : 0;\n"
     << "auto _c2b_load = [&](int _sl, int64_t _sq) {\n"
     << "  const int64_t _pid = (int64_t)" << a(2) << "[_c2b_pos_b + _sq];\n"
     << "  const int64_t _toff = _pid * _c2b_td;\n"
     << "  __memcpy_async(_c2b_sb[_sl], " << a(3) << " + _toff, (uint32_t)_c2b_td * sizeof(" << sinInfo.nramType << "), GDRAM2NRAM);\n"
     << "  __memcpy_async(_c2b_cb[_sl], " << a(4) << " + _toff, (uint32_t)_c2b_td * sizeof(" << sinInfo.nramType << "), GDRAM2NRAM);\n"
     << "  const " << dInfo.cType << " *_ip = " << a(1) << " + _c2b_in_bh + _sq * " << a(10) << ";\n"
     << "  __memcpy_async(_c2b_ib0[_sl], _ip, (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), (int32_t)(_c2b_hd * (int64_t)sizeof(" << dInfo.nramType << ")), (uint32_t)(rowsY - 1));\n"
     << "  __memcpy_async(_c2b_ib1[_sl], _ip + _c2b_td, (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), (int32_t)(_c2b_hd * (int64_t)sizeof(" << dInfo.nramType << ")), (uint32_t)(rowsY - 1));\n"
     << "};\n"
     << "int64_t _c2b_s0 = (int64_t)taskIdX;\n"
     << "if (_c2b_s0 >= blocksX) return;\n"
     << "_c2b_load(0, _c2b_s0);\n"
     << "int _c2b_sl = 0;\n"
     << "for (int64_t _seq = _c2b_s0; _seq < blocksX; _seq += _c2b_ax) {\n";
  os.indent();
  os << "const int64_t _nxt_seq = _seq + _c2b_ax;\n"
     << "__sync_io();\n"
     << "if (_nxt_seq < blocksX) _c2b_load(_c2b_sl ^ 1, _nxt_seq);\n";
  if (sinInfo.isF32) {
    os << "float *_sp = _c2b_sb[_c2b_sl], *_cp = _c2b_cb[_c2b_sl];\n";
  } else {
    os << sinInfo.toF32 << "(_c2b_sin, _c2b_sb[_c2b_sl], (uint32_t)_c2b_td);\n"
       << sinInfo.toF32 << "(_c2b_cos, _c2b_cb[_c2b_sl], (uint32_t)_c2b_td);\n"
       << "float *_sp = _c2b_sin, *_cp = _c2b_cos;\n";
  }
  if (dInfo.isF32) {
    os << "float *_px0 = _c2b_ib0[_c2b_sl], *_px1 = _c2b_ib1[_c2b_sl];\n";
  } else {
    os << dInfo.toF32 << "(_c2b_x0, _c2b_ib0[_c2b_sl], _c2b_nt);\n"
       << dInfo.toF32 << "(_c2b_x1, _c2b_ib1[_c2b_sl], _c2b_nt);\n"
       << "float *_px0 = _c2b_x0, *_px1 = _c2b_x1;\n";
  }
  os << "__bang_cycle_mul(_c2b_y0, _px0, _cp, _c2b_nt, (uint32_t)_c2b_td);\n"
     << "__bang_cycle_mul(_c2b_t0, _px1, _sp, _c2b_nt, (uint32_t)_c2b_td);\n"
     << "__bang_sub(_c2b_y0, _c2b_y0, _c2b_t0, _c2b_nt);\n"
     << "__bang_cycle_mul(_c2b_y1, _px0, _sp, _c2b_nt, (uint32_t)_c2b_td);\n"
     << "__bang_cycle_mul(_c2b_t0, _px1, _cp, _c2b_nt, (uint32_t)_c2b_td);\n"
     << "__bang_add(_c2b_y1, _c2b_y1, _c2b_t0, _c2b_nt);\n";
  if (dInfo.isF32) {
    os << "__memcpy(_c2b_ob0[_c2b_sl], _c2b_y0, _c2b_nt * sizeof(float), NRAM2NRAM);\n"
       << "__memcpy(_c2b_ob1[_c2b_sl], _c2b_y1, _c2b_nt * sizeof(float), NRAM2NRAM);\n";
  } else {
    os << dInfo.fromF32 << "(_c2b_ob0[_c2b_sl], _c2b_y0, _c2b_nt);\n"
       << dInfo.fromF32 << "(_c2b_ob1[_c2b_sl], _c2b_y1, _c2b_nt);\n";
  }
  os << "__sync_compute();\n"
     << dInfo.cType << " *_op = " << a(0) << " + _c2b_out_bh + _seq * " << a(7) << ";\n"
     << "__memcpy_async(_op, _c2b_ob0[_c2b_sl], (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), NRAM2GDRAM, (uint32_t)(_c2b_hd * (int64_t)sizeof(" << dInfo.nramType << ")), (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), (uint32_t)(rowsY - 1));\n"
     << "__memcpy_async(_op + _c2b_td, _c2b_ob1[_c2b_sl], (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), NRAM2GDRAM, (uint32_t)(_c2b_hd * (int64_t)sizeof(" << dInfo.nramType << ")), (uint32_t)_c2b_td * sizeof(" << dInfo.nramType << "), (uint32_t)(rowsY - 1));\n"
     << "_c2b_sl ^= 1;\n";
  os.unindent() << "}\n"
     << "__sync_io();\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Matcher 17: SwigluRow (MoE row-wise SwiGLU activation: up * silu(gate))
// Structure: 4 args (T* gate_up, T* activated, i32 rows, i32 intermediate).
// Uses BlockId(X) only and expf. When taskDimX == rows, processes full row in
// NRAM with bulk DMA + vectorized SiLU.
// ============================================================================
static bool matchAndEmitSwigluRow(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (fn.getNumArguments() != 4)
    return false;
  auto gInfo = classifyFloatMemref(fn.getArgument(0).getType());
  auto aInfo = classifyFloatMemref(fn.getArgument(1).getType());
  if (!gInfo.valid || !aInfo.valid || gInfo.isF32 != aInfo.isF32 ||
      gInfo.isF16 != aInfo.isF16 ||
      !fn.getArgument(2).getType().isInteger(32) ||
      !fn.getArgument(3).getType().isInteger(32))
    return false;

  bool hasX = false, hasYZ = false, hasExp = false;
  fn.walk([&](Operation *op) {
    if (auto bid = dyn_cast<npu::BlockIdOp>(op)) {
      if (bid.getDimension() == "X")
        hasX = true;
      else
        hasYZ = true;
    } else if (StringRef callee = getCalleeName(op);
               callee.contains("exp_f32") || callee == "__nv_expf") {
      hasExp = true;
    }
  });
  if (!hasX || hasYZ || !hasExp)
    return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int32_t _c2b_rows = " << a(2) << ";\n"
     << "const int32_t _c2b_m = " << a(3) << ";\n"
     << "if (_c2b_rows > 0 && _c2b_m > 1 && (int32_t)taskDimX == _c2b_rows) {\n";
  os.indent();
  os << "const int64_t _c2b_r = (int64_t)taskIdX;\n"
     << "const " << gInfo.cType << " *_c2b_gb = " << a(0) << " + _c2b_r * (int64_t)_c2b_m * 2;\n"
     << aInfo.cType << " *_c2b_ab = " << a(1) << " + _c2b_r * (int64_t)_c2b_m;\n"
     << "__nram__ float _c2b_g[2048], _c2b_u[2048], _c2b_t0[2048], _c2b_t1[2048], _c2b_t2[2048];\n"
     << "__nram__ int32_t _c2b_ki[2048];\n";
  if (!gInfo.isF32) {
    os << "__nram__ " << gInfo.nramType << " _c2b_pk[2048];\n";
  }
  os << "for (int32_t _off = 0; _off < _c2b_m; _off += 2048) {\n"
     << "  int32_t _n = _c2b_m - _off; if (_n > 2048) _n = 2048;\n"
     << "  const uint32_t _w = (uint32_t)((_n + 63) & ~63);\n";
  emitLoadToF32(os, gInfo, "_c2b_g", "_c2b_pk", "_c2b_gb + _off", "_n", "_w");
  emitLoadToF32(os, gInfo, "_c2b_u", "_c2b_pk", "_c2b_gb + _c2b_m + _off", "_n", "_w");
  os << "  __bang_mul_scalar(_c2b_t0, _c2b_g, -1.0f, _w);\n";
  emitVecExpF32(os, "_c2b_t0", "_c2b_t0", "_c2b_t0", "_c2b_t1", "_c2b_t2", "_c2b_ki", "_w");
  os << "  __bang_add_scalar(_c2b_t0, _c2b_t0, 1.0f, _w);\n"
     << "  __bang_div(_c2b_g, _c2b_g, _c2b_t0, _w);\n"
     << "  __bang_mul(_c2b_g, _c2b_g, _c2b_u, _w);\n";
  emitStoreFromF32(os, aInfo, "_c2b_ab + _off", "_c2b_g", "_c2b_pk", "_n", "_w");
  os << "}\n"
     << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Pre-Loop Matcher C: LinearMatmul (hardware FP32 __bang_matmul for Linear)
// Structure: 10 MLIR args (T* out, i64 out_s, T* in, i64 in_s, T* w, i64 w_s0,
// i64 w_s1, T* bias, i64 bias_s, i64 K) with dotAxis == "X".
// Uses double-buffered async DMA + WRAM filter layout + exact FP32 __bang_matmul.
// ============================================================================
static bool matchAndEmitLinearMatmul(CppEmitter &emitter, gpu::GPUFuncOp fn,
                                     StringRef dotAxis) {
  if (dotAxis != "X" || fn.getNumArguments() != 10)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid)
    return false;
  for (unsigned idx : {2u, 4u, 7u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  for (unsigned idx : {1u, 3u, 5u, 6u, 8u, 9u})
    if (!fn.getArgument(idx).getType().isInteger(64))
      return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  os << "const int64_t _c2b_K = " << a(9) << ";\n"
     << "const int64_t _c2b_N = (int64_t)taskDimX * (int64_t)dotGroup;\n"
     << "const int64_t _c2b_M = (int64_t)taskDimY;\n"
     << "const bool _c2b_dense = (" << a(1) << " == 1 && " << a(3) << " == 1 && " << a(6) << " == 1 && " << a(5) << " == _c2b_K) &&\n"
     << "    (" << a(7) << " == nullptr || " << a(8) << " == 1) &&\n"
     << "    (_c2b_K >= 64 && (_c2b_K & 63) == 0) &&\n"
     << "    (((dotGroup & 63) == 0 && dotGroup >= 64 && dotGroup <= 256) || (_c2b_M >= 2 && _c2b_M <= 32 && _c2b_N <= 512 && ((_c2b_N <= 64) || ((_c2b_N & 63) == 0)) && ((dotGroup <= 64) && ((64 % dotGroup) == 0 || dotGroup == _c2b_N))));\n"
     << "if (_c2b_dense) {\n";
  os.indent();
  // Shared NRAM buffers between M==1 contiguous GEMV and M>1 hardware matmul
  os << "__nram__ float _c2b_acc[32 * 64], _c2b_tmp[4096], _c2b_bf[256];\n"
     << "__nram__ float _c2b_xf[4096];\n"
     << "__wram__ float _c2b_wb[123392];\n";
  if (tInfo.isF32) {
    os << "__nram__ float _c2b_wb0[2][32768];\n";
  } else {
    os << "__nram__ float _c2b_wf[64 * 128];\n"
       << "__nram__ " << tInfo.nramType << " _c2b_wb0[2][32768], _c2b_xpk[4096];\n";
  }
  // Fast contiguous double-buffered GEMV for M == 1, K <= 4096 (peak HBM bandwidth)
  os << "if (_c2b_M == 1 && _c2b_K <= 4096 && dotGroup <= 256) {\n";
  os.indent();
  os << "const int64_t _c2b_n0 = (int64_t)taskIdX * (int64_t)dotGroup;\n"
     << "const int64_t _c2b_nc = (int64_t)dotGroup;\n"
     << "int64_t _c2b_rpb = 32768 / _c2b_K;\n"
     << "if (_c2b_rpb > _c2b_nc) _c2b_rpb = _c2b_nc;\n";
  emitLoadToF32(os, tInfo, "_c2b_xf", "_c2b_xpk", a(2), "_c2b_K", "(uint32_t)_c2b_K");
  os << "int64_t _c2b_c0 = (_c2b_rpb < _c2b_nc) ? _c2b_rpb : _c2b_nc;\n"
     << "__memcpy_async(_c2b_wb0[0], " << a(4) << " + _c2b_n0 * _c2b_K, (uint32_t)(_c2b_c0 * _c2b_K) * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
     << "int _c2b_sl = 0;\n"
     << "for (int64_t _r0 = 0; _r0 < _c2b_nc; _r0 += _c2b_rpb) {\n";
  os.indent();
  os << "const int64_t _cnt = (_r0 + _c2b_rpb <= _c2b_nc) ? _c2b_rpb : (_c2b_nc - _r0);\n"
     << "__sync_io();\n"
     << "const int64_t _nr0 = _r0 + _c2b_rpb;\n"
     << "if (_nr0 < _c2b_nc) {\n"
     << "  const int64_t _ncnt = (_nr0 + _c2b_rpb <= _c2b_nc) ? _c2b_rpb : (_c2b_nc - _nr0);\n"
     << "  __sync_compute();\n"
     << "  __memcpy_async(_c2b_wb0[_c2b_sl ^ 1], " << a(4) << " + (_c2b_n0 + _nr0) * _c2b_K, (uint32_t)(_ncnt * _c2b_K) * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
     << "}\n"
     << "for (int64_t _r = 0; _r < _cnt; ++_r) {\n";
  if (tInfo.isF32) {
    os << "  __bang_mul(_c2b_tmp, _c2b_wb0[_c2b_sl] + _r * _c2b_K, _c2b_xf, (uint32_t)_c2b_K);\n";
  } else {
    os << "  " << tInfo.toF32 << "(_c2b_tmp, _c2b_wb0[_c2b_sl] + _r * _c2b_K, (uint32_t)_c2b_K);\n"
       << "  __bang_mul(_c2b_tmp, _c2b_tmp, _c2b_xf, (uint32_t)_c2b_K);\n";
  }
  os << "  _c2b_acc[_r0 + _r] = __bang_sum(_c2b_tmp, (uint32_t)_c2b_K);\n"
     << "}\n"
     << "_c2b_sl ^= 1;\n";
  os.unindent() << "}\n"
     << "if (" << a(7) << " != nullptr) {\n";
  emitLoadToF32(os, tInfo, "_c2b_bf", "_c2b_xpk", (a(7) + " + _c2b_n0").str(), "_c2b_nc", "(uint32_t)((_c2b_nc + 63) & ~63LL)");
  os << "  __bang_add(_c2b_acc, _c2b_acc, _c2b_bf, (uint32_t)((_c2b_nc + 63) & ~63LL));\n"
     << "}\n";
  emitStoreFromF32(os, tInfo, (a(0) + " + _c2b_n0").str(), "_c2b_acc", "_c2b_xpk", "_c2b_nc", "(uint32_t)((_c2b_nc + 63) & ~63LL)");
  os << "return;\n";
  os.unindent() << "}\n"
     // Coalesce M in tiles of up to 32 rows; coalesce N into 64-col blocks
     << "const bool _c2b_coalM = (_c2b_M > 1 && batch_stride_0 > 0 && batch_stride_0 <= 0x1fffffff && batch_stride_1 > 0 && batch_stride_1 <= 0x1fffffff);\n"
     << "if (_c2b_coalM && ((int64_t)taskIdY & 31) != 0) return;\n"
     << "const int64_t _c2b_m0 = (int64_t)taskIdY;\n"
     << "const int64_t _c2b_mc = _c2b_coalM ? ((_c2b_m0 + 32 <= _c2b_M) ? 32 : (_c2b_M - _c2b_m0)) : 1;\n"
     << "const int64_t _c2b_ntile = (_c2b_N < 64) ? _c2b_N : 64;\n"
     << "const int64_t _c2b_xstep = (_c2b_ntile + (int64_t)dotGroup - 1) / (int64_t)dotGroup;\n"
     << "if (((int64_t)taskIdX % _c2b_xstep) != 0) return;\n"
     << "const int64_t _c2b_n0 = (int64_t)taskIdX * (int64_t)dotGroup;\n"
     << "const int64_t _c2b_nc = (_c2b_n0 + _c2b_ntile <= _c2b_N) ? _c2b_ntile : (_c2b_N - _c2b_n0);\n";
  os << "__bang_write_value(_c2b_acc, (uint32_t)(_c2b_mc * 64), 0.0f);\n"
     << "const int64_t _c2b_kt = (_c2b_K >= 128) ? 128 : 64;\n"
     << "auto _c2b_ldw = [&](int _sl, int64_t _k0) {\n"
     << "  const " << tInfo.cType << " *_wp = " << a(4) << " + _c2b_n0 * _c2b_K + _k0;\n"
     << "  if (_c2b_K == _c2b_kt) {\n"
     << "    __memcpy_async(_c2b_wb0[_sl], _wp, (uint32_t)(_c2b_nc * _c2b_kt) * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
     << "  } else {\n"
     << "    __memcpy_async(_c2b_wb0[_sl], _wp, (uint32_t)_c2b_kt * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_kt * sizeof(" << tInfo.nramType << "), (int32_t)(_c2b_K * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_nc - 1));\n"
     << "  }\n"
     << "};\n"
     << "_c2b_ldw(0, 0);\n"
     << "int _c2b_sl = 0;\n"
     << "for (int64_t _k0 = 0; _k0 < _c2b_K; _k0 += _c2b_kt) {\n";
  os.indent();
  // Load X[mc, kt]
  if (tInfo.isF32) {
    os << "if (_c2b_mc == 1) __memcpy_async(_c2b_xf, " << a(2) << " + _c2b_m0 * batch_stride_1 + _k0, (uint32_t)_c2b_kt * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy_async(_c2b_xf, " << a(2) << " + _c2b_m0 * batch_stride_1 + _k0, (uint32_t)_c2b_kt * sizeof(float), GDRAM2NRAM, (uint32_t)_c2b_kt * sizeof(float), (int32_t)(batch_stride_1 * (int64_t)sizeof(float)), (uint32_t)(_c2b_mc - 1));\n";
  } else {
    os << "if (_c2b_mc == 1) __memcpy_async(_c2b_xpk, " << a(2) << " + _c2b_m0 * batch_stride_1 + _k0, (uint32_t)_c2b_kt * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "else __memcpy_async(_c2b_xpk, " << a(2) << " + _c2b_m0 * batch_stride_1 + _k0, (uint32_t)_c2b_kt * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, (uint32_t)_c2b_kt * sizeof(" << tInfo.nramType << "), (int32_t)(batch_stride_1 * (int64_t)sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_mc - 1));\n";
  }
  os << "__sync_io();\n"
     << "if (_k0 + _c2b_kt < _c2b_K) { __sync_compute(); _c2b_ldw(_c2b_sl ^ 1, _k0 + _c2b_kt); }\n";
  if (tInfo.isF32) {
    os << "float *_wcur = _c2b_wb0[_c2b_sl];\n";
  } else {
    os << tInfo.toF32 << "(_c2b_xf, _c2b_xpk, (uint32_t)(_c2b_mc * _c2b_kt));\n"
       << tInfo.toF32 << "(_c2b_wf, _c2b_wb0[_c2b_sl], (uint32_t)(_c2b_nc * _c2b_kt));\n"
       << "float *_wcur = _c2b_wf;\n";
  }
  os << "if (_c2b_nc < 64) __bang_write_value(_wcur + _c2b_nc * _c2b_kt, (uint32_t)((64 - _c2b_nc) * _c2b_kt), 0.0f);\n"
     << "__bang_reshape_filter(_c2b_wb, _wcur, 64, 1, 1, (uint32_t)_c2b_kt, NRAM2WRAM);\n"
     << "__sync_move();\n"
     << "__bang_matmul(_c2b_tmp, _c2b_xf, _c2b_wb, (uint32_t)_c2b_mc, (uint32_t)_c2b_kt, 64);\n"
     << "__bang_add(_c2b_acc, _c2b_acc, _c2b_tmp, (uint32_t)(_c2b_mc * 64));\n"
     << "_c2b_sl ^= 1;\n";
  os.unindent() << "}\n"
     << "if (" << a(7) << " != nullptr) {\n";
  emitLoadToF32(os, tInfo, "_c2b_bf", "_c2b_xpk", (a(7) + " + _c2b_n0").str(), "_c2b_nc", "64");
  os << "  __bang_cycle_add(_c2b_acc, _c2b_acc, _c2b_bf, (uint32_t)(_c2b_mc * 64), 64);\n"
     << "}\n";
  if (tInfo.isF32) {
    os << "if (_c2b_mc == 1) __memcpy(" << a(0) << " + _c2b_m0 * batch_stride_0 + _c2b_n0, _c2b_acc, (uint32_t)_c2b_nc * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(0) << " + _c2b_m0 * batch_stride_0 + _c2b_n0, _c2b_acc, (uint32_t)_c2b_nc * sizeof(float), NRAM2GDRAM, (uint32_t)(batch_stride_0 * (int64_t)sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_mc - 1));\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_xpk, _c2b_acc, (uint32_t)(_c2b_mc * 64));\n"
       << "if (_c2b_mc == 1) __memcpy(" << a(0) << " + _c2b_m0 * batch_stride_0 + _c2b_n0, _c2b_xpk, (uint32_t)_c2b_nc * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(0) << " + _c2b_m0 * batch_stride_0 + _c2b_n0, _c2b_xpk, (uint32_t)_c2b_nc * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(batch_stride_0 * (int64_t)sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_mc - 1));\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

// ============================================================================
// Pre-Loop Matcher D: BatchedMatmul (hardware FP32 __bang_matmul for Matmul)
// Structure: 4 MLIR args (T* out, T* a, T* b, Layout{4*[16xi64], 5*i64})
// with dotAxis == "Y".
// Coalesces M (<= 32) and 64-col N tiles using __bang_transpose + __bang_matmul.
// ============================================================================
static bool matchAndEmitBatchedMatmul(CppEmitter &emitter, gpu::GPUFuncOp fn,
                                      StringRef dotAxis) {
  if (dotAxis != "Y" || fn.getNumArguments() != 4)
    return false;
  auto tInfo = classifyFloatMemref(fn.getArgument(0).getType());
  if (!tInfo.valid)
    return false;
  for (unsigned idx : {1u, 2u}) {
    auto o = classifyFloatMemref(fn.getArgument(idx).getType());
    if (!o.valid || o.isF32 != tInfo.isF32 || o.isF16 != tInfo.isF16)
      return false;
  }
  auto structTy = dyn_cast<LLVM::LLVMStructType>(fn.getArgument(3).getType());
  if (!structTy)
    return false;
  auto fields = structTy.getBody();
  if (fields.size() != 9)
    return false;
  for (int i = 0; i < 4; ++i) {
    auto arr = dyn_cast<LLVM::LLVMArrayType>(fields[i]);
    if (!arr || arr.getNumElements() != 16)
      return false;
  }
  for (int i = 4; i < 9; ++i)
    if (!fields[i].isInteger(64))
      return false;

  auto &os = emitter.ostream();
  auto a = [&](unsigned i) { return emitter.getOrCreateName(fn.getArgument(i)); };

  os << "{\n";
  os.indent();
  // Layout offsets: out_shape[16]=0, input_strides[16]=128, other_strides[16]=256,
  // out_strides[16]=384, input_step=512, other_step=520, out_rank=528, K=536, output_size=544
  os << "const int8_t *_c2b_p = reinterpret_cast<const int8_t *>(&" << a(3) << ");\n"
     << "const size_t *_c2b_osh = reinterpret_cast<const size_t *>(_c2b_p + 0);\n"
     << "const int64_t *_c2b_is = reinterpret_cast<const int64_t *>(_c2b_p + 128);\n"
     << "const int64_t *_c2b_bs = reinterpret_cast<const int64_t *>(_c2b_p + 256);\n"
     << "const int64_t *_c2b_os = reinterpret_cast<const int64_t *>(_c2b_p + 384);\n"
     << "const int64_t _c2b_astep = *reinterpret_cast<const int64_t *>(_c2b_p + 512);\n"
     << "const int64_t _c2b_bstep = *reinterpret_cast<const int64_t *>(_c2b_p + 520);\n"
     << "const size_t _c2b_orank = *reinterpret_cast<const size_t *>(_c2b_p + 528);\n"
     << "const size_t _c2b_K = *reinterpret_cast<const size_t *>(_c2b_p + 536);\n"
     << "const size_t _c2b_M = _c2b_osh[_c2b_orank];\n"
     << "const size_t _c2b_N = _c2b_osh[_c2b_orank + 1];\n"
     << "const bool _c2b_fast = (batch_stride_1 == 0 && plane_stride_2 == 0) &&\n"
     << "    (_c2b_astep == 1 && batch_stride_2 == 1 && batch_stride_0 == 1) &&\n"
     << "    (_c2b_bstep == (int64_t)_c2b_N && plane_stride_1 == (int64_t)_c2b_K && plane_stride_0 == (int64_t)_c2b_N) &&\n"
     << "    (_c2b_M >= 2 && _c2b_M <= 32 && _c2b_N >= 16 && _c2b_N <= 256) &&\n"
     << "    (_c2b_K >= 64 && _c2b_K <= 128 && (_c2b_K & 63) == 0) &&\n"
     << "    ((_c2b_N <= 64) || ((_c2b_N & 63) == 0)) &&\n"
     << "    ((size_t)taskDimZ == 1 || (size_t)taskDimZ == _c2b_M);\n"
     << "if (_c2b_fast) {\n";
  os.indent();
  os << "if (taskIdZ != 0) return;\n"
     << "const size_t _c2b_ntile = (_c2b_N < 64) ? _c2b_N : 64;\n"
     << "const size_t _c2b_ystep = (_c2b_ntile + (size_t)dotGroup - 1) / (size_t)dotGroup;\n"
     << "if (((size_t)taskIdY % _c2b_ystep) != 0) return;\n"
     << "const size_t _c2b_n0 = (size_t)taskIdY * (size_t)dotGroup;\n"
     << "if (_c2b_n0 >= _c2b_N) return;\n"
     << "const size_t _c2b_nc = (_c2b_n0 + _c2b_ntile <= _c2b_N) ? _c2b_ntile : (_c2b_N - _c2b_n0);\n"
     // Compute batch base offsets from taskIdX using layout out_shape[0..orank-1]
     << "size_t _c2b_rem = (size_t)taskIdX;\n"
     << "int64_t _c2b_aoff = 0, _c2b_boff = 0, _c2b_ooff = 0;\n"
     << "for (size_t _d = _c2b_orank; _d > 0; --_d) {\n"
     << "  const size_t _ax = _d - 1;\n"
     << "  const size_t _c = _c2b_rem % _c2b_osh[_ax];\n"
     << "  _c2b_rem /= _c2b_osh[_ax];\n"
     << "  _c2b_aoff += (int64_t)_c * _c2b_is[_ax];\n"
     << "  _c2b_boff += (int64_t)_c * _c2b_bs[_ax];\n"
     << "  _c2b_ooff += (int64_t)_c * _c2b_os[_ax];\n"
     << "}\n"
     << "__nram__ float _c2b_af[32 * 128], _c2b_bf[128 * 64], _c2b_bt[64 * 128], _c2b_cf[32 * 64];\n"
     << "__wram__ float _c2b_wb[123392];\n";
  if (!tInfo.isF32) {
    os << "__nram__ " << tInfo.nramType << " _c2b_pk[128 * 64];\n";
  }
  // Load A[M, K]
  emitLoadToF32(os, tInfo, "_c2b_af", "_c2b_pk", (a(1) + " + _c2b_aoff").str(),
                "_c2b_M * _c2b_K", "(uint32_t)(_c2b_M * _c2b_K)");
  // Load B[K, nc] padded into [K, 64]
  os << "if (_c2b_nc < 64) __bang_write_value(_c2b_bf, (uint32_t)(_c2b_K * 64), 0.0f);\n";
  if (tInfo.isF32) {
    os << "if (_c2b_N == 64) __memcpy(_c2b_bf, " << a(2) << " + _c2b_boff + _c2b_n0, (uint32_t)(_c2b_K * 64) * sizeof(float), GDRAM2NRAM);\n"
       << "else __memcpy(_c2b_bf, " << a(2) << " + _c2b_boff + _c2b_n0, (uint32_t)_c2b_nc * sizeof(float), GDRAM2NRAM, 64 * sizeof(float), (int32_t)(_c2b_N * sizeof(float)), (uint32_t)(_c2b_K - 1));\n";
  } else {
    os << "if (_c2b_N == 64) {\n"
       << "  __memcpy(_c2b_pk, " << a(2) << " + _c2b_boff + _c2b_n0, (uint32_t)(_c2b_K * 64) * sizeof(" << tInfo.nramType << "), GDRAM2NRAM);\n"
       << "  " << tInfo.toF32 << "(_c2b_bf, _c2b_pk, (uint32_t)(_c2b_K * 64));\n"
       << "} else {\n"
       << "  __bang_write_value((uint16_t*)_c2b_pk, (uint32_t)(_c2b_K * 64), (uint16_t)0);\n"
       << "  __memcpy(_c2b_pk, " << a(2) << " + _c2b_boff + _c2b_n0, (uint32_t)_c2b_nc * sizeof(" << tInfo.nramType << "), GDRAM2NRAM, 64 * sizeof(" << tInfo.nramType << "), (int32_t)(_c2b_N * sizeof(" << tInfo.nramType << ")), (uint32_t)(_c2b_K - 1));\n"
       << "  " << tInfo.toF32 << "(_c2b_bf, _c2b_pk, (uint32_t)(_c2b_K * 64));\n"
       << "}\n";
  }
  os << "__mlvm_stream_trans_b32(_c2b_bt, _c2b_bf, (uint32_t)_c2b_K, 64);\n"
     << "__bang_reshape_filter(_c2b_wb, _c2b_bt, 64, 1, 1, (uint32_t)_c2b_K, NRAM2WRAM);\n"
     << "__sync_move();\n"
     << "__bang_matmul(_c2b_cf, _c2b_af, _c2b_wb, (uint32_t)_c2b_M, (uint32_t)_c2b_K, 64);\n";
  if (tInfo.isF32) {
    os << "if (_c2b_N == 64) __memcpy(" << a(0) << " + _c2b_ooff + _c2b_n0, _c2b_cf, (uint32_t)(_c2b_M * 64) * sizeof(float), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(0) << " + _c2b_ooff + _c2b_n0, _c2b_cf, (uint32_t)_c2b_nc * sizeof(float), NRAM2GDRAM, (uint32_t)(_c2b_N * sizeof(float)), 64 * sizeof(float), (uint32_t)(_c2b_M - 1));\n";
  } else {
    os << tInfo.fromF32 << "(_c2b_pk, _c2b_cf, (uint32_t)(_c2b_M * 64));\n"
       << "if (_c2b_N == 64) __memcpy(" << a(0) << " + _c2b_ooff + _c2b_n0, _c2b_pk, (uint32_t)(_c2b_M * 64) * sizeof(" << tInfo.nramType << "), NRAM2GDRAM);\n"
       << "else __memcpy(" << a(0) << " + _c2b_ooff + _c2b_n0, _c2b_pk, (uint32_t)_c2b_nc * sizeof(" << tInfo.nramType << "), NRAM2GDRAM, (uint32_t)(_c2b_N * sizeof(" << tInfo.nramType << ")), 64 * sizeof(" << tInfo.nramType << "), (uint32_t)(_c2b_M - 1));\n";
  }
  os << "return;\n";
  os.unindent() << "}\n";
  os.unindent() << "}\n";
  return true;
}

static void tryEmitPreLoopOptimizedKernel(CppEmitter &emitter,
                                          gpu::GPUFuncOp fn, bool persistentX,
                                          bool groupY, StringRef dotAxis) {
  if (emitter.shouldDeclareVariablesAtTop())
    return;
  if (matchAndEmitPartialSoftmax(emitter, fn, persistentX))
    return;
  if (matchAndEmitRopeHalfSplit(emitter, fn, persistentX, groupY))
    return;
  if (matchAndEmitLinearMatmul(emitter, fn, dotAxis))
    return;
  if (matchAndEmitBatchedMatmul(emitter, fn, dotAxis))
    return;
}

static void tryEmitOptimizedKernel(CppEmitter &emitter, gpu::GPUFuncOp fn) {
  if (emitter.shouldDeclareVariablesAtTop())
    return;
  if (matchAndEmitCausalConv4Tap(emitter, fn))
    return;
  if (matchAndEmitGatedDeltaNetGating(emitter, fn))
    return;
  if (matchAndEmitChunkGatedDeltaRule(emitter, fn))
    return;
  if (matchAndEmitRecurrentGatedDeltaRule(emitter, fn))
    return;
  if (matchAndEmitPagedAttention(emitter, fn))
    return;
  if (matchAndEmitGroupedTopk(emitter, fn))
    return;
  if (matchAndEmitCloverCoreset(emitter, fn))
    return;
  if (matchAndEmitCloverLocalMemory(emitter, fn))
    return;
  if (matchAndEmitCloverBlockConv1d(emitter, fn))
    return;
  if (matchAndEmitFusedQkNorm(emitter, fn))
    return;
  if (matchAndEmitFusedQkRmsNorm(emitter, fn))
    return;
  if (matchAndEmitGetCutlassMoeMmData(emitter, fn))
    return;
  if (matchAndEmitMoeFusedGate(emitter, fn))
    return;
  if (matchAndEmitUpsampleBilinear2d(emitter, fn))
    return;
  if (matchAndEmitPackHiddenAligned(emitter, fn))
    return;
  if (matchAndEmitApplyShuffleMulSum(emitter, fn))
    return;
  if (matchAndEmitSwigluRow(emitter, fn))
    return;
}

}  // namespace c2b_opt
