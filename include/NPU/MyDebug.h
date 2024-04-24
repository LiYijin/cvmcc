#ifndef NPU_MYDEBUG_H
#define NPU_MYDEBUG_H

#define DEBUG

#ifdef DEBUG
#define ICT_DEBUG(x) llvm::errs() << "[ict-debug] " << x << "\n"
#define ICT_ERROR(x) llvm::errs() << "[ict-error] " << x << "\n"
#else
#define ICT_DEBUG(x)
#define ICT_ERROR(x)
#endif // DEBUG

#define CHECK_NULLPTR(x)                                                       \
  if (x == nullptr) {                                                          \
    ICT_ERROR("nullptr! in " << __FILE__ << ":" << __LINE__);                  \
    exit(-1);                                                                  \
  }



#endif // NPU_MYDEBUG_H