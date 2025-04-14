#pragma once
namespace lstm
{
  enum LSTMScaleParams
  {
    kLstmGateNumber = 4,
    kHiddenSize = 256,
    kInputSize = 256,
    kCellNumber = 10,
    kLstmTimestep = 100,
  };

  enum LSTMKernelScaleParams
  {
    kThreadsPerWarp = 256, // 32,
    kWarpsPerBlock = 1,    // 8
    kColumnsPerBlock = kThreadsPerWarp,
    kGemvBlockNumber = kHiddenSize / kColumnsPerBlock,
    kRowsPerWarp = kHiddenSize / kWarpsPerBlock,
  };

  struct CellModel
  {
    float weights_w[kLstmGateNumber][kInputSize][kHiddenSize];
    float weights_u[kLstmGateNumber][kHiddenSize][kHiddenSize];
    float bias[kLstmGateNumber][kHiddenSize];
  };

#pragma pack(push, 1)
  struct ModelParams
  {
    CellModel cell_model[kCellNumber];
  };
#pragma pack(pop)

  struct CellState
  {
    float data[kHiddenSize];
  };

  struct CellTemp
  {
    float data[kLstmGateNumber][kHiddenSize];
  };

#pragma pack(push, 1)
  struct CellParams
  {
    CellState cell_state_h[kCellNumber + 1][kLstmTimestep + 1];
    CellState cell_state_c[kCellNumber];
    CellTemp gemvw_temp[kCellNumber];
    CellTemp gemvu_temp[kCellNumber];
    CellTemp cell_temp[kCellNumber];
  };
#pragma pack(pop)
} // namespace lstm

void gemv(lstm::ModelParams *, lstm::CellParams *,
          int, int);
void solve(lstm::ModelParams *, lstm::CellParams *,
           int, int);
