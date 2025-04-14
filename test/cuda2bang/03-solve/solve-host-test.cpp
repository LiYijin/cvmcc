

#include <iostream>
#include <fstream>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <dlfcn.h>
#include <sys/time.h>

#include "cnrt.h"
#include "../common.h"

using namespace std;
#define HIDDEN_SIZE 256

#define THRESHOLD 1E-2

void solve(float*, float*, float*, float*, float*, float*, float*,
           float*, float*, float*, float*, float*, float*, float*);

unsigned checkResult(const float *result, const float *expect, int size) {
    unsigned int err_cnt = 0;
    for (int i = 0; i < size; i++) {
        if (abs(result[i] - expect[i]) / expect[i] > THRESHOLD) {
            err_cnt++;
        }
    }
    printf("check result over!\n");
    return err_cnt;
}

char *readBinFile(const char *file_name, uint32_t *fileSize) {
    std::filebuf *pbuf;
    std::ifstream filestr;
    size_t size;
    filestr.open(file_name, std::ios::binary);
    if (!filestr) {
        return (char *) ("cannot open file ");
        return NULL;
    }
    pbuf = filestr.rdbuf();
    size = pbuf->pubseekoff(0, std::ios::end, std::ios::in);
    pbuf->pubseekpos(0, std::ios::in);
    char *buffer = new char[size]; //(char *) malloc(size);
    if (NULL == buffer) {
        return (char *) ("cannot malloc buffer size");
        return NULL;
    }
    pbuf->sgetn(buffer, size);
    *fileSize = size;
    filestr.close();
    return buffer;
}

char *ReadFile(const std::string &filePath, size_t &fileSize, void *buffer, size_t bufferSize)
{
  std::ifstream file;
  file.open(filePath, std::ios::binary);
  if (!file.is_open()) {
      printf("Open file failed. path = %s", filePath.c_str());
      return nullptr;
  }

  std::filebuf *buf = file.rdbuf();
  size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
  if (size == 0) {
      printf("file size is 0");
      return nullptr;
  }
  if (size != bufferSize) {
      printf("file size is large than buffer size");
      return nullptr;
  }
  buf->pubseekpos(0, std::ios::in);
  buf->sgetn(static_cast<char *>(buffer), size);
  fileSize = size;
  return static_cast<char *>(buffer);
}


int main(int argc, const char** argv)
{
  CNRT_CHECK(cnrtSetDevice(0));
  cnrtQueue_t queue;
  CNRT_CHECK(cnrtQueueCreate(&queue));

  // host memory
  void *output = nullptr, *state_c = nullptr;
  void *expect_output = nullptr, *expect_state_c = nullptr;

  // device memory
  void *d_output = NULL, *d_state_c = NULL,
       *d_gemvw_0 = NULL, *d_gemvw_1 = NULL, *d_gemvw_2 = NULL, *d_gemvw_3 = NULL,
       *d_gemvu_0 = NULL, *d_gemvu_1 = NULL, *d_gemvu_2 = NULL, *d_gemvu_3 = NULL,
       *d_bias_0 = NULL, *d_bias_1 = NULL, *d_bias_2 = NULL, *d_bias_3 = NULL;

  // read input
  void *whole_input = malloc(14 * HIDDEN_SIZE * sizeof(float));
  size_t fileSize;
  char *fileData = ReadFile("input.bin", fileSize, whole_input, 14 * HIDDEN_SIZE * sizeof(float));
  if (fileData == nullptr)
    {
      printf("Read whole_input failed");
      return -1;
    }

  // read expect
  void *whole_expect = malloc(2 * HIDDEN_SIZE * sizeof(float));
  fileData = ReadFile("expect.bin", fileSize, whole_expect, 2 * HIDDEN_SIZE * sizeof(float));
  if (fileData == nullptr)
    {
      printf("Read expect failed");
      return -1;
    }

  // host memory 分配数据
  output = whole_input;
  state_c = (void *) ((float *)whole_input + HIDDEN_SIZE);

  expect_output = whole_expect;
  expect_state_c = (void *) ((float *)whole_expect + HIDDEN_SIZE);


  // device memory allocation
  void *d_whole_input = nullptr;
  CNRT_CHECK(cnrtMalloc(&d_whole_input, 14 * HIDDEN_SIZE * sizeof(float)));

  // device memory 分配数据
  d_output = d_whole_input;
  d_state_c = (void *) ((float *)d_whole_input + HIDDEN_SIZE);
  d_gemvw_0 = (void *) ((float *)d_whole_input + 2 * HIDDEN_SIZE);
  d_gemvw_1 = (void *) ((float *)d_whole_input + 3 * HIDDEN_SIZE);
  d_gemvw_2 = (void *) ((float *)d_whole_input + 4 * HIDDEN_SIZE);
  d_gemvw_3 = (void *) ((float *)d_whole_input + 5 * HIDDEN_SIZE);
  d_gemvu_0 = (void *) ((float *)d_whole_input + 6 * HIDDEN_SIZE);
  d_gemvu_1 = (void *) ((float *)d_whole_input + 7 * HIDDEN_SIZE);
  d_gemvu_2 = (void *) ((float *)d_whole_input + 8 * HIDDEN_SIZE);
  d_gemvu_3 = (void *) ((float *)d_whole_input + 9 * HIDDEN_SIZE);
  d_bias_0 = (void *) ((float *)d_whole_input + 10 * HIDDEN_SIZE);
  d_bias_1 = (void *) ((float *)d_whole_input + 11 * HIDDEN_SIZE);
  d_bias_2 = (void *) ((float *)d_whole_input + 12 * HIDDEN_SIZE);
  d_bias_3 = (void *) ((float *)d_whole_input + 13 * HIDDEN_SIZE);

  // copy data to device
  CNRT_CHECK(cnrtMemcpy(d_whole_input, whole_input, 14 * HIDDEN_SIZE * sizeof(float), cnrtMemcpyHostToDev));


  void *args[] = { &d_output, &d_state_c, &d_gemvw_0, &d_gemvw_1,
      &d_gemvw_2, &d_gemvw_3, &d_gemvu_0, &d_gemvu_1,
      &d_gemvu_2, &d_gemvu_3, &d_bias_0, &d_bias_1,
      &d_bias_2, &d_bias_3 };

  uint32_t blockDim = 8;

  cnrtDim3_t dim;
  cnrtFunctionType_t func_type;
  get_policy_function_block(&dim, &func_type);
  dim.x = blockDim;

  // Note:: The solve kernel cannot warmup! It can only execute once! Because the state_c is readed and writed in the kernel.

  CNRT_CHECK(cnrtInvokeKernel((void*)&solve, dim, func_type, args, 0, queue));

  CNRT_CHECK(cnrtQueueSync(queue));

  CNRT_CHECK(cnrtMemcpy(output,
                        d_output,
                        sizeof(float) * HIDDEN_SIZE,
                        cnrtMemcpyDevToHost));
  CNRT_CHECK(cnrtMemcpy(state_c,
                        d_state_c,
                        sizeof(float) * HIDDEN_SIZE,
                        cnrtMemcpyDevToHost));

  printf("in ONLINE_MODE\n");

  cout << "output: " << *((float *)output) << " " << *((float *)output + 1) << endl;
  cout << "expect_output: " << *((float *)expect_output) << " " << *((float *)expect_output + 1) << endl;
  cout << "state_c: " << *((float *)state_c) << " " << *((float *)state_c + 1) << endl;
  cout << "expect_state_c: " << *((float *)expect_state_c) << " " << *((float *)expect_state_c + 1) << endl;

  unsigned output_err_cnt = checkResult((float *)output, (float *)expect_output, HIDDEN_SIZE);
  cout << "output wrong count: " << output_err_cnt << " in " << HIDDEN_SIZE << " elements" << endl;
  unsigned state_c_err_cnt = checkResult((float *)state_c, (float *)expect_state_c, HIDDEN_SIZE);
  cout << "state_c wrong count: " << state_c_err_cnt << " in " << HIDDEN_SIZE << " elements" << endl;

  CNRT_CHECK(cnrtFree(d_whole_input));

  free(whole_input);
  free(whole_expect);

  CNRT_CHECK(cnrtQueueDestroy(queue));

  return 0;
}
