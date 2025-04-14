#ifndef _BANGC_COMMON_H
#define _BANGC_COMMON_H

#include <cn_api.h>
#include <cnrt.h>
#include <iomanip>

#define ELEM_NUM 512
#define NFU_ALIGN_SIZE 128
#define BLOCK 32

#if (__BANG_ARCH__ == 372)
#define MAX_NRAM_SIZE 655360
#define MAX_SRAM_SIZE 4063232
#else // mtp_592
#define MAX_NRAM_SIZE 327680
#define MAX_SRAM_SIZE 1966080
#endif

#define CNDRV_CHECK(val)                                                       \
  do                                                                           \
  {                                                                            \
    CNresult ret = val;                                                        \
    if (ret)                                                                   \
    {                                                                          \
      const char *error_string;                                                \
      cnGetErrorString(ret, &error_string);                                    \
      printf("[%s:%d] CNDRV error, code=%u(%s) \"%s\" \n", __FILE__, __LINE__, \
             (unsigned int)ret, error_string, #val);                           \
      exit(-1);                                                                \
    }                                                                          \
  } while (0)

inline int32_t get_core_num_per_cluster()
{
  CNdev mlu_dev;
  CNDRV_CHECK(cnCtxGetDevice(&mlu_dev));
  int32_t core_num_per_cluster = -1;
  CNDRV_CHECK(
      cnDeviceGetAttribute(&core_num_per_cluster,
                           CN_DEVICE_ATTRIBUTE_MAX_CORE_COUNT_PER_CLUSTER,
                           mlu_dev));
  return core_num_per_cluster;
}

inline int32_t get_cluster_num()
{
  CNcontext drv_ctx;
  CNctxConfigParam ctx_conf_param;
  CNDRV_CHECK(cnCtxGetCurrent(&drv_ctx));
  CNDRV_CHECK(cnGetCtxConfigParam(drv_ctx,
                                  CN_CTX_CONFIG_VISIBLE_CLUSTER_NUM,
                                  &ctx_conf_param));
  return (int32_t)ctx_conf_param.visibleClusterNumber;
}

inline void get_policy_function_block(cnrtDim3_t *dim, cnrtFunctionType_t *func_type)
{
  *func_type = cnrtFuncTypeBlock;
  dim->x = 1;
  dim->y = 1;
  dim->z = 1;
  return;
}

inline void get_policy_function_union1(cnrtDim3_t *dim, cnrtFunctionType_t *func_type)
{
  *func_type = cnrtFuncTypeUnion1;
  dim->x = get_core_num_per_cluster();
  dim->y = get_cluster_num();
  dim->z = 1;
  return;
}

#endif // _BANGC_COMMON_H