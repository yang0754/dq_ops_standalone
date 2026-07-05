/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * Simplified kernel entry for ascend910b, FP16/BF16 -> INT8 only.
 * Removed: 310P paths, MoE (group_index) paths, Ascend950 regbase paths.
 */

#include "kernel_operator.h"
#include "dynamic_quant.h"
#include "dynamic_quant_single_row.h"
#include "dynamic_quant_multi_row.h"
#include "dynamic_quant_db.h"
#include "dynamic_quant_large_shape_opt.h"

#ifdef __CCE_KT_TEST__
#define KERNEL_LINKAGE static
#else
#define KERNEL_LINKAGE extern "C"
#endif

using namespace AscendC;
using namespace DynamicQuantNDOpt;

#define INIT_AND_PROCESS                                                        \
    do {                                                                         \
        op.Init(x, smooth_scales, y, scale, nullptr, workSpace, &tilingData);    \
        op.Process();                                                            \
    } while (0)

KERNEL_LINKAGE __global__ __aicore__ void dynamic_quant(
    GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR group_index, GM_ADDR y,
    GM_ADDR scale, GM_ADDR workSpace, GM_ADDR tiling)
{
    if (x == nullptr || y == nullptr || scale == nullptr) {
        return;
    }

    GM_ADDR user1 = GetUserWorkspace(workSpace);
    if (user1 == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= tilingData.coreNum) {
        return;
    }

    TPipe pipe;

    // TilingKey dispatch for ascend910b (__CCE_AICORE__ >= 220)
    // Key 0/1:  basic DynamicQuant (BF16 / FP16)
    // Key 2/3:  double-buffer DynamicQuantDbOpt (BF16 / FP16)
    // Key 6:    large-shape optimized
    // Key 10:   multi-row (large last dim, single-buffer)
    // Key 100:  single-row (special last dim, single-buffer)
    if (TILING_KEY_IS(0) || TILING_KEY_IS(1)) {
        DynamicQuant<DTYPE_X, DTYPE_Y> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(2) || TILING_KEY_IS(3)) {
        DynamicQuantDbOpt<DTYPE_X, DTYPE_Y> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(6)) {
        DynamicQuantLargeShapeOpt<DTYPE_X, DTYPE_Y> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(10)) {
        DynamicQuantMultiRow<DTYPE_X, DTYPE_Y> op(&pipe);
        INIT_AND_PROCESS;
    } else if (TILING_KEY_IS(100)) {
        DynamicQuantSingleRow<DTYPE_X, DTYPE_Y> op(&pipe);
        INIT_AND_PROCESS;
    }
}
