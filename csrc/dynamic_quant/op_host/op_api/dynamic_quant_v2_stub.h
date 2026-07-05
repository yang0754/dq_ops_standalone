/*
 * Stub for dynamic_quant_v2 L0 API dependency.
 * In the full ops-nn project, DynamicQuantV2 is provided by quant/dynamic_quant_v2/.
 * For standalone use, DynamicQuantV2 is only required for:
 *   1. Ascend950 (regbase) platform
 *   2. Non-symmetric quantization modes
 *
 * For symmetric pertoken quantization on A2/A3 platforms, the l0op::DynamicQuant
 * path is used instead, so this stub is sufficient for compilation.
 */

#ifndef DYNAMIC_QUANT_V2_STUB_H
#define DYNAMIC_QUANT_V2_STUB_H

#include "opdev/op_executor.h"

namespace l0op {

// Minimal stub: returns nullptr to trigger error if actually called.
// Real usage requires the full dynamic_quant_v2 operator.
inline std::tuple<aclTensor*, aclTensor*, aclTensor*>
DynamicQuantV2(const aclTensor* x, const aclTensor* smoothScales,
               const aclTensor* groupIndex, int32_t dstType,
               bool isSymmetrical, const char* quantMode,
               float dstTypeMax, aclOpExecutor* executor)
{
    (void)x; (void)smoothScales; (void)groupIndex;
    (void)dstType; (void)isSymmetrical; (void)quantMode;
    (void)dstTypeMax; (void)executor;
    return std::make_tuple(nullptr, nullptr, nullptr);
}

} // namespace l0op

#endif // DYNAMIC_QUANT_V2_STUB_H
