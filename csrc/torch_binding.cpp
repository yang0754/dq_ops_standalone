/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Standalone torch binding for DynamicQuant operator.
 *
 * DynamicQuant: Per-token symmetric dynamic quantization.
 *   Input:  x [*, K] (FP16/BF16), optional smooth_scales
 *   Output: y [*, K] (INT8), scale [*] (FLOAT32)
 *
 * The torch_adpt function is defined inline here since the original
 * ops-nn project does not ship a separate *_torch_adpt.h file.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace dq_ops {

// =========================================================================
// torch_adpt: PyTorch -> ACLNN bridge
// =========================================================================

std::tuple<at::Tensor, at::Tensor> npu_dynamic_quant(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& smooth_scales = c10::nullopt)
{
    // Validate input
    TORCH_CHECK(x.device().is_privateuseone(),
                "dynamic_quant: x must be on NPU device, got ", x.device());
    TORCH_CHECK(x.dim() >= 1,
                "dynamic_quant: x must have at least 1 dimension, got ", x.dim());
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "dynamic_quant: x dtype must be FP16 or BF16, got ", x.scalar_type());

    if (smooth_scales.has_value()) {
        const auto& s = smooth_scales.value();
        TORCH_CHECK(s.device().is_privateuseone(),
                    "dynamic_quant: smooth_scales must be on NPU device");
        TORCH_CHECK(s.dim() == 1 && s.size(0) == x.size(-1),
                    "dynamic_quant: smooth_scales shape must be [K], got ", s.sizes());
    }

    // Allocate outputs
    auto y = at::empty_like(x, x.options().dtype(c10::kChar));  // INT8
    auto scale = at::empty(x.sizes().slice(0, x.dim() - 1),     // all dims except last
                           x.options().dtype(c10::kFloat));

    // ★ Execute via ACLNN
    EXEC_NPU_CMD(aclnnDynamicQuant, x, smooth_scales, y, scale);

    return std::make_tuple(y, scale);
}

} // namespace dq_ops

// =========================================================================
// TORCH_LIBRARY registration
// =========================================================================

TORCH_LIBRARY(_C_dq_quant, ops) {
    // ---- dynamic_quant (basic pertoken symmetric) ----
    ops.def(
        "dynamic_quant(Tensor x, Tensor? smooth_scales=None) -> (Tensor y, Tensor scale)");
    ops.impl("dynamic_quant",
             torch::kPrivateUse1,
             &dq_ops::npu_dynamic_quant);
}
