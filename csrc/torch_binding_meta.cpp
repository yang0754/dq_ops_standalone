/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Meta (shape-inference) implementations for DynamicQuant.
 */

#include <torch/extension.h>
#include <torch/library.h>

namespace {

std::tuple<at::Tensor, at::Tensor>
dynamic_quant_meta(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& smooth_scales)
{
    // y: same shape as x, INT8
    auto y = at::empty(x.sizes(), x.options().dtype(at::kChar));
    // scale: all dims except last, FLOAT32
    auto scale = at::empty(x.sizes().slice(0, x.dim() - 1),
                           x.options().dtype(at::kFloat));
    return std::make_tuple(y, scale);
}

TORCH_LIBRARY_IMPL(_C_dq_quant, Meta, ops) {
    ops.impl("dynamic_quant", &dynamic_quant_meta);
}

} // anonymous namespace
