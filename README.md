# dq_ops — Standalone DynamicQuant Operator (ascend910b, INT8 only)

从 ops-nn 项目的 `quant/dynamic_quant/` 中独立抽取的 **DynamicQuant**（动态量化）算子工程，**已精简为仅支持 ascend910b 平台，FP16/BF16 → INT8 量化**。

## 算子简介

**DynamicQuant** 实现 Per-Token 对称动态量化：

```
scale = row_max(abs(x)) / dtypeMax
y = round(x / scale)
```

- 输入: `x [*, K]` (FP16/BF16), 可选 `smooth_scales [K]`
- 输出: `y [*, K]` (INT8), `scale [*]` (FLOAT32)
- 支持平台: **仅 Ascend910b (A2)**
- 量化类型: **仅 per-token 对称量化到 INT8**

## 目录结构

```
dq_ops_standalone/
├── README.md
├── setup.py                          # Python 打包入口
├── CMakeLists.txt                    # Pipeline A: 编译 dq_ops_C.so
├── pyproject.toml                    # PEP 517 配置
├── cmake/utils.cmake                 # CMake 工具
├── dq_ops/                           # Python 包
│   ├── __init__.py                   # enable() + API
│   ├── utils.py
│   └── _cann_ops_custom/             # Pipeline B 安装目录
└── csrc/
    ├── CMakeLists.txt                # Pipeline B: CANN 自定义算子包
    ├── build.sh                      # 通用构建脚本
    ├── build_dq_ops.sh               # ★ 算子编译入口
    ├── cmake/                        # CMake 构建框架
    ├── common/                       # 共享基础设施
    ├── aclnn_torch_adapter/
    │   └── op_api_common.h           # EXEC_NPU_CMD 宏
    ├── torch_binding.cpp             # ★ TORCH_LIBRARY 注册 + torch_adpt
    ├── torch_binding_meta.cpp        # ★ Meta 实现
    └── dynamic_quant/                # ★ 算子源码
        ├── op_host/
        │   ├── CMakeLists.txt
        │   ├── dynamic_quant_def.cpp       # OpDef 注册 (仅 ascend910b)
        │   ├── dynamic_quant_infershape.cpp # Shape 推导
        │   ├── dynamic_quant_tiling.cpp     # Tiling 策略
        │   ├── dynamic_quant_tiling.h       # Tiling 数据结构
        │   ├── config/ascend910b/
        │   │   └── dynamic_quant_binary.json # 2 个编译条目 (fp16/bf16 -> int8)
        │   └── op_api/
        │       ├── aclnn_dynamic_quant.cpp  # ACLNN API
        │       ├── aclnn_dynamic_quant.h
        │       ├── dynamic_quant.cpp        # L0 API
        │       └── dynamic_quant.h
        └── op_kernel/
            ├── dynamic_quant.cpp            # 内核入口
            ├── dynamic_quant.h              # 计算核心类
            ├── dynamic_quant_single_row.h   # 单行模式
            ├── dynamic_quant_multi_row.h    # 多行模式
            └── ...                          # 更多内核变体
```

## 精简变更说明

基于 `master` 分支的原始项目，`simplify-910b-int8-only` 分支做了以下精简：

| 变更 | 原始 | 精简后 |
|------|------|--------|
| 支持平台 | 6 个 (A2/A3/A5/310P/Kirin) | 1 个 (A2) |
| 编译条目 | 10 个 (fp16/bf16 × int8/int4/fp8) | 2 个 (fp16→int8, bf16→int8) |
| def.cpp 行数 | 161 行 | 57 行 |
| config 目录数 | 6 个 | 1 个 |

## 构建与安装

### 前置条件

```bash
pip install torch==2.10.0 torch-npu==2.10.0 pybind11 cmake
```

### 安装

```bash
cd dq_ops_standalone
git checkout simplify-910b-int8-only

# 完整构建（Pipeline B + Pipeline A）
pip install -e .

# 或只构建 Pipeline B（CANN 自定义算子包）
bash csrc/build_dq_ops.sh ascend910b1

# 查看构建结果
ls dq_ops/_cann_ops_custom/vendors/custom_transformer/
```

## 使用

```python
import torch
import torch_npu
import dq_ops

# 1. 启用自定义算子
dq_ops.enable()

# 2. 准备输入 (FP16 或 BF16)
x = torch.randn(128, 4096, dtype=torch.float16, device='npu')

# 3. 调用算子
y, scale = torch.ops._C_dq_quant.dynamic_quant(x)
print(f"y: {y.shape}, dtype={y.dtype}")          # [128, 4096], torch.int8
print(f"scale: {scale.shape}, dtype={scale.dtype}") # [128], torch.float32

# 4. 带 smooth_scales 的调用
smooth = torch.randn(4096, dtype=torch.float16, device='npu')
y, scale = dq_ops.dynamic_quant(x, smooth_scales=smooth)
```

## 注意事项

1. **仅支持 ascend910b**: 如需其他平台支持，请切回 `master` 分支。
2. **仅支持 INT8 输出**: INT4/FP8 等输出类型已在精简中移除。
3. **命名空间**: TORCH_LIBRARY 注册到 `_C_dq_quant`，与 vllm-ascend 算子不冲突。

## License

Apache 2.0
