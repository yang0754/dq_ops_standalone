# dq_ops — Standalone DynamicQuant Operator

从 ops-nn 项目的 `quant/dynamic_quant/` 中独立抽取的 **DynamicQuant**（动态量化）算子工程。

## 算子简介

**DynamicQuant** 实现 Per-Token 对称动态量化：

```
scale = row_max(abs(x)) / dtypeMax
y = round(x / scale)
```

- 输入: `x [*, K]` (FP16/BF16), 可选 `smooth_scales [K]`
- 输出: `y [*, K]` (INT8), `scale [*]` (FLOAT32)
- 支持平台: A2/A3/A5/310P/Kirin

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
        │   ├── dynamic_quant_def.cpp       # OpDef 注册
        │   ├── dynamic_quant_infershape.cpp # Shape 推导
        │   ├── dynamic_quant_tiling.cpp     # Tiling 策略
        │   ├── dynamic_quant_tiling.h       # Tiling 数据结构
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

## 与 gmm_ops_standalone 的对比

| 维度 | gmm_ops_standalone | dq_ops_standalone |
|------|-------------------|-------------------|
| 算子来源 | vllm-ascend csrc/ | ops-nn quant/ |
| 算子功能 | GMM + SwiGLU + Quant | Per-Token Dynamic Quant |
| TORCH_LIBRARY ns | `_C_gmm_quant` | `_C_dq_quant` |
| 算子复杂度 | 高（Fused 4-op, ~550行核心类） | 中（单功能, ~80行核心类） |
| ACLNN API | GetWorkspaceSize(x, weight, ..., output, scale, offset) | GetWorkspaceSize(x, smooth, y, scale) |
| torch_adpt | 单独的头文件 | 内联在 torch_binding.cpp 中 |
| 外部依赖 | 无 | dynamic_quant_v2 (已stub) |

## 构建与安装

### 前置条件

```bash
pip install torch==2.10.0 torch-npu==2.10.0 pybind11 cmake
```

### 安装

```bash
cd dq_ops_standalone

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

# 2. 准备输入
x = torch.randn(128, 4096, dtype=torch.float16, device='npu')

# 3. 调用算子
# 方式 A: torch.ops
y, scale = torch.ops._C_dq_quant.dynamic_quant(x)
print(f"y: {y.shape}, dtype={y.dtype}")       # [128, 4096], torch.int8
print(f"scale: {scale.shape}, dtype={scale.dtype}")  # [128], torch.float32

# 方式 B: dq_ops 封装 API
y, scale = dq_ops.dynamic_quant(x)

# 4. 带 smooth_scales 的调用
smooth = torch.randn(4096, dtype=torch.float16, device='npu')
y, scale = dq_ops.dynamic_quant(x, smooth_scales=smooth)
```

## 双管线构建架构

```
setup.py
  │
  ├── [1] build_custom_ops
  │     └── bash csrc/build_dq_ops.sh ascend910b1
  │           └── bash csrc/build.sh --pkg --ops="dynamic_quant" --soc="ascend910b"
  │                 └── cmake (csrc/CMakeLists.txt)
  │                       ├── 编译 op_host → libcust_opapi.so
  │                       ├── 编译 op_kernel → .o (arch32/arch35)
  │                       └── 打包 → build/cann-ops-*.run
  │                             └── 安装到 dq_ops/_cann_ops_custom/
  │
  └── [2] build_ext (cmake_build_ext)
        └── cmake (根 CMakeLists.txt)
              └── pybind11_add_module(dq_ops_C)
                    ├── csrc/torch_binding.cpp
                    │     ├── namespace dq_ops::npu_dynamic_quant()
                    │     └── EXEC_NPU_CMD(aclnnDynamicQuant, ...)
                    └── install → dq_ops/dq_ops_C.so
```

## 注意事项

1. **dynamic_quant_v2 依赖**: 原始 ops-nn 项目中此算子依赖 `dynamic_quant_v2`。
   本项目通过 stub 处理此依赖，支持基本 pertoken 对称量化。
   如需 Ascend950 或非对称量化支持，请从 ops-nn 引入完整的 dynamic_quant_v2。

2. **V3/V4 API**: `aclnnDynamicQuantV3`/`aclnnDynamicQuantV4` 仅用于 Ascend950 平台。
   基本 A2/A3 平台使用 `aclnnDynamicQuant` 即可。

3. **命名空间**: TORCH_LIBRARY 注册到 `_C_dq_quant`（而非 `_C_ascend`），
   与 vllm-ascend 的算子不会冲突。

## License

Apache 2.0
