# dq_ops — Standalone DynamicQuant Operator (ascend910b, INT8 only)

从 ops-nn 项目的 `quant/dynamic_quant/` 中独立抽取的 **DynamicQuant**（动态量化）算子工程，**已彻底精简为仅保留 ascend910b 平台 + FP16/BF16 → INT8 量化**。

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

## 分支说明

| 分支 | 说明 |
|------|------|
| `master` | 完整多平台多 dtype 版本 (6 平台, INT4/INT8/FP8) |
| `simplify-910b-int8-only` | 精简 config + def: 仅 910b, FP16/BF16→INT8 |
| `strip-non-910b-int8` | ★ 进一步剥离源码: 删除所有非 910b 内核/tiling/API 代码 |

## 精简变更（strip-non-910b-int8 vs simplify-910b-int8-only）

| 维度 | simplify-910b-int8-only | strip-non-910b-int8 |
|------|------------------------|---------------------|
| 删除文件数 | 6 个 config JSON | **27+ 个**内核/tiling/API 文件 |
| op_kernel 行数 | 111 行 | 75 行 (-32%) |
| tiling.cpp 行数 | 797 行 | ~680 行 (-15%) |
| ACLNN API 行数 | 580 行 | ~420 行 (-28%) |
| 内核变体 | DynamicQuant + DbOpt + MoE ×2 | DynamicQuant + DbOpt (移除 MoE) |
| 移除的代码 | 6 平台 config | 310P 内核, Ascend950 arch35 regbase, MoE, V2/V3/V4 API, INT4 路径, Regbase 调度, DynamicQuantV2 OPTILING |

## 目录结构

```
dq_ops_standalone/
├── README.md
├── setup.py / CMakeLists.txt / pyproject.toml
├── dq_ops/                   # Python 包
│   ├── __init__.py           # enable() + API
│   ├── utils.py
│   └── _cann_ops_custom/     # Pipeline B 安装目录
└── csrc/
    ├── CMakeLists.txt        # Pipeline B
    ├── build.sh / build_dq_ops.sh
    ├── cmake/ / common/      # 构建框架 + 共享基础设施
    ├── torch_binding.cpp     # TORCH_LIBRARY 注册
    ├── torch_binding_meta.cpp
    └── dynamic_quant/        # ★ 算子源码
        ├── op_host/
        │   ├── config/ascend910b/
        │   │   └── dynamic_quant_binary.json  # 2 条目 (fp16/bf16 → int8)
        │   ├── dynamic_quant_def.cpp           # OpDef (57 行)
        │   ├── dynamic_quant_infershape.cpp
        │   ├── dynamic_quant_tiling.cpp        # Tiling (~680 行, 仅 910b)
        │   ├── dynamic_quant_tiling.h
        │   └── op_api/
        │       ├── aclnn_dynamic_quant.cpp     # ACLNN (~420 行, 仅对称 pertoken)
        │       ├── aclnn_dynamic_quant.h
        │       ├── dynamic_quant.cpp           # L0 API
        │       └── dynamic_quant.h
        └── op_kernel/
            ├── dynamic_quant.cpp               # 内核入口 (75 行, 移除 310P+MoE)
            ├── dynamic_quant.h
            ├── dynamic_quant_single_row.h
            ├── dynamic_quant_multi_row.h
            ├── dynamic_quant_db.h
            ├── dynamic_quant_large_shape_opt.h
            └── dynamic_quant_base.h
```

## 构建与安装

```bash
cd dq_ops_standalone
git checkout strip-non-910b-int8

pip install torch==2.10.0 torch-npu==2.10.0 pybind11 cmake
pip install -e .
```

## 使用

```python
import torch, torch_npu, dq_ops

d1_ops.enable()
x = torch.randn(128, 4096, dtype=torch.float16, device='npu')
y, scale = torch.ops._C_dq_quant.dynamic_quant(x)
# y: [128, 4096] INT8, scale: [128] FLOAT32
```

## License

Apache 2.0
