"""
dq_ops — Standalone DynamicQuant operator for Ascend NPU.

DynamicQuant performs per-token symmetric dynamic quantization:
    scale = row_max(abs(x)) / dtypeMax
    y = round(x / scale)

Usage:
    import torch
    import torch_npu
    import dq_ops

    # Enable custom ops
    dq_ops.enable()

    # Quantize a tensor
    x = torch.randn(128, 4096, dtype=torch.float16, device='npu')
    y, scale = torch.ops._C_dq_quant.dynamic_quant(x)
    # y: INT8 tensor [128, 4096], scale: float tensor [128]
"""

import os
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

_CUSTOM_OP_ENABLED: Optional[bool] = None

COMPILE_CUSTOM_KERNELS = os.environ.get("COMPILE_CUSTOM_KERNELS", "1") != "0"


def _prepend_env_path(env_name: str, path: str) -> None:
    current = os.environ.get(env_name, "")
    entries = [e for e in current.split(":") if e]
    if path not in entries:
        entries.insert(0, path)
        os.environ[env_name] = ":".join(entries)


def bootstrap_custom_op_env(include_vendor_lib: bool = False) -> None:
    """
    Set ASCEND_CUSTOM_OPP_PATH to point to the installed CANN custom op package.
    """
    vendor_path = os.path.join(
        os.path.dirname(__file__),
        "_cann_ops_custom", "vendors", "custom_transformer"
    )
    if not os.path.exists(vendor_path):
        logger.debug("_cann_ops_custom not found at %s", vendor_path)
        return
    _prepend_env_path("ASCEND_CUSTOM_OPP_PATH", vendor_path)
    if include_vendor_lib:
        vendor_lib = os.path.join(vendor_path, "op_api", "lib")
        if os.path.exists(vendor_lib):
            _prepend_env_path("LD_LIBRARY_PATH", vendor_lib)


def enable() -> bool:
    """
    Enable custom DynamicQuant operator.

    Returns:
        True if successfully enabled, False otherwise.
    """
    global _CUSTOM_OP_ENABLED
    if _CUSTOM_OP_ENABLED is not None:
        return _CUSTOM_OP_ENABLED

    if not COMPILE_CUSTOM_KERNELS:
        logger.info("COMPILE_CUSTOM_KERNELS=0, skipping")
        _CUSTOM_OP_ENABLED = False
        return False

    try:
        import torch
        if not torch.compiler.is_compiling():
            bootstrap_custom_op_env()

        import dq_ops.dq_ops_C  # type: ignore  # noqa: F401
        _CUSTOM_OP_ENABLED = True
        logger.info("dq_ops custom operators enabled successfully")
    except ImportError as e:
        _CUSTOM_OP_ENABLED = False
        logger.warning(
            "Failed to enable dq_ops: %s. "
            "Run 'pip install -e .' to build, or set COMPILE_CUSTOM_KERNELS=0.",
            e,
        )
    return _CUSTOM_OP_ENABLED


# ---- Convenience API ----

def dynamic_quant(
    x: "torch.Tensor",
    smooth_scales: "torch.Tensor | None" = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Per-token symmetric dynamic quantization.

    Args:
        x: Input tensor of shape [*, K], dtype FP16 or BF16
        smooth_scales: Optional per-channel smooth scale of shape [K]

    Returns:
        y: Quantized output of shape [*, K], dtype INT8
        scale: Scale factors of shape [*], dtype FLOAT32
    """
    enable()
    import torch
    return torch.ops._C_dq_quant.dynamic_quant(x, smooth_scales)
