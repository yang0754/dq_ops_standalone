"""
Utility functions for dq_ops package.
"""

import os
import logging

logger = logging.getLogger(__name__)


def get_soc_version() -> str:
    return os.environ.get("SOC_VERSION", "ascend910b1")


def get_ascend_device_type() -> str:
    soc = get_soc_version()
    if "950" in soc:
        return "A5"
    elif "310" in soc:
        return "_310P"
    elif "910b" in soc:
        return "A2"
    elif "910_93" in soc or "910c" in soc:
        return "A3"
    return "unknown"
