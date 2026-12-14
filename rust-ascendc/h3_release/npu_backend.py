"""Ascend-specific H3 inference acceleration entry points."""

from .npu.attention import install_vsa
from .npu.placement import prepare_h3

__all__ = ["install_vsa", "prepare_h3"]
