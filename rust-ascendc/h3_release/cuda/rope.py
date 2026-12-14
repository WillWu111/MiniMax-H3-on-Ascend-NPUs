"""Opt-in fused Q/K rotation; a None result requests the normal Diffusers path."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import warnings

_unsupported = set()


@lru_cache(maxsize=4)
def _load(path):
    try:
        op = ctypes.CDLL(str(Path(path).expanduser().resolve(strict=True))).h3_rope_pair_bf16_v1
    except (OSError, AttributeError) as exc:
        warnings.warn(f"H3 CUDA RoPE unavailable, using Diffusers: {exc}", RuntimeWarning)
        return None
    op.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    op.restype = ctypes.c_int
    return op


def try_rope_pair(q, k, cos, sin):
    path = os.environ.get("H3_CUDA_OPS_LIBRARY")
    if not path or not q.is_cuda:
        return None
    import torch

    inputs = (q, k, cos, sin)
    if (torch.version.hip is not None or q.ndim != 4 or q.shape != k.shape or
            cos.ndim != 2 or cos.shape != sin.shape or q.shape[1] != cos.shape[0] or
            q.dtype != torch.bfloat16 or k.dtype != q.dtype or
            cos.dtype != torch.float32 or sin.dtype != cos.dtype or
            not 0 < q.numel() <= 2**31 - 1 or q.shape[-1] % 2 or
            not 0 < cos.shape[-1] <= q.shape[-1] or cos.shape[-1] % 2 or
            any(t.device != q.device or not t.is_contiguous() or t.is_neg() for t in inputs) or
            (torch.is_grad_enabled() and any(t.requires_grad for t in inputs))):
        return None
    key = (path, q.device)
    if key in _unsupported:
        return None
    op = _load(path)
    if op is None:
        return None
    with torch.cuda.device(q.device):
        stream = torch.cuda.current_stream(q.device)
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        code = op(*(t.data_ptr() for t in (*inputs, qo, ko)), q.numel(), *q.shape[1:],
                  cos.shape[-1], stream.cuda_stream)
        if code == -1:
            _unsupported.add(key)
            warnings.warn("No compatible H3 CUDA RoPE kernel, using Diffusers", RuntimeWarning)
            return None
        if code:
            raise RuntimeError(f"H3 CUDA RoPE launch failed: CUDA error {code}")
        for tensor in inputs:
            tensor.record_stream(stream)
        return qo, ko
