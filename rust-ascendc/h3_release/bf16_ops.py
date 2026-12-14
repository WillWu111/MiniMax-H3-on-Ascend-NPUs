"""Opt-in exact BF16 dispatch for the frozen 910B3 half-124 inference layout."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F


_active = ContextVar("h3_bf16_ops", default=None)
current = _active.get


@lru_cache(maxsize=1)
def load():
    import torch_npu  # Register the device before resolving the C++ dispatcher.

    if "910B3" not in torch.npu.get_device_name():
        raise RuntimeError("The optional BF16 kernels require Ascend 910B3")
    path = Path(__file__).with_name("libh3_bf16.so")
    if not path.is_file():
        raise RuntimeError("Run python -m h3_release.build_engine --npu --bf16 first")
    torch.ops.load_library(str(path))
    return torch.ops.h3_bf16


@contextmanager
def _replace(module, name, value):
    # Leave the original module graph, state dict and hooks registered.
    attrs = vars(module)
    missing = object()
    prior = attrs.get(name, missing)
    try:
        attrs[name] = value
        yield
    finally:
        if prior is missing:
            attrs.pop(name, None)
        else:
            attrs[name] = prior


def _dense(x):
    return x.device.type == "npu" and x.dtype == torch.bfloat16 and x.is_contiguous()


class Operators:
    def __init__(self):
        self.calls = Counter()
        self.ops = load()
        self.tables = {}

    @contextmanager
    def forward(self, stage, blocks):
        # A table can be shared by many layers of one forward, never by
        # different denoising steps or clips. No activations are cached.
        token = _active.set(self)
        try:
            with ExitStack() as stack:
                if stage == "ltx":
                    self._install_ltx(blocks, stack)
                yield
        finally:
            self.tables.clear()
            _active.reset(token)

    def _table(self, pe, h3):
        key = (id(pe[0]), id(pe[1]))
        if key not in self.tables:
            if len(self.tables) >= 2:
                # Self and cross RoPE are the only two long tables. Never
                # accumulate per-layer copies if a caller supplies fresh views.
                self.tables.clear()
            tables = tuple((x.bfloat16() if h3 else x.transpose(1, 2)).contiguous() for x in pe)
            self.tables[key] = (pe, tables)
        return self.tables[key][1]

    def h3_rotary(self, q, k, pe):
        self.calls["h3_rope"] += 1
        return self.ops.rotary(q.contiguous(), k.contiguous(), *self._table(pe, True), True)

    @contextmanager
    def h3_stack(self, blocks, hidden, indices):
        # Only the exact packed layout may use the implicit row map. This
        # check is once per forward, not a synchronization inside every block.
        n = hidden.size(1)
        if not _dense(hidden) or hidden.shape != (1, n, 5376) or not 9738 < n <= 65536:
            raise ValueError("Unsupported H3 half layout for BF16 kernels")
        expected = indices.new_zeros(n)
        expected[:n-9738] = 1
        expected[n-9738:n-9324] = 5
        if not torch.equal(indices, expected):
            raise ValueError("Unexpected H3 text, stereo and video AdaLN indices")

        def swiglu(layer, x):
            self.calls["h3_swiglu"] += 1
            return self.ops.swiglu(layer.proj(x))

        def block_forward(block, hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None):
            shift1, scale1, gate1, shift2, scale2, gate2 = block.adaln_proj(temb)
            self.calls["h3_mod"] += 2
            self.calls["h3_gate"] += 2
            z = self.ops.mod(block.norm1(hidden_states), scale1, shift1, 0)
            attn = block.attn(z, rotary_emb, attention_mask)
            x = self.ops.mod(attn, gate1, hidden_states, 1)
            z = self.ops.mod(block.norm2(x), scale2, shift2, 0)
            return self.ops.mod(block.ff(z), gate2, x, 1)

        with ExitStack() as stack:
            for block in blocks:
                activation = block.ff.net[0]
                if type(block).__name__ != "MiniMaxH3TransformerBlock" or type(activation).__name__ != "SwiGLU":
                    raise ValueError("Unexpected MiniMax-H3 block or FFN")
                stack.enter_context(_replace(activation, "forward", MethodType(swiglu, activation)))
                stack.enter_context(_replace(block, "forward", MethodType(block_forward, block)))
            yield

    @staticmethod
    def _video(x, table):
        return (_dense(x) and x.shape == (1, 16128, 4096) and table.dtype == x.dtype
                and table.shape in ((1, 1, 4096), x.shape) and table.stride(-1) == 1
                and (table.size(1) == 1 or (4096 <= table.stride(1) <= 65535 and table.stride(1) % 16 == 0)))

    def _install_ltx(self, blocks, stack):
        from ltx_core.model.transformer.ops import PytorchAdaZeroFunction, PytorchPostSAFunction, PytorchPreAttention
        from ltx_core.model.transformer.rope import apply_rotary_emb, LTXRopeType

        ada, post = PytorchAdaZeroFunction(), PytorchPostSAFunction()
        fallback = PytorchPreAttention()

        def modulate(x, eps, scale, shift):
            if self._video(x, scale) and shift.shape == scale.shape and shift.stride() == scale.stride():
                self.calls["ltx_mod"] += 1
                return self.ops.mod(F.rms_norm(x, (x.size(-1),), eps=eps), scale, shift, 2)
            return ada(x, eps, scale, shift)

        def residual(x, y, norm_weights, eps, gate):
            if self._video(x, gate) and _dense(y) and y.shape == x.shape:
                self.calls["ltx_gate"] += 1
                out = self.ops.mod(y, gate, x, 3)
                return out, F.rms_norm(out, (out.size(-1),), norm_weights, eps)
            return post(x, y, norm_weights, eps, gate)

        def preattention(q, k, attn_module, mask, pe, k_pe):
            if (pe is None or attn_module.rope_type != LTXRopeType.SPLIT or attn_module.heads != 32
                    or q.dtype != torch.bfloat16 or k.dtype != q.dtype or max(q.size(1), k.size(1)) != 16128
                    or any(t.dtype != q.dtype for t in (*pe, *(k_pe or ())))):
                return fallback(q, k, attn_module, mask, pe, k_pe)
            q, k = attn_module.q_norm(q), attn_module.k_norm(k)
            if k_pe is None and q.shape == k.shape:
                self.calls["ltx_qk_rope"] += 1
                return self.ops.rotary(q.contiguous(), k.contiguous(), *self._table(pe, False), False)

            def rotate(x, freq):
                if x.size(1) != 16128:
                    return apply_rotary_emb(x, freq, attn_module.rope_type)
                self.calls["ltx_cross_rope"] += 1
                return self.ops.rotary(x.contiguous(), None, *self._table(freq, False), False)[0]

            return rotate(q, pe), rotate(k, pe if k_pe is None else k_pe)

        for block in blocks:
            if type(block.ada_zero_function) is PytorchAdaZeroFunction:
                stack.enter_context(_replace(block, "ada_zero_function", modulate))
            if type(block.post_sa_function) is PytorchPostSAFunction:
                stack.enter_context(_replace(block, "post_sa_function", residual))
            for attn in (block.attn1, block.audio_to_video_attn, block.video_to_audio_attn):
                if type(attn.preattention_function) is PytorchPreAttention:
                    stack.enter_context(_replace(attn, "preattention_function", preattention))

    def distilled(self, base, delta):
        if (_dense(base) and _dense(delta) and base.ndim == 3 and base.shape[:2] == (1, 16128)
                and base.size(2) in (2048, 4096, 16384) and base.shape == delta.shape):
            self.calls["ltx_lora_add"] += 1
            return self.ops.mod(delta, None, base, 4)
        return base + 0.8 * delta
