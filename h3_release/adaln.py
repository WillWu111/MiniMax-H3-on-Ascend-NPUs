"""Request-local AdaLN projection tables for the fixed H3 schedules."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call


class _CachedProjection(nn.Module):
    def __init__(self, outputs, active_step, *, dtype_hint=None):
        super().__init__()
        # Keep the small tables on the inference device when the block streams
        # between CPU and accelerator. Module.to() only moves parameters/buffers.
        self.outputs = outputs
        self.active_step = active_step
        self.hits = 0
        if dtype_hint is not None:
            # Diffusers asks the final linear for its floating-point dtype.
            self.register_buffer("_dtype_hint", torch.empty(0, dtype=dtype_hint), persistent=False)

    def forward(self, _embedding):
        index = self.active_step[0]
        if index is None:
            raise RuntimeError("Select the H3 AdaLN timestep before forwarding")
        self.hits += 1
        return self.outputs[index]


def _cpu_timestep(value):
    if value.ndim != 1 or value.dtype != torch.float32:
        raise ValueError("H3 AdaLN needs the ordered FP32 packed timestep rows")
    return value.detach().cpu()


def _run_on_device(module, device, inputs):
    state = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    state = {name: value.detach().to(device) for name, value in state.items()}
    return tuple(functional_call(module, state, (value,)) for value in inputs)


class AdaLNCache:
    @torch.no_grad()
    def __init__(self, model, device, timesteps, *, rounded_block_inputs=False):
        if next(model.time_embedder.parameters()).dtype != torch.float32:
            raise ValueError("H3 AdaLN precompute expects the original FP32 time embedder")
        self._active_step = [None]
        self._timesteps = tuple(_cpu_timestep(value).clone() for value in timesteps)
        projected = _run_on_device(model.time_proj, device, [value.to(device) for value in self._timesteps])
        embeddings = _run_on_device(model.time_embedder, device, [value.float() for value in projected])

        # Only distributed Ascend casts the block arguments to BF16. Give the
        # native AdaLN module that same input dtype and let it apply its own SiLU.
        block_embeddings = tuple(value.bfloat16() for value in embeddings) if rounded_block_inputs else embeddings
        blocks = model.transformer_blocks
        projections = []
        for block in blocks:
            original = block.adaln_proj
            if original.linear.weight.dtype != torch.bfloat16:
                raise ValueError("H3 block AdaLN projection requires the original BF16 weights")
            outputs = _run_on_device(original, device, block_embeddings)
            projections.append(_CachedProjection(outputs, self._active_step))

        final = model.norm_out.linear
        dtype = final.weight.dtype
        outputs = _run_on_device(final, device, [F.silu(value).to(dtype) for value in embeddings])
        final_projection = _CachedProjection(outputs, self._active_step, dtype_hint=dtype)
        for block, projection in zip(blocks, projections, strict=True):
            block.adaln_proj = projection
        model.norm_out.linear = final_projection
        self._projections = (*projections, final_projection)

    @property
    def projection_count(self):
        return len(self._projections)

    @contextmanager
    def step(self, index, timestep):
        if self._active_step[0] is not None:
            raise RuntimeError("Finish the active H3 AdaLN step before starting another")
        if not 0 <= index < len(self._timesteps):
            raise ValueError(f"H3 timestep index is outside the prepared schedule: {index}")
        if not torch.equal(_cpu_timestep(timestep), self._timesteps[index]):
            raise ValueError(f"Packed timestep values differ from the AdaLN cache at step {index + 1}")
        expected = tuple(projection.hits + 1 for projection in self._projections)
        self._active_step[0] = index
        try:
            yield
            if tuple(projection.hits for projection in self._projections) != expected:
                raise RuntimeError("Each frozen H3 AdaLN projection must be used exactly once")
        finally:
            self._active_step[0] = None
