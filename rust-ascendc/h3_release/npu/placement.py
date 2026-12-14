"""H3 NPU residency, native INT8 matmuls, and fixed-schedule AdaLN."""

from dataclasses import dataclass, field

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
from torch.utils._pytree import tree_map

from ..profiles import SUPPORTED_DEVICE_COUNTS


_W8A8_PATHS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")


class _W8A8Linear(nn.Module):
    """Channel-wise INT8 weights and dynamic per-token activation scaling."""

    def __init__(self, linear, device, npu):
        super().__init__()
        self.compute_dtype = linear.weight.dtype
        self.out_features = linear.out_features
        weights, scale = npu.npu_dynamic_quant(linear.weight.detach().to(device))
        if weights.dtype != torch.int8 or scale.dtype != torch.float32 or scale.numel() != self.out_features:
            raise RuntimeError("Native weight quantization produced unexpected weights or per-channel scales")
        self.weight = nn.Parameter(weights.t().contiguous().cpu(), requires_grad=False)
        self.register_buffer("weight_scale", scale.cpu())
        self.register_parameter("bias", linear.bias)
        self._npu = npu

    def forward(self, value):
        value = value.to(self.compute_dtype)
        shape = value.shape
        activations, scale = self._npu.npu_dynamic_quant(value.reshape(-1, shape[-1]))
        out = self._npu.npu_quant_matmul(
            activations, self.weight, self.weight_scale, bias=self.bias,
            pertoken_scale=scale, output_dtype=self.compute_dtype,
        )
        return out.reshape(*shape[:-1], self.out_features)


class _StudentW8A8Linear(nn.Module):
    """Quantize a frozen student base while retaining its learned LoRA delta."""

    def __init__(self, source, device, npu):
        super().__init__()
        self.base = _W8A8Linear(source.base, device, npu)
        self.lora_A = source.lora_A
        self.lora_B = source.lora_B
        self.cast_input = source.cast_input
        self.scale = source.scale

    def forward(self, value):
        if self.cast_input:
            value = value.to(self.base.compute_dtype)
        down = F.linear(value, self.lora_A.to(value.dtype))
        delta = F.linear(down, self.lora_B.to(value.dtype))
        return self.base(value) + delta * self.scale


def _quantize(model, device, npu):
    from ..stage1_weights import StudentLinear

    candidates = []
    for family in ("transformer_blocks", "token_refiner.refiner_blocks"):
        for index, block in enumerate(model.get_submodule(family)):
            for suffix in _W8A8_PATHS:
                module = block.get_submodule(suffix)
                student = isinstance(module, StudentLinear)
                linear = module.base if student else module
                path = f"{family}.{index}.{suffix}"
                if (not isinstance(linear, nn.Linear) or linear.weight.dtype != torch.bfloat16
                        or linear.weight.device.type != "cpu" or linear.out_features > 65535):
                    raise ValueError(f"{path} must be a compatible BF16 CPU linear for H3 W8A8")
                candidates.append((path, _StudentW8A8Linear if student else _W8A8Linear))
    for path, replacement in candidates:
        model.set_submodule(path, replacement(model.get_submodule(path), device, npu))
    return len(candidates), sum(replacement is _StudentW8A8Linear for _, replacement in candidates)


class _CachedProjection(nn.Module):
    def __init__(self, outputs, clock, *, dtype_hint=None):
        super().__init__()
        self.outputs = outputs
        self.clock = clock
        self.hits = 0
        if dtype_hint is not None:
            self.register_buffer("_dtype_hint", torch.empty(0, dtype=dtype_hint), persistent=False)

    def forward(self, _embedding):
        index = self.clock[0]
        if index is None:
            raise RuntimeError("Select the AdaLN timestep with H3Placement.begin_step before forwarding")
        self.hits += 1
        return self.outputs[index]


def _cpu_timestep(inputs):
    value = inputs["timestep"]
    if value.ndim != 1 or value.dtype != torch.float32:
        raise ValueError("H3 AdaLN needs the ordered FP32 packed timestep rows")
    return value.detach().cpu()


def _run_on_device(module, device, args_by_step):
    values = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    values = {name: value.detach().to(device) for name, value in values.items()}
    return tuple(functional_call(module, values, (args,)) for args in args_by_step)


def _cache_adaln(model, device, timesteps, clock, *, rounded_block_inputs):
    if next(model.time_embedder.parameters()).dtype != torch.float32:
        raise ValueError("H3 AdaLN precompute expects the original FP32 time embedder")
    projected = _run_on_device(model.time_proj, device, [time.to(device) for time in timesteps])
    embeddings = _run_on_device(model.time_embedder, device, [value.float() for value in projected])
    # The distributed block boundary rounds the timestep argument to BF16.
    # Single-rank inference keeps the native FP32 timestep argument.
    block_embeddings = (
        tuple(embedding.to(torch.bfloat16).float() for embedding in embeddings)
        if rounded_block_inputs else embeddings
    )
    projections = []
    for block in model.transformer_blocks:
        original = block.adaln_proj
        if original.linear.weight.dtype != torch.bfloat16:
            raise ValueError("H3 block AdaLN projection requires the original BF16 weights")
        outputs = _run_on_device(original, device, block_embeddings)
        block.adaln_proj = _CachedProjection(outputs, clock)
        projections.append(block.adaln_proj)
    final = model.norm_out.linear
    dtype = final.weight.dtype
    outputs = _run_on_device(final, device, [F.silu(embedding).to(dtype) for embedding in embeddings])
    model.norm_out.linear = _CachedProjection(outputs, clock, dtype_hint=dtype)
    return (*projections, model.norm_out.linear)


def _cast_block_inputs(block):
    forward = block.forward

    def cast(value):
        if torch.is_tensor(value) and value.is_floating_point():
            return value.to(torch.bfloat16)
        return value

    def wrapped(*args, **kwargs):
        return forward(*tree_map(cast, args), **tree_map(cast, kwargs))

    block.forward = wrapped


def _install_block_offload(model, device, engine=None):
    # Move complete input/output modules while leaving every DiT block on CPU.
    blocks = model.transformer_blocks
    model.transformer_blocks = nn.ModuleList()
    try:
        model.to(device)
    finally:
        model.transformer_blocks = blocks

    def enter(module, _args):
        module.to(device)

    def exit(module, _args, _output):
        module.to("cpu")

    def bounded_ffn(forward):
        def wrapped(value):
            if value.size(-2) <= 2048:
                return forward(value)
            return torch.cat([forward(rows) for rows in value.split(2048, dim=-2)], dim=-2)

        return wrapped

    for block in blocks:
        block.ff.forward = bounded_ffn(block.ff.forward)
    if engine and engine.place_blocks(blocks, device):
        return
    for block in blocks:
        block.register_forward_pre_hook(enter)
        block.register_forward_hook(exit, always_call=True)


@dataclass
class H3Placement:
    model: nn.Module
    device: torch.device
    world_size: int
    timesteps: tuple
    projections: tuple
    clock: list
    quantized_linears: int
    quantized_student_bases: int
    resident: bool
    completed_steps: int = 0
    _cache_hits: tuple = field(default=(), init=False)
    _vsa_counts: tuple = field(default=(), init=False)
    _active_attention: object = field(default=None, init=False)

    def synchronize(self):
        """Wait for all work submitted on this rank's device."""
        torch.npu.synchronize(self.device)

    def evidence(self):
        precision = "w8a8" if self.quantized_linears else "bf16"
        return {
            "placement": f"resident_{precision}" if self.resident else f"{precision}_block_offload",
            "quantize": bool(self.quantized_linears),
            "precompute_adaln": bool(self.projections),
            "w8a8_projections": self.quantized_linears,
            "w8a8_bases_with_live_student": self.quantized_student_bases,
            "adaln_cached_projections": len(self.projections),
            "steps_completed": self.completed_steps,
        }

    def begin_step(self, index, inputs):
        if self.clock[0] is not None:
            raise RuntimeError("Finish the active H3 step before starting another")
        if not 0 <= index < len(self.timesteps):
            raise ValueError(f"H3 timestep index is outside the prepared schedule: {index}")
        if self.projections and not torch.equal(_cpu_timestep(inputs), self.timesteps[index]):
            raise ValueError(f"Packed timestep values differ from the AdaLN cache at step {index + 1}")
        self._active_attention = getattr(self.model, "_h3_release_vsa", None)
        if self._active_attention is not None:
            self._vsa_counts = self._active_attention.snapshot()
        self._cache_hits = tuple(projection.hits for projection in self.projections)
        self.clock[0] = index

    def end_step(self, success=True):
        if self.clock[0] is None:
            raise RuntimeError("No H3 step is active")
        self.clock[0] = None
        if success:
            new_hits = tuple(projection.hits for projection in self.projections)
            if new_hits != tuple(count + 1 for count in self._cache_hits):
                raise RuntimeError("Each frozen H3 AdaLN projection must be used exactly once")
            if self._active_attention is not None:
                self._active_attention.verify_forward(self._vsa_counts)
            self.completed_steps += 1

    @torch.no_grad()
    def forward_step(self, index, inputs):
        """Run one model forward with the prepared precision and placement."""
        self.begin_step(index, inputs)
        try:
            output = self.model(**inputs)
        except BaseException:
            self.end_step(success=False)
            raise
        self.end_step()
        return output


@torch.no_grad()
def prepare_h3(model, device, step_inputs, world_size, *, quantize=None, precompute_adaln=None, engine=None,
               resident_bf16=False):
    """Prepare the H3 rank with independently selectable quantization and AdaLN caching."""
    import torch_npu

    device = torch.device(device)
    if device.type != "npu" or world_size not in SUPPORTED_DEVICE_COUNTS:
        raise ValueError("H3 NPU placement supports 1, 2, 4 or 8 NPU ranks")
    distributed = world_size > 1
    quantize = distributed if quantize is None else quantize
    precompute_adaln = distributed if precompute_adaln is None else precompute_adaln
    if resident_bf16 and (quantize or not precompute_adaln):
        raise ValueError("BF16 residency requires AdaLN precompute and no quantization")
    if device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    if getattr(model, "_h3_release_placement", None) is not None:
        raise RuntimeError("H3 placement has already been prepared")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Prepare H3 on the fully materialized CPU model")
    blocks = model.transformer_blocks
    if len(blocks) not in (40, 50):
        raise ValueError("Expected a 40-block or 50-block FastH3 model")
    if distributed and (len(blocks) != 50 or len(model.token_refiner.refiner_blocks) != 2):
        raise ValueError("Distributed H3 expects the 50-block model with two refiners")

    timesteps = tuple(_cpu_timestep(inputs).clone() for inputs in step_inputs)
    steps = 2 if len(blocks) == 40 else 4
    if len(timesteps) != steps:
        raise ValueError(f"Prepare H3 for all {steps} Stage 1 sampler timestep inputs")

    model.eval().requires_grad_(False)
    clock = [None]
    projections = ()
    quantized_linears = 0
    quantized_student_bases = 0
    if distributed:
        for block in blocks:
            _cast_block_inputs(block)
    if quantize:
        quantized_linears, quantized_student_bases = _quantize(model, device, torch_npu)
    if precompute_adaln:
        projections = _cache_adaln(model, device, timesteps, clock, rounded_block_inputs=distributed)
    # Each VSA forward casts the frozen gate to BF16. Cache this same cast once.
    if resident_bf16:
        for block in blocks:
            block.attn.to_gate_compress.to(dtype=torch.bfloat16)
    resident = resident_bf16 or (distributed and quantize)
    if resident:
        model.to(device)
        if any(parameter.device != device for parameter in model.parameters()):
            raise RuntimeError("The H3 model must be resident on each rank's device")
    else:
        _install_block_offload(model, device, engine)
    state = H3Placement(model, device, world_size, timesteps, projections, clock,
                        quantized_linears, quantized_student_bases, resident)
    state.synchronize()
    model._h3_release_placement = state
    return state
