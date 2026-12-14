"""Native LTX 2.5 on Ascend using SOL R5 and the video-only TP/SP route."""

import importlib.util
from pathlib import Path
import sys

import torch

from .bf16_ops import current
from .ltx_parallel import exchange_video_heads, install_video_sp
from .profiles import SOL_TAUS, SUPPORTED_DEVICE_COUNTS
from .runtime import offload_transformer_blocks


VIDEO_HEADS = 32


class DistilledLinear(torch.nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        if a.shape[1] != base.in_features or b.shape != (base.out_features, a.shape[0]):
            raise ValueError("LTX distilled LoRA shape differs from the base projection")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.register_buffer("a", a.to(torch.bfloat16))
        self.register_buffer("b", b.to(torch.bfloat16))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, inputs):
        base = self.base(inputs)
        delta = torch.nn.functional.linear(torch.nn.functional.linear(inputs, self.a), self.b)
        ops = current()
        return ops.distilled(base, delta) if ops is not None else base + 0.8 * delta


def load_distilled(core, path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        names = sorted(key.removesuffix(".lora_A.weight") for key in keys if key.endswith(".lora_A.weight"))
        if len(names) != 1660 or keys != {f"{name}.lora_{side}.weight" for name in names for side in ("A", "B")}:
            raise ValueError("Expected the 1,660 pairs in the original LTX 2.5 distilled adapter")
        for source in names:
            parent_name, _, leaf = source.removeprefix("diffusion_model.").rpartition(".")
            parent = core.get_submodule(parent_name) if parent_name else core
            setattr(parent, leaf, DistilledLinear(getattr(parent, leaf), weights.get_tensor(f"{source}.lora_A.weight"),
                                                  weights.get_tensor(f"{source}.lora_B.weight")))


def dense_attention(q, k, v, heads, mask=None):
    import torch_npu

    b, s, width = q.shape
    dim = width // heads
    packed = [x.reshape(b, -1, heads, dim).transpose(1, 2).contiguous() for x in (q, k, v)]
    discard = None
    if mask is not None:
        discard = ~mask if mask.dtype == torch.bool else (mask < -1e3)
        if mask.dtype != torch.bool and not bool(((mask == 0) | discard).all()):
            raise ValueError("Native Ascend attention only supports binary padding masks")
        if discard.ndim == 2:
            discard = discard[:, None, None, :]
        elif discard.ndim == 3:
            discard = discard[:, None, :, :]
        discard = discard.contiguous()
    out = torch_npu.npu_fusion_attention(*packed, heads, input_layout="BNSD", scale=dim ** -0.5,
                                        keep_prob=1.0, atten_mask=discard, sparse_mode=0)[0]
    return out.transpose(1, 2).reshape(b, s, width)


def load_sol(root):
    directory = Path(root).resolve() / "python"
    runtime_path = directory / "runtime.py"
    module_name = "_h3_release_sol_r5_runtime"
    helpers = ("runtime_r4", "backend_r5", "preprocess_head")
    for name in helpers:
        if name in sys.modules:
            source = getattr(sys.modules[name], "__file__", None)
            if source is None or Path(source).resolve() != directory / f"{name}.py":
                raise ImportError(f"The SOL runtime name {name} is already bound to {source}")
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(module_name, runtime_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load SOL R5 from {runtime_path}")
        backend = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = backend
        spec.loader.exec_module(backend)
    finally:
        sys.path.remove(str(directory))
    return backend


class SolCalls:
    def __init__(self, core, backend, world):
        self.backend, self.world = backend, world
        self.local_heads = VIDEO_HEADS // world
        self.reset()
        for index, block in enumerate(core.transformer_blocks):
            if index == 0 and world == 1:
                continue
            fn = self.attention(index)
            block.attn1.attention_function = fn
            block.attn1.masked_attention_function = fn

    def reset(self):
        self.step, self.tau = -1, None
        self.calls = [[0] * 48 for _ in SOL_TAUS]

    def set_step(self, index, tau):
        if index != self.step + 1 or tau != SOL_TAUS[index]:
            raise ValueError("Unexpected SOL parameter schedule")
        self.step, self.tau = index, tau

    def attention(self, layer):
        def run(q, k, v, heads, mask=None):
            if self.tau is None or heads != VIDEO_HEADS or q.shape != k.shape or q.shape != v.shape:
                raise ValueError("Unexpected LTX video self-attention inputs")
            if mask is not None and not bool(mask.all() if mask.dtype == torch.bool else (mask == 0).all()):
                raise ValueError("SOL requires unmasked video self-attention")
            self.calls[self.step][layer] += 1
            if self.world == 1:
                items = [x.reshape(1, -1, heads, 128).contiguous() for x in (q, k, v)]
                return self.run_kernel(layer, *items).reshape_as(q)
            return exchange_video_heads(q, k, v, heads, lambda *items: self.run_kernel(layer, *items))

        return run

    def run_kernel(self, layer, q, k, v):
        tokens, heads = q.shape[1:3]
        if tokens not in (16128, 44352) or heads != self.local_heads or q.dtype != torch.bfloat16:
            raise ValueError(f"Unsupported SOL R5 kernel input {tuple(q.shape)} {q.dtype}")
        if layer == 0:
            return dense_attention(*(x.flatten(2) for x in (q, k, v)), heads).reshape_as(q)
        if self.world == 1:
            route = self.backend._CONFIG.get(str(tokens), {}).get(str(self.tau))
            if route is None:
                raise ValueError(f"SOL R5 package has no route for {tokens} tokens / tau={self.tau}")
            return self.backend.sol_attention(q, k, v, tau=self.tau)
        if tokens == 16128 and self.tau == 1.5:
            return self.backend.sol_attention(q, k, v, tau=self.tau, backend="r4")
        kernel = getattr(self.backend, "_r5", None)
        if kernel is None:
            raise ImportError("The SOL R5 runtime needs its local-head _r5 backend")
        return kernel(q, k, v, tau=self.tau, kernel="nzcent")

    def verify(self):
        expected = [int(self.world > 1)] + [1] * 47
        if self.calls != [expected] * 3:
            raise RuntimeError(f"Expected 47 SOL calls on every step, got {self.calls}")
        return {"backend": "ascend-sol-r5", "world_size": self.world, "video_heads_per_rank": self.local_heads,
                "video_parallel": "tp-sp" if self.world > 1 else "none",
                "per_step_sol_calls": [sum(row[1:]) for row in self.calls]}


def build_ltx(transformer_path, lora_path, device, world_size, sol_root, *, engine=None):
    import torch.distributed as dist

    if device.type != "npu" or world_size not in SUPPORTED_DEVICE_COUNTS:
        raise ValueError("Ascend LTX supports one, two, four or eight NPU ranks")
    if world_size > 1 and (not dist.is_initialized() or dist.get_world_size() != world_size
                           or dist.get_backend() != "hccl"):
        raise RuntimeError("Initialize HCCL with the requested world size before loading LTX")

    from ltx_core.model.transformer import X0Model
    from ltx_core.model.transformer.attention import Attention
    from ltx_trainer.model_loader import load_transformer

    core = load_transformer(Path(transformer_path), "cpu", torch.bfloat16).requires_grad_(False)
    if len(core.transformer_blocks) != 48:
        raise ValueError("Expected the 48-block LTX 2.5 transformer")
    load_distilled(core, lora_path)
    core.eval().requires_grad_(False)
    core.set_gradient_checkpointing(False)
    core._init_preprocessors(max(core.positional_embedding_max_pos[0], core.audio_positional_embedding_max_pos[0]))
    for module in core.modules():
        if isinstance(module, Attention):
            module.attention_function = dense_attention
            module.masked_attention_function = dense_attention
    calls = SolCalls(core, load_sol(sol_root), world_size)
    if world_size == 1:
        offload_transformer_blocks(core, device, engine=engine)
    else:
        install_video_sp(core)
        core.to(device)
    return X0Model(core), calls
