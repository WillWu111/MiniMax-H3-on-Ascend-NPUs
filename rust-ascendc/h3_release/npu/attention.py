"""FastH3 VSA and BF16 Ulysses transport for packed H3 rows."""

from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import sys
from threading import RLock

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..bf16_ops import current
from ..profiles import SUPPORTED_DEVICE_COUNTS


HEADS = 56
HEAD_DIM = 128
_HALF_GRIDS = {124: (37, 12, 21), 345: (102, 12, 21)}
_KERNEL_SETTINGS = RLock()


def _load_v3(package_root):
    root = package_root or os.getenv("H3_VSA_V3_PACKAGE")
    python_dir = None
    if root:
        root = Path(root).expanduser().resolve()
        python_dir = root / "python" if (root / "python").is_dir() else root
        if not (python_dir / "vsa_kpage_v3.py").is_file():
            raise FileNotFoundError(f"No VSA v3 Python entry point in {python_dir}")
        if str(python_dir) not in sys.path:
            sys.path.insert(0, str(python_dir))

    def load(name):
        module = importlib.import_module(name)
        if python_dir and Path(module.__file__).resolve().parent != python_dir:
            raise ImportError(f"{name} came from {module.__file__}, expected {python_dir}")
        return module

    # The original package imports the public v2 geometry and Triton tile
    # helpers through their earlier standalone module names.
    aliases = {
        "tile_geometry": "vsa_kpage_v2_geometry",
        "vsa64_ascendc_tile": "vsa_kpage_v2_tile",
    }
    try:
        for name, source in aliases.items():
            if name in sys.modules and sys.modules[name] is not load(source):
                raise ImportError(f"{name} is already bound to a different VSA runtime")
            sys.modules[name] = load(source)
        return (load("vsa_kpage_v3"), load("vsa_kpage_v3_operator"), load("vsa_kpage_v3_backend"))
    except ImportError as exc:
        raise ImportError(
            "Load the original Ascend VSA v3 package and its torch_npu/Triton dependencies. "
            "Set H3_VSA_V3_PACKAGE to the package root when it is outside PYTHONPATH."
        ) from exc


@dataclass(frozen=True)
class PackedSequence:
    prefix: tuple[int, int]
    grid: tuple[int, int, int]
    world_size: int
    rank: int
    group: object

    @property
    def tokens(self):
        return sum(self.prefix) + math.prod(self.grid)

    @property
    def local_tokens(self):
        return (self.tokens + self.world_size - 1) // self.world_size

    def split(self, value, dim):
        if value.size(dim) != self.tokens:
            raise ValueError(f"Expected {self.tokens} packed token rows, got {tuple(value.shape)}")
        start = min(self.tokens, self.local_tokens * self.rank)
        valid = min(self.tokens - start, self.local_tokens)
        local = value.narrow(dim, start, valid)
        if valid == self.local_tokens:
            return local.contiguous()
        padding = list(local.shape)
        padding[dim] = self.local_tokens - valid
        return torch.cat((local, local.new_zeros(padding)), dim=dim)

    def gather(self, _module, _args, output):
        if output.ndim != 3 or output.shape[:2] != (1, self.local_tokens):
            raise ValueError(f"Expected one projected local token shard, got {tuple(output.shape)}")
        local = output[0].contiguous()
        full = output.new_empty((self.local_tokens * self.world_size, output.size(-1)))
        dist.all_gather_into_tensor(full, local, group=self.group)
        return full[:self.tokens].unsqueeze(0)

    def install_hooks(self, model):
        local_indices = None

        def split_rope(_module, _args, rotary):
            return tuple(self.split(matrix, 0) for matrix in rotary)

        def first_block(_module, args):
            nonlocal local_indices
            hidden, temb, indices, rotary = args
            local_indices = self.split(indices, 0)
            return self.split(hidden, 1), temb, local_indices, rotary

        def later_block(_module, args):
            hidden, temb, _, rotary = args
            if hidden.size(1) != self.local_tokens or local_indices is None:
                raise RuntimeError("The H3 transformer stack lost its local token shard")
            return hidden, temb, local_indices, rotary

        def final_norm(_module, args):
            hidden, temb, indices = args
            return hidden, temb, self.split(indices, 0)

        model.rope.register_forward_hook(split_rope)
        model.transformer_blocks[0].register_forward_pre_hook(first_block)
        for block in model.transformer_blocks[1:]:
            block.register_forward_pre_hook(later_block)
        model.norm_out.register_forward_pre_hook(final_norm)
        model.proj_out.register_forward_hook(self.gather)
        model.audio_proj_out.register_forward_hook(self.gather)

    def exchange_qkv(self, tensors):
        local_heads = HEADS // self.world_size
        pending = []
        # This is the large-payload auto path. Submit all four BF16
        # transfers before waiting, keeping the send buffers alive.
        for tensor in tensors:
            send = tensor.reshape(1, self.local_tokens, self.world_size, local_heads, HEAD_DIM)
            send = send.transpose(0, 2).contiguous()
            recv = torch.empty_like(send)
            work = dist.all_to_all_single(recv, send, group=self.group, async_op=True)
            pending.append((send, recv, work))
        for _, _, work in pending:
            work.wait()
        return tuple(
            recv.reshape(1, self.local_tokens * self.world_size, local_heads, HEAD_DIM)
            for _, recv, _ in pending
        )

    def exchange_output(self, output):
        local_heads = HEADS // self.world_size
        send = output.reshape(self.world_size, self.local_tokens, local_heads, HEAD_DIM).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group, async_op=True).wait()
        return recv.permute(1, 0, 2, 3).contiguous().reshape(1, self.local_tokens, HEADS, HEAD_DIM)


def _qkv(attn, hidden_states, rotary):
    q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
    k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
    v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
    if rotary is not None:
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        ops = current()
        if ops is not None:
            q, k = ops.h3_rotary(q, k, rotary)
        else:
            q, k = (_apply_rotary_emb(value, *rotary) for value in (q, k))
    return q, k, v


class _DenseTextAttention:
    """Exact finite-memory SDPA in the H3 text refiner."""

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if attention_mask is not None or hidden_states.size(0) != 1:
            raise ValueError("H3 text refinement expects one unmasked text sequence")
        q, k, v = _qkv(attn, hidden_states, rotary_emb)
        q, k, v = (value.transpose(1, 2) for value in (q, k, v))
        pieces = [
            F.scaled_dot_product_attention(rows, k, v, dropout_p=0.0,
                                          is_causal=False, scale=q.size(-1) ** -0.5)
            for rows in q.split(2048, dim=2)
        ]
        out = torch.cat(pieces, dim=2).transpose(1, 2).flatten(2).type_as(q)
        return attn.to_out[1](attn.to_out[0](out))


class _GatedVSA:
    def __init__(self, sequence, kernel):
        self.sequence = sequence
        self.kernel = kernel
        self.calls = 0

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        seq = self.sequence
        if (attention_mask is not None or hidden_states.ndim != 3
                or hidden_states.shape[:2] != (1, seq.local_tokens) or attn.heads != HEADS):
            raise ValueError("VSA expects one packed H3 sequence, 56 heads and no attention mask")
        if rotary_emb is not None and any(
            matrix.ndim != 2 or matrix.size(0) != seq.local_tokens for matrix in rotary_emb
        ):
            raise ValueError("H3 RoPE does not match the active token rows")
        hidden = hidden_states.to(torch.bfloat16)
        q, k, v = _qkv(attn, hidden, rotary_emb)
        gate = attn.to_gate_compress(hidden).unflatten(-1, (HEADS, HEAD_DIM))
        tensors = (q, k, v, gate)
        if any(value.dtype != torch.bfloat16 or value.size(-1) != HEAD_DIM for value in tensors):
            raise RuntimeError("VSA Q/K/V/gate must have BF16 precision and width 128")
        if seq.world_size > 1:
            tensors = seq.exchange_qkv(tensors)
        out = self.kernel(*(value[0, :seq.tokens].contiguous() for value in tensors))
        if (out.shape != (seq.tokens, HEADS // seq.world_size, HEAD_DIM)
                or out.dtype != torch.bfloat16 or out.device != hidden.device):
            raise RuntimeError("The VSA kernel changed the token geometry, precision or device")
        if seq.world_size > 1:
            padded = out.new_zeros((1, seq.world_size * seq.local_tokens, *out.shape[1:]))
            padded[0, :seq.tokens] = out
            out = seq.exchange_output(padded)
        else:
            out = out.unsqueeze(0)
        out = attn.to_out[1](attn.to_out[0](out.flatten(2)))
        self.calls += 1
        return out


@dataclass(frozen=True)
class VSAInstallation:
    route: str
    sequence: PackedSequence
    processors: tuple

    def snapshot(self):
        return tuple(processor.calls for processor in self.processors)

    def verify_forward(self, previous):
        if self.snapshot() != tuple(count + 1 for count in previous):
            raise RuntimeError("Expected one gated native VSA call in every H3 block")

    def verify(self):
        counts = self.snapshot()
        if not counts or not counts[0] or any(count != counts[0] for count in counts):
            raise RuntimeError("VSA did not cover every H3 block in every sampler step")
        return {
            "route": self.route,
            "world_size": self.sequence.world_size,
            "heads_per_rank": HEADS // self.sequence.world_size,
            "token_rows": self.sequence.tokens,
            "token_rows_per_rank": self.sequence.local_tokens,
            "calls_by_layer": list(counts),
        }


def install_vsa(model, frames, video_grid, prefix, device, world_size, *, package_root=None, group=None):
    """Install the selected VSA path into a materialized, gated FastH3 model."""
    prefix, grid = tuple(prefix), tuple(video_grid)
    device = torch.device(device)
    blocks = model.transformer_blocks
    if (device.type != "npu" or frames not in _HALF_GRIDS or world_size not in SUPPORTED_DEVICE_COUNTS
            or len(blocks) not in (40, 50) or len(prefix) != 2 or len(grid) != 3
            or any(not isinstance(size, int) or size < 1 for size in (*prefix, *grid))):
        raise ValueError("VSA expects a supported NPU H3 graph, positive packed lengths and 124 or 345 frames")
    if any(block.attn.heads != HEADS or not hasattr(block.attn, "to_gate_compress") for block in blocks):
        raise ValueError("Install the learned FastH3 gates in all H3 blocks before VSA")
    if getattr(model, "_h3_release_vsa", None) is not None:
        raise RuntimeError("The H3 model already has release VSA attention")
    if world_size > 1:
        if len(blocks) != 50 or grid != _HALF_GRIDS[frames]:
            raise ValueError("Distributed H3 VSA requires the complete 50-block half-resolution model")
        if (not dist.is_initialized() or dist.get_world_size(group) != world_size
                or dist.get_backend(group) != "hccl"):
            raise ValueError(f"Initialize the {world_size}-rank HCCL process group before installing H3 VSA")
    elif group is not None:
        raise ValueError("A process group is only used for distributed H3 VSA")
    rank = dist.get_rank(group) if world_size > 1 else 0
    sequence = PackedSequence(prefix, grid, world_size, rank, group)

    import torch_npu

    torch.npu.matmul.allow_hf32 = False
    auto, explicit, backend = _load_v3(package_root)
    if world_size == 1:
        route = "v3_auto"

        def kernel(q, k, v, gate):
            with _KERNEL_SETTINGS:
                return auto.forward(q, k, v, gate, prefix, grid)

    else:
        paired = frames == 345
        page = "paired64" if paired else "direct"
        # The indexed Ascend C host derives the local query and KV head
        # counts from the TND dimensions. Each head uses its own route bank.
        route = f"v3_h{HEADS // world_size}_head_{page}"
        options = {"route_layout": "TND", "route_joint": paired, "route_stack_tiles": 2 if paired else 4}

        def kernel(q, k, v, gate):
            with _KERNEL_SETTINGS:
                previous = backend.KERNEL
                backend.KERNEL = "head"
                try:
                    return explicit.forward(q, k, v, gate, prefix, grid, group=2, prefix_fa=True,
                                            options=options, page=page)
                finally:
                    backend.KERNEL = previous

    processors = tuple(_GatedVSA(sequence, kernel) for _ in blocks)
    for block, processor in zip(blocks, processors):
        block.attn.set_processor(processor)
    for block in model.token_refiner.refiner_blocks:
        block.attn.set_processor(_DenseTextAttention())
    if world_size > 1:
        sequence.install_hooks(model)
    installation = VSAInstallation(route, sequence, processors)
    model._h3_release_vsa = installation
    return installation
