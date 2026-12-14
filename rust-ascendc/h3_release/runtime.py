"""Local-rank setup and tensor handoff utilities."""

from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path


@contextmanager
def accelerator(backend, world):
    import torch
    import torch.distributed as dist

    rank = int(os.getenv("LOCAL_RANK", "0"))
    if int(os.getenv("WORLD_SIZE", "1")) != world or not 0 <= rank < world:
        raise RuntimeError("Launch one process per visible device on a single node")
    if backend == "npu":
        import torch_npu  # Register the device type before resolving torch.device.

        api, collective = torch.npu, "hccl"
    else:
        api, collective = torch.cuda, "nccl"
    if api.device_count() < world:
        raise RuntimeError(f"Need {world} visible {backend} devices")
    api.set_device(rank)
    if backend == "npu":
        api.matmul.allow_hf32 = False
        api.conv.allow_hf32 = False
        api.config.allow_internal_format = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
    if world > 1:
        dist.init_process_group(backend=collective, timeout=timedelta(minutes=30))
        if dist.get_rank() != rank:
            raise RuntimeError("Distributed execution is local to one node")
    try:
        yield torch.device(backend, rank), rank
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def synchronize(device):
    import torch

    getattr(torch, device.type).synchronize(device)


def write_json(path, data):
    write_new(path, lambda stream: stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode()))


def save_tensors(path, data):
    import torch

    write_new(path, lambda stream: torch.save(data, stream))


def write_new(path, write):
    path = Path(path)
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with pending.open("xb") as stream:
            write(stream)
        os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def check_shape(value, shape, name):
    if tuple(value.shape) != shape or not bool(value.isfinite().all()):
        raise ValueError(f"{name} expected finite {shape}, got {tuple(value.shape)}")
    return value


def offload_transformer_blocks(model, device, *, engine=None):
    """Keep trunk blocks on CPU between native forwards."""
    stack = model.transformer_blocks
    for module in model.children():
        if module is not stack:
            module.to(device)
    for parameter in model.parameters(recurse=False):
        parameter.data = parameter.data.to(device)
    for name, buffer in model.named_buffers(recurse=False):
        setattr(model, name, buffer.to(device))

    if engine and engine.place_blocks(stack, device):
        return

    def place(block, _inputs):
        block.to(device)

    def offload(block, _inputs, _output):
        synchronize(device)
        block.to("cpu")

    for block in stack:
        block.register_forward_pre_hook(place)
        block.register_forward_hook(offload, always_call=True)
