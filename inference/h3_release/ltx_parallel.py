"""LTX video sequence parallelism with colocated audio replicas.

Adapted from the measured eight-device TP/SP route. Local video tokens
retain full-width projection and Q/K normalization before the exchange.
"""

from dataclasses import replace
from types import MethodType


def exchange_video_heads(q, k, v, heads, kernel, group=None):
    import torch
    import torch.distributed as dist

    world = dist.get_world_size(group)
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Video self-attention needs equal packed Q/K/V tensors")
    b, tokens, width = q.shape
    if heads % world or width % heads:
        raise ValueError("Head count must divide across ranks")
    local_heads, dim = heads // world, width // heads
    pieces = [x.reshape(b, tokens, world, local_heads, dim).permute(2, 0, 1, 3, 4) for x in (q, k, v)]
    send = torch.stack(pieces, dim=1).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    full = [received[:, i].permute(1, 0, 2, 3, 4).reshape(b, world * tokens, local_heads, dim).contiguous()
            for i in range(3)]
    output = kernel(*full)
    send = output.reshape(b, world, tokens, local_heads, dim).permute(1, 0, 2, 3, 4).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    return received.permute(1, 2, 0, 3, 4).reshape(b, tokens, width).contiguous()


def gather_sequence(tensor, group):
    import torch
    import torch.distributed as dist

    rows = tensor.transpose(0, 1).contiguous()
    result = rows.new_empty((rows.shape[0] * dist.get_world_size(group), *rows.shape[1:]))
    dist.all_gather_into_tensor(result, rows, group=group)
    return result.transpose(0, 1).contiguous()


def _local_video(video, rank, world):
    tokens = video.x.shape[1]
    if tokens % world or video.self_attention_mask is not None:
        raise ValueError("LTX SP expects equally divisible unmasked video tokens")
    start, end = rank * (tokens // world), (rank + 1) * (tokens // world)

    def local_rope(pair):
        if pair is None:
            return None
        pieces = []
        for value in pair:
            if value.ndim == 4 and value.shape[2] == tokens:
                pieces.append(value[:, :, start:end, :].contiguous())
            elif value.ndim == 3 and value.shape[1] == tokens:
                pieces.append(value[:, start:end, :].contiguous())
            else:
                raise ValueError(f"Unexpected LTX rotary placement {tuple(value.shape)}")
        return tuple(pieces)

    def local_tokens(value):
        if value is None or value.ndim < 2 or value.shape[1] == 1:
            return value
        if value.shape[1] != tokens:
            raise ValueError(f"Unexpected LTX tokenwise conditioning {tuple(value.shape)}")
        return value[:, start:end].contiguous()

    tokenwise_fields = ("timesteps", "embedded_timestep", "cross_scale_shift_timestep", "cross_gate_timestep",
                        "self_attn_perturbation_mask", "cross_attn_perturbation_mask")
    return replace(video, x=video.x[:, start:end].contiguous(),
                   positional_embeddings=local_rope(video.positional_embeddings),
                   cross_positional_embeddings=local_rope(video.cross_positional_embeddings),
                   **{name: local_tokens(getattr(video, name)) for name in tokenwise_fields})


def install_video_sp(core, group=None):
    import torch.distributed as dist

    rank, world = dist.get_rank(group), dist.get_world_size(group)

    def gather_rope(pair):
        if pair is None:
            return None
        return tuple(gather_sequence(x.transpose(1, 2), group).transpose(1, 2).contiguous() if x.ndim == 4
                     else gather_sequence(x, group) for x in pair)

    for block in core.transformer_blocks:
        attention = block.video_to_audio_attn
        original = attention.forward

        def full_video_context(self, x, context=None, mask=None, pe=None, k_pe=None, perturbation_mask=None,
                               all_perturbed=False, *, _original=original):
            if context is None:
                raise ValueError("Audio cross-attention needs the full video context")
            return _original(x, context=gather_sequence(context, group), mask=mask, pe=pe,
                             k_pe=gather_rope(k_pe), perturbation_mask=perturbation_mask,
                             all_perturbed=all_perturbed)

        attention.forward = MethodType(full_video_context, attention)

    original_stack = core._process_transformer_blocks

    def process_local_video(self, video, audio, perturbations):
        v, a = original_stack(video=_local_video(video, rank, world), audio=audio, perturbations=perturbations)
        return replace(v, x=gather_sequence(v.x, group), embedded_timestep=video.embedded_timestep), a

    core._process_transformer_blocks = MethodType(process_local_video, core)
