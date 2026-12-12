"""Generate native normalized video and audio latents with the frozen H3 student."""

from contextlib import nullcontext
import time

from .profiles import HALF_RUNGS, HEIGHT, WIDTH, resolve_h3_optimizations
from .runtime import check_shape, offload_transformer_blocks, save_tensors, synchronize, write_json


PATCH = (1, 2, 2)


def pack_video(video):
    b, c, t, h, w = video.shape
    return video.reshape(b, c, t, h // 2, 2, w // 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(b, -1, 4 * c)


def unpack_video(rows, shape):
    b, c, t, h, w = shape
    return rows.reshape(b, t, h // 2, w // 2, c, 2, 2).permute(0, 4, 1, 2, 5, 3, 6).reshape(shape)


def initial_states(profile, geometry, seed, device):
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    shape = geometry.video_shape(profile)
    if profile.name == "third":
        high = torch.randn((1, 24, geometry.h3_time, HEIGHT // 16, WIDTH // 16), generator=rng)
        video = high.to(device).reshape(1, 24, geometry.h3_time, shape[-2], 3, shape[-1], 3).sum((4, 6)) / 3
        audio = torch.randn((2, 32, geometry.h3_audio), generator=rng)
    else:
        video = torch.randn(shape, generator=rng)
        audio = torch.randn((2 * geometry.h3_audio, 32), generator=rng).reshape(2, geometry.h3_audio, 32).transpose(1, 2)
    return video.to(device), audio.contiguous().to(device)


def noise_schedule(profile, device):
    import torch

    if profile.name == "third":
        return [torch.tensor(grid, dtype=torch.float32, device=device) for grid in (profile.video_sigmas, profile.audio_sigmas)]
    raw = torch.tensor(HALF_RUNGS, dtype=torch.float32, device=device) / 1000
    return [scale * raw / (1 + (scale - 1) * raw) for scale in (12, 3)]


class PackedRequest:
    def __init__(self, packet, shape, audio_time, device):
        import torch
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

        embedding = packet["prompt_embeds"]
        tags = packet["text_token_tags"].reshape(-1).long().cpu()
        ntext = tags.numel()
        if ntext == 0 or not bool((tags == 1).all()):
            raise ValueError("Expected nonempty text-only H3 tags")
        self.embedding = check_shape(embedding, (1, ntext, 5120), "H3 text").to(device=device, dtype=torch.bfloat16)
        t, h, w = shape[2:]
        result = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_token_tags=tags, num_latent_frames=t, latent_height=h, latent_width=w,
            num_audio_latents=audio_time, patch_size=PATCH, audio_channels=2,
            audio_tag=2, video_tag=0, keyframe_anchors=(),
        )
        names = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")
        if tuple(result[5:]) != (0, 0):
            raise ValueError("Unexpected reference rows in T2VA layout")
        self.layout = {name: value.to(device) for name, value in zip(names, result)}
        self.prefix = (ntext, 2 * audio_time)
        self.grid = (t, h // 2, w // 2)
        self.length = sum(self.prefix) + t * (h // 2) * (w // 2)
        segments = (ntext, 2 * audio_time, self.length - sum(self.prefix))
        start = 0
        for name, size in zip(("text_indices", "audio_indices", "video_indices"), segments):
            expected = torch.arange(start, start + size, device=device)
            if not torch.equal(self.layout[name].reshape(-1), expected):
                raise ValueError("Expected a contiguous text/audio/video layout")
            start += size

    def timestep_inputs(self, video_sigma, audio_sigma):
        import torch

        audio_indices = self.layout["audio_indices"]
        times = torch.full((self.length,), 1.0 - float(video_sigma), dtype=torch.float32, device=audio_indices.device)
        times.index_fill_(0, audio_indices, 1.0 - float(audio_sigma))
        timestep, timestep_indices = torch.unique(times, return_inverse=True)
        return dict(timestep=timestep, timestep_indices=timestep_indices)

    def inputs(self, video, audio, timestep_inputs):
        return dict(**self.layout, **timestep_inputs, hidden_states=pack_video(video),
                    audio_hidden_states=audio.transpose(1, 2).reshape(1, -1, 32),
                    encoder_hidden_states=self.embedding, return_dict=False)


def generate(profile, geometry, assets, condition_path, output, seed, device, rank, world, *,
             quantize=None, precompute_adaln=None):
    import torch
    import torch.distributed as dist

    from .adaln import AdaLNCache
    from .stage1_weights import load_stage1_transformer

    options = resolve_h3_optimizations(profile, device.type, world, quantize=quantize,
                                       precompute_adaln=precompute_adaln)
    shape = geometry.video_shape(profile)
    packet = torch.load(condition_path, map_location="cpu", weights_only=True)
    request = PackedRequest(packet, shape, geometry.h3_audio, device)
    video, audio = initial_states(profile, geometry, seed, device)
    video_grid, audio_grid = noise_schedule(profile, device)
    step_inputs = tuple(request.timestep_inputs(video_grid[i], audio_grid[i]) for i in range(profile.steps))
    model, weights_receipt = load_stage1_transformer(profile, assets, quantize=options["quantize"])
    placement = None
    adaln = None
    if profile.name == "third":
        from .h3_dense import DenseCalls

        audit = DenseCalls(model, device, profile.steps)
    elif device.type == "npu":
        from .npu_backend import install_vsa, prepare_h3

        audit = install_vsa(model, geometry.input_frames, request.grid, request.prefix, device, world,
                            package_root=assets["vsa_v3"])
        placement = prepare_h3(model, device, step_inputs, world, **options)
    else:
        from .cuda_backend import install_vsa

        audit = install_vsa(model, geometry.input_frames, request.grid, request.prefix, device, world)

    if placement is None:
        if options["precompute_adaln"]:
            adaln = AdaLNCache(model, device, (inputs["timestep"] for inputs in step_inputs))
        offload_transformer_blocks(model, device)

    timings = []
    with torch.inference_mode():
        for step in range(profile.steps):
            inputs = request.inputs(video, audio, step_inputs[step])
            synchronize(device)
            start = time.perf_counter()
            if placement is not None:
                dv, da = placement.forward_step(step, inputs)
            else:
                cached_step = adaln.step(step, inputs["timestep"]) if adaln is not None else nullcontext()
                with cached_step:
                    dv, da = model(**inputs)
            video = video + (video_grid[step] - video_grid[step + 1]) * unpack_video(dv.float(), shape)
            da = da.reshape(2, geometry.h3_audio, 32).transpose(1, 2).float()
            audio = audio + (audio_grid[step] - audio_grid[step + 1]) * da
            check_shape(video, shape, "H3 video")
            check_shape(audio, (2, 32, geometry.h3_audio), "H3 audio")
            synchronize(device)
            timings.append(time.perf_counter() - start)
    route = audit.verify() if audit is not None else None
    if rank == 0:
        evidence = placement.evidence() if placement is not None else {
            "placement": "bf16_block_offload", "quantize": False, "precompute_adaln": adaln is not None,
            "w8a8_projections": 0, "w8a8_bases_with_live_student": 0,
            "adaln_cached_projections": adaln.projection_count if adaln is not None else 0,
            "steps_completed": len(timings),
        }
        save_tensors(output / "h3_latents.pt", {"video": video.cpu(), "audio": audio.cpu()})
        write_json(output / "stage1.json", {"steps": profile.steps, "blocks": profile.blocks, "seed": seed,
                   "student_updates": profile.student_updates, "weights": weights_receipt, "route": route,
                   "placement": evidence,
                   "video_sigmas": video_grid.cpu().tolist(), "audio_sigmas": audio_grid.cpu().tolist(),
                   "step_seconds_rank0": timings})
    if world > 1:
        dist.barrier()
