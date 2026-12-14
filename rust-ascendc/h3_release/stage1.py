"""Generate native normalized video and audio latents with the frozen H3 student."""

import time

from .engine import Engine
from .native_blocks import scheduled_blocks
from .profiles import HALF_RUNGS, HEIGHT, WIDTH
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

    def inputs(self, video, audio, video_sigma, audio_sigma):
        import torch

        times = torch.full((self.length,), 1.0 - float(video_sigma), dtype=torch.float32, device=video.device)
        times.index_fill_(0, self.layout["audio_indices"], 1.0 - float(audio_sigma))
        timestep, indices = torch.unique(times, return_inverse=True)
        return dict(**self.layout, hidden_states=pack_video(video),
                    audio_hidden_states=audio.transpose(1, 2).reshape(1, -1, 32),
                    encoder_hidden_states=self.embedding, timestep=timestep,
                    timestep_indices=indices, return_dict=False)


def generate(profile, geometry, assets, condition_path, output, seed, device, rank, world, *,
             quantize=None, precompute_adaln=None, engine=None):
    import torch
    import torch.distributed as dist

    from .stage1_weights import load_stage1_transformer

    engine = engine or Engine("python")
    shape = geometry.video_shape(profile)
    packet = torch.load(condition_path, map_location="cpu", weights_only=True)
    request = PackedRequest(packet, shape, geometry.h3_audio, device)
    video, audio = initial_states(profile, geometry, seed, device)
    video_grid, audio_grid = noise_schedule(profile, device)
    model, weights_receipt = load_stage1_transformer(profile, assets)
    placement = None
    if profile.name == "third":
        from .h3_dense import DenseCalls

        audit = DenseCalls(model, device, profile.steps)
        offload_transformer_blocks(model, device, engine=engine)
    elif device.type == "npu":
        from .npu_backend import install_vsa, prepare_h3

        audit = install_vsa(model, geometry.input_frames, request.grid, request.prefix, device, world,
                            package_root=assets["vsa_v3"])
        step_inputs = [request.inputs(video, audio, video_grid[i], audio_grid[i]) for i in range(profile.steps)]
        placement = prepare_h3(model, device, step_inputs, world, quantize=quantize,
                               precompute_adaln=precompute_adaln, engine=engine)
        del step_inputs
    else:
        from .cuda_backend import install_vsa

        audit = install_vsa(model, geometry.input_frames, request.grid, request.prefix, device, world)
        offload_transformer_blocks(model, device, engine=engine)

    video, audio, timings = sample(profile, geometry, model, placement, request, video, audio, video_grid,
                                   audio_grid, engine, device)
    route = audit.verify() if audit is not None else None
    if rank == 0:
        save_tensors(output / "h3_latents.pt", {"video": video.cpu(), "audio": audio.cpu()})
        write_json(output / "stage1.json", {"steps": profile.steps, "blocks": profile.blocks, "seed": seed,
                   "engine": engine.name, "block_cache": engine.placement,
                   "student_updates": profile.student_updates, "weights": weights_receipt, "route": route,
                   "placement": None if placement is None else placement.evidence(),
                   "video_sigmas": video_grid.cpu().tolist(), "audio_sigmas": audio_grid.cpu().tolist(),
                   "step_seconds_rank0": timings})
    if world > 1:
        dist.barrier()


def sample(profile, geometry, model, placement, request, video, audio, video_grid, audio_grid, engine, device,
           *, templates=None):
    """Run a fresh noise draw on an already prepared model and fixed prompt layout."""
    import torch

    shape = geometry.video_shape(profile)
    timings = []
    start = None

    def predict(step):
        nonlocal start
        if templates is None:
            inputs = request.inputs(video, audio, video_grid[step], audio_grid[step])
        else:
            inputs = dict(templates[step], hidden_states=pack_video(video),
                          audio_hidden_states=audio.transpose(1, 2).reshape(1, -1, 32))
        synchronize(device)
        start = time.perf_counter()
        with scheduled_blocks(engine, "h3", model):
            return placement.forward_step(step, inputs) if placement is not None else model(**inputs)

    def update(step, prediction, _fuse):
        nonlocal video, audio
        dv, da = prediction
        video = video + (video_grid[step] - video_grid[step + 1]) * unpack_video(dv.float(), shape)
        da = da.reshape(2, geometry.h3_audio, 32).transpose(1, 2).float()
        audio = audio + (audio_grid[step] - audio_grid[step + 1]) * da
        check_shape(video, shape, "H3 video")
        check_shape(audio, (2, 32, geometry.h3_audio), "H3 audio")
        synchronize(device)
        timings.append(time.perf_counter() - start)

    with torch.inference_mode():
        engine.sample("h3", profile.steps, predict, update)
    return video, audio, timings
