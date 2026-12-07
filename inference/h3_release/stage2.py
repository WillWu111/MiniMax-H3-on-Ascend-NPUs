"""H3 latent upscaling, H3-to-LTX mapping and three SOL denoising updates."""

from contextlib import nullcontext
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .assets import sha256
from .fusion import fuse_and_renoise
from .profiles import AUDIO_RATE, FPS, HEIGHT, LTX_SIGMAS, MAPPER_WEIGHT, SOL_TAUS, WIDTH
from .runtime import check_shape, synchronize, write_json


def map_video(profile, geometry, assets, video, device):
    import torch
    from runtime.stage2_ops.h3_ltx_adapter import H3ToLTXAdapter
    from runtime.stage2_ops.h3_upscale import load_upscaler, upscale_comfy_normalized_h3

    check_shape(video, geometry.video_shape(profile), "coarse H3 latent")
    up, _ = load_upscaler(assets["h3_upscaler_python"], assets["h3_upscaler"],
                          device=torch.device("cpu"), torch_module=torch)
    up.to(device)
    video = video.to(device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        if profile.scale == 2:
            full = upscale_comfy_normalized_h3(up, video)
        else:
            mean, std = up.comfy_latents_mean, up.comfy_latents_std
            native = (video.to(dtype=mean.dtype) - mean) / std
            lifted = up(native, scale=3.0, target_size=(geometry.h3_time, HEIGHT // 16, WIDTH // 16),
                        enable_chunking=True)
            full = (lifted * std + mean).bfloat16()
    check_shape(full, (1, 24, geometry.h3_time, HEIGHT // 16, WIDTH // 16), "upscaled H3 latent")
    del up
    mapper = H3ToLTXAdapter.from_pretrained(assets["mapper"], device=device, dtype=torch.bfloat16)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        mapped = mapper.convert(full, pixel_frames=geometry.input_frames, pixel_height=HEIGHT,
                                pixel_width=WIDTH, input_normalization="normalized")
    del mapper, full
    check_shape(mapped, (1, 128, geometry.mapper_time, HEIGHT // 32, WIDTH // 32), "mapped video")
    return mapped[:, :, :geometry.ltx_time].contiguous()


def encode_waveform(asset, waveform, shape, device):
    import torch
    from ltx_core.model.audio_vae import encode_audio
    from ltx_core.types import Audio
    from ltx_trainer.model_loader import load_audio_vae_encoder

    model = load_audio_vae_encoder(asset, "cpu", torch.bfloat16).eval().requires_grad_(False).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        encoded = encode_audio(Audio(waveform=waveform.to(device), sampling_rate=AUDIO_RATE), model, None).bfloat16()
    if encoded.ndim != 4 or encoded.shape[:2] != shape[:2] or encoded.shape[3] != shape[3]:
        raise ValueError("LTX audio encoder produced an unexpected latent layout")
    result = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    length = min(result.shape[2], encoded.shape[2])
    result[:, :, :length] = encoded[:, :, :length]
    return check_shape(result, shape, "LTX audio condition")


def frozen_audio_state(audio_tools, audio):
    import torch

    state = audio_tools.create_initial_state(audio.device, audio.dtype, initial_latent=audio)
    return replace(state, denoise_mask=torch.zeros_like(state.denoise_mask), frozen=True)


def decode_output(decoder_path, latent, waveform, generator, geometry, target, device):
    import torch
    from diffusers.utils.export_utils import encode_video
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
    from ltx_trainer.model_loader import load_video_vae_decoder

    decoder = load_video_vae_decoder(decoder_path, "cpu", torch.bfloat16).eval().requires_grad_(False).to(device)
    tiles = TileSizeConfig(frames=DimensionSizeConfig(tile_size=128, overlap=24),
                           height=DimensionSizeConfig(tile_size=448, overlap=64),
                           width=DimensionSizeConfig(tile_size=768, overlap=64))
    chunks = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for item in decoder.decode_video(latent.bfloat16(), tiles, generator=generator):
            if item.shape[1:] != (HEIGHT, WIDTH, 3) or not bool(item.isfinite().all()):
                raise ValueError("LTX decoder produced invalid RGB")
            chunks.append(item.cpu().float().clamp(0, 1).mul(255).round().byte())
    frames = torch.cat(chunks)[:geometry.output_frames]
    check_shape(frames, (geometry.output_frames, HEIGHT, WIDTH, 3), "LTX RGB")
    pending = target.with_name("video.partial.mp4")
    if any(path.exists() for path in (target, pending)):
        raise FileExistsError(f"Video output already exists in {target.parent}")
    encode_video(frames, fps=FPS, output_path=str(pending), audio=waveform[0], audio_sample_rate=AUDIO_RATE)
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                                                  "-of", "json", str(pending)]))["streams"]
    video, = [item for item in streams if item["codec_type"] == "video"]
    audio, = [item for item in streams if item["codec_type"] == "audio"]
    if (video["width"], video["height"], int(video["nb_read_frames"]), video["avg_frame_rate"]) != (
        WIDTH, HEIGHT, geometry.output_frames, f"{FPS}/1"
    ) or (int(audio["sample_rate"]), audio["channels"]) != (AUDIO_RATE, 2):
        raise ValueError("Encoded media differs from the requested AV geometry")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(pending), "-map", "0:v:0",
                    "-map", "0:a:0", "-f", "null", "-"], check=True)
    os.link(pending, target)
    pending.unlink()


def refine(profile, geometry, assets, latent_path, audio_path, context_path, output, seed, device, rank, world):
    import torch
    import torch.distributed as dist
    from ltx_core.components.diffusion_steps import EulerDiffusionStep
    from ltx_core.components.noisers import GaussianNoiser
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    from ltx_core.types import AudioLatentShape, VideoLatentShape, VideoPixelShape
    from ltx_pipelines.utils.denoisers import SimpleDenoiser
    from ltx_pipelines.utils.helpers import create_noised_state
    from ltx_pipelines.utils.samplers import _step_state

    class CaptureNoise(GaussianNoiser):
        def __init__(self, generator):
            super().__init__(generator)
            self.draws = []

        def _sample_noise(self, state):
            noise = super()._sample_noise(state)
            self.draws.append(noise)
            return noise

    sys.path.insert(0, str(assets["sana_runtime"]))
    prompt_packet = torch.load(context_path, map_location="cpu", weights_only=True)
    contexts = prompt_packet["contexts"]
    v_context, a_context = [contexts[name].to(device=device, dtype=torch.bfloat16) for name in ("video", "audio")]
    for context in (v_context, a_context):
        if context.ndim != 3 or context.shape[0] != 1 or not bool(context.isfinite().all()):
            raise ValueError("Invalid Gemma/connector AV context")

    pixel = VideoPixelShape(1, geometry.output_frames, HEIGHT, WIDTH, FPS)
    audio_shape = AudioLatentShape.from_video_pixel_shape(pixel)
    clean_shape = (1, 128, geometry.ltx_time, HEIGHT // 32, WIDTH // 32)
    waveform = None
    if rank == 0:
        capture = torch.load(latent_path, map_location="cpu", weights_only=True)
        waveform = torch.load(audio_path, map_location="cpu", weights_only=True)["audio"]
        check_shape(waveform, (1, 2, round(geometry.output_frames * AUDIO_RATE / FPS)), "H3 source waveform")
        clean = map_video(profile, geometry, assets, capture["video"], device)
        audio = encode_waveform(assets["ltx_audio_vae"], waveform, tuple(audio_shape), device)
        del capture
        gc.collect()
        getattr(torch, device.type).empty_cache()
    else:
        clean = torch.empty(clean_shape, device=device, dtype=torch.bfloat16)
        audio = torch.empty(tuple(audio_shape), device=device, dtype=torch.bfloat16)
    if world > 1:
        for value in (clean, audio):
            dist.broadcast(value, src=0)

    if device.type == "npu":
        from .ltx_npu import build_ltx
        sol_root = assets["sol_r5"]
    else:
        from .cuda_backend import build_ltx
        sol_root = assets["sol_cuda"]
    model, calls = build_ltx(assets["ltx_transformer"], assets["ltx_lora"], device, world, sol_root=sol_root)
    denoiser = SimpleDenoiser(v_context=v_context, a_context=a_context)
    video_tools = VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape.from_torch_shape(clean.shape), float(FPS))
    audio_tools = AudioLatentTools(AudioPatchifier(1), audio_shape)
    generator = torch.Generator(device=device).manual_seed(seed)
    noiser = CaptureNoise(generator)
    v = create_noised_state(video_tools, [], noiser, torch.bfloat16, device, noise_scale=LTX_SIGMAS[0], initial_latent=clean)
    a = frozen_audio_state(audio_tools, audio)
    if len(noiser.draws) != 1:
        raise RuntimeError("Expected one Gaussian draw for the LTX video latent")
    if world > 1:
        for value in (v.latent, noiser.draws[0]):
            dist.broadcast(value, src=0)
    grid = torch.tensor(LTX_SIGMAS, device=device, dtype=torch.float32)
    stepper = EulerDiffusionStep()
    timings = []
    try:
        for i, tau in enumerate(SOL_TAUS):
            calls.set_step(i, tau)
            synchronize(device)
            start = time.perf_counter()
            autocast = torch.autocast("npu", dtype=torch.bfloat16) if device.type == "npu" else nullcontext()
            with autocast:
                vr, _ = denoiser(model, v, a, grid, i)
            if i == 0:
                v = replace(v, latent=fuse_and_renoise(vr.denoised, v.clean_latent, noiser.draws[0], LTX_SIGMAS[1]))
            else:
                v = _step_state(v, vr.denoised, stepper, grid, i)
            check_shape(v.latent, tuple(v.clean_latent.shape), "denoised LTX video state")
            synchronize(device)
            timings.append(time.perf_counter() - start)
        route = calls.verify()
        final = check_shape(
            video_tools.patchifier.unpatchify(v.latent, video_tools.target_shape), clean_shape, "LTX final latent"
        )
    finally:
        close = getattr(calls, "close", None)
        if close is not None:
            close()
        del model, calls, close
    gc.collect()
    getattr(torch, device.type).empty_cache()
    if rank == 0:
        target = output / "video.mp4"
        decode_output(assets["ltx_video_vae"], final, waveform, generator, geometry, target, device)
        write_json(output / "stage2.json", {"steps": 3, "sigmas": LTX_SIGMAS, "taus": SOL_TAUS,
                   "audio_frozen": True, "audio_sigma": 0.0,
                   "mapper_weight": MAPPER_WEIGHT, "predicted_x0_weight": 1 - MAPPER_WEIGHT,
                   "ltx_lora_strength": 0.8, "route": route, "seed": seed, "video_sha256": sha256(target),
                   "frames": geometry.output_frames, "fps": FPS, "resolution": [WIDTH, HEIGHT],
                   "step_seconds_rank0": timings})
    if world > 1:
        dist.barrier()
