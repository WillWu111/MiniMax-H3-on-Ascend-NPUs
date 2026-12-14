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
from .engine import Engine
from .fusion import fuse_and_renoise
from .native_blocks import scheduled_blocks
from .profiles import AUDIO_RATE, FPS, HEIGHT, LTX_SIGMAS, MAPPER_WEIGHT, SOL_TAUS, WIDTH
from .runtime import check_shape, synchronize, write_json


def _enable_sana(assets):
    directory = str(assets["sana_runtime"])
    if directory not in sys.path:
        sys.path.insert(0, directory)


def map_video(profile, geometry, assets, video, device, *, cache=None):
    import torch
    from runtime.stage2_ops.h3_ltx_adapter import H3ToLTXAdapter
    from runtime.stage2_ops.h3_upscale import load_upscaler, upscale_comfy_normalized_h3

    check_shape(video, geometry.video_shape(profile), "coarse H3 latent")
    up = cache.get("up") if cache is not None else None
    if up is None:
        up, _ = load_upscaler(assets["h3_upscaler_python"], assets["h3_upscaler"],
                              device=torch.device("cpu"), torch_module=torch)
        up.to(device)
        if cache is not None:
            cache["up"] = up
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
    mapper = cache.get("mapper") if cache is not None else None
    if mapper is None:
        mapper = H3ToLTXAdapter.from_pretrained(assets["mapper"], device=device, dtype=torch.bfloat16)
        if cache is not None:
            cache["mapper"] = mapper
    with torch.autocast(device.type, dtype=torch.bfloat16):
        mapped = mapper.convert(full, pixel_frames=geometry.input_frames, pixel_height=HEIGHT,
                                pixel_width=WIDTH, input_normalization="normalized")
    del mapper, full
    check_shape(mapped, (1, 128, geometry.mapper_time, HEIGHT // 32, WIDTH // 32), "mapped video")
    return mapped[:, :, :geometry.ltx_time].contiguous()


def _map_timed(profile, geometry, assets, video, device, cache, stats):
    started = time.perf_counter()
    clean = map_video(profile, geometry, assets, video, device, cache=cache)
    if stats is not None:
        synchronize(device)
        stats["lbh_mapper_s"] = time.perf_counter() - started
    return clean


def map_saved_video(profile, geometry, assets, latent_path, device, cache, stats):
    """Run the original LBH and mapper on the LTX worker before audio is ready."""
    import torch

    _enable_sana(assets)
    with torch.inference_mode():
        video = torch.load(latent_path, map_location="cpu", weights_only=True)["video"]
        clean = _map_timed(profile, geometry, assets, video, device, cache, stats)
        if stats is None:
            synchronize(device)
        return clean


def encode_waveform(asset, waveform, shape, device, *, cache=None):
    import torch
    from ltx_core.model.audio_vae import encode_audio
    from ltx_core.types import Audio
    from ltx_trainer.model_loader import load_audio_vae_encoder

    model = cache.get("audio_encoder") if cache is not None else None
    if model is None:
        model = load_audio_vae_encoder(asset, "cpu", torch.bfloat16).eval().requires_grad_(False).to(device)
        if cache is not None:
            cache["audio_encoder"] = model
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


def _rgb(chunks, count):
    import torch
    frames = torch.cat([x.float().clamp(0, 1).mul(255).round().byte() for x in chunks])[:count]
    return check_shape(frames, (count, HEIGHT, WIDTH, 3), "LTX RGB")


class MediaJob:
    """CPU-only handoff. Encode once, run both checks, then publish."""

    def __init__(self, frames, waveform, target, metadata, stats, *, raw_count=None):
        parts = [frames] if raw_count is None else frames
        if any(x.device.type != "cpu" for x in parts) or waveform.device.type != "cpu":
            raise ValueError("Media handoff requires CPU frames and waveform")
        self.frames, self.waveform = frames, waveform
        self.raw = raw_count is not None
        self.frame_count = raw_count if self.raw else frames.shape[0]
        self.target = target
        self.pending = target.with_name("video.partial.mp4")
        self.metadata = metadata
        self.stats = stats if stats is not None else {}
        self._reserved = None
        self._encoded = False
        self._probe = self._verify = None

    def encode(self):
        from diffusers.utils.export_utils import encode_video

        if self.frames is None or self.target.exists():
            raise FileExistsError(f"Video output already exists in {self.target.parent}")
        if self.raw:
            started = time.perf_counter()
            self.frames = _rgb(self.frames, self.frame_count)
            self.raw = False
            self.stats["rgb_s"] = time.perf_counter() - started
        # Reserve without overwriting an existing partial from another request.
        with self.pending.open("xb") as stream:
            self._reserved = os.fstat(stream.fileno())
        started = time.perf_counter()
        try:
            encode_video(self.frames, fps=FPS, output_path=str(self.pending), audio=self.waveform[0],
                         audio_sample_rate=AUDIO_RATE)
        except BaseException:
            self.cleanup()
            raise
        self.stats["encode_s"] = time.perf_counter() - started
        self.frames = self.waveform = None
        self._encoded = True

    def probe(self):
        if not self._encoded:
            raise RuntimeError("Video encoding has not completed")
        started = time.perf_counter()
        streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                                                      "-of", "json", str(self.pending)]))["streams"]
        video, = [item for item in streams if item["codec_type"] == "video"]
        audio, = [item for item in streams if item["codec_type"] == "audio"]
        if (video["width"], video["height"], int(video["nb_read_frames"]), video["avg_frame_rate"]) != (
            WIDTH, HEIGHT, self.frame_count, f"{FPS}/1"
        ) or (int(audio["sample_rate"]), audio["channels"]) != (AUDIO_RATE, 2):
            raise ValueError("Encoded media differs from the requested AV geometry")
        self._probe = (started, time.perf_counter())

    def verify(self):
        if not self._encoded:
            raise RuntimeError("Video encoding has not completed")
        started = time.perf_counter()
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-i", str(self.pending), "-map", "0:v:0",
                        "-map", "0:a:0", "-f", "null", "-"], check=True)
        self._verify = (started, time.perf_counter())

    def publish(self):
        if self._probe is None or self._verify is None:
            raise RuntimeError("Both video checks must succeed before publication")
        if self._reserved is None or not os.path.samestat(self._reserved, self.pending.lstat()):
            raise RuntimeError("Video partial changed before publication")
        # Count overlapping validation work once, excluding queue and publication delays.
        (a, b), (c, d) = sorted((self._probe, self._verify))
        self.stats["validation_s"] = (b - a) + max(0.0, d - max(b, c))
        os.link(self.pending, self.target)
        self.cleanup()
        if self.metadata is not None:
            self.metadata["video_sha256"] = sha256(self.target)
            write_json(self.target.with_name("stage2.json"), self.metadata)
        return self.metadata

    def cleanup(self):
        self.frames = self.waveform = None
        if self._reserved is not None:
            try:
                if os.path.samestat(self._reserved, self.pending.lstat()):
                    self.pending.unlink()
            except FileNotFoundError:
                pass
            self._reserved = None


def decode_output(decoder_path, latent, waveform, generator, geometry, target, device, *,
                  cache=None, stats=None, metadata=None, defer_media=False):
    import torch
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
    from ltx_trainer.model_loader import load_video_vae_decoder

    started = time.perf_counter()
    decoder = cache.get("video_decoder") if cache is not None else None
    if decoder is None:
        decoder = load_video_vae_decoder(decoder_path, "cpu", torch.bfloat16).eval().requires_grad_(False).to(device)
        if cache is not None:
            cache["video_decoder"] = decoder
    tiles = TileSizeConfig(frames=DimensionSizeConfig(tile_size=128, overlap=24),
                           height=DimensionSizeConfig(tile_size=448, overlap=64),
                           width=DimensionSizeConfig(tile_size=768, overlap=64))
    chunks = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for item in decoder.decode_video(latent.bfloat16(), tiles, generator=generator):
            if item.shape[1:] != (HEIGHT, WIDTH, 3) or not bool(item.isfinite().all()):
                raise ValueError("LTX decoder produced invalid RGB")
            chunks.append(item.cpu())
    # The device-to-host copy must finish before ownership passes to the
    # media worker. Keep the exact conversion order and one PyAV encoder.
    frames = chunks if defer_media else _rgb(chunks, geometry.output_frames)
    job = MediaJob(frames, waveform, target, metadata, stats,
                   raw_count=geometry.output_frames if defer_media else None)
    del chunks
    job.stats["vae_s"] = time.perf_counter() - started
    if defer_media:
        return job
    try:
        job.encode()
        job.probe()
        job.verify()
        job.publish()
    finally:
        job.cleanup()


def refine(profile, geometry, assets, latent_path, audio_path, context_path, output, seed, device, rank, world, *,
           engine=None, cache=None, stats=None, mapped=None, defer_media=False):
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

    if cache is not None and (world != 1 or device.type != "npu"):
        raise ValueError("Resident LTX requires a single Ascend rank")
    if defer_media and world != 1:
        raise ValueError("Deferred media requires a single LTX rank")
    _enable_sana(assets)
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
        capture = torch.load(latent_path, map_location="cpu", weights_only=True) if mapped is None else None
        waveform = torch.load(audio_path, map_location="cpu", weights_only=True)["audio"]
        check_shape(waveform, (1, 2, round(geometry.output_frames * AUDIO_RATE / FPS)), "H3 source waveform")
        if mapped is None:
            clean = _map_timed(profile, geometry, assets, capture["video"], device, cache, stats)
        else:
            if tuple(mapped.shape) != clean_shape or mapped.device != device:
                raise ValueError("Mapped H3 latent differs from the expected LTX shape or device")
            clean = mapped
        started = time.perf_counter()
        audio = encode_waveform(assets["ltx_audio_vae"], waveform, tuple(audio_shape), device, cache=cache)
        if stats is not None:
            synchronize(device)
            stats["audio_condition_s"] = time.perf_counter() - started
        del capture
        if cache is None or "core" not in cache:
            gc.collect()
            getattr(torch, device.type).empty_cache()
    else:
        clean = torch.empty(clean_shape, device=device, dtype=torch.bfloat16)
        audio = torch.empty(tuple(audio_shape), device=device, dtype=torch.bfloat16)
    if world > 1:
        for value in (clean, audio):
            dist.broadcast(value, src=0)

    engine = engine or Engine("python")
    placement = cache["placement"] if cache is not None else engine
    if device.type == "npu":
        from .ltx_npu import build_ltx
        options = {"sol_root": assets["sol_r5"], "engine": placement}
    else:
        from .cuda_backend import build_ltx
        options = {"sol_root": assets["sol_cuda"]}
    if cache is not None and "core" in cache:
        model, calls = cache["core"]
        calls.reset()
    else:
        model, calls = build_ltx(assets["ltx_transformer"], assets["ltx_lora"], device, world, **options)
        if cache is not None:
            cache["core"] = model, calls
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
    start = None

    def predict(i):
        nonlocal start
        calls.set_step(i, SOL_TAUS[i])
        synchronize(device)
        start = time.perf_counter()
        autocast = torch.autocast("npu", dtype=torch.bfloat16) if device.type == "npu" else nullcontext()
        with autocast, scheduled_blocks(engine, "ltx", model):
            vr, _ = denoiser(model, v, a, grid, i)
        return vr.denoised

    def update(i, prediction, fuse):
        nonlocal v
        if fuse:
            v = replace(v, latent=fuse_and_renoise(prediction, v.clean_latent, noiser.draws[0], LTX_SIGMAS[1]))
        else:
            v = _step_state(v, prediction, stepper, grid, i)
        check_shape(v.latent, tuple(v.clean_latent.shape), "denoised LTX video state")
        synchronize(device)
        timings.append(time.perf_counter() - start)

    try:
        engine.sample("ltx", len(SOL_TAUS), predict, update)
        route = calls.verify()
        final = check_shape(
            video_tools.patchifier.unpatchify(v.latent, video_tools.target_shape), clean_shape, "LTX final latent"
        )
    finally:
        close = getattr(calls, "close", None)
        if close is not None:
            close()
        del model, calls, close
    if cache is None:
        gc.collect()
        getattr(torch, device.type).empty_cache()
    if rank == 0:
        target = output / "video.mp4"
        if stats is not None:
            stats["ltx_s"] = sum(timings)
        metadata = {
            "steps": 3, "sigmas": LTX_SIGMAS, "taus": SOL_TAUS,
            "engine": engine.name, "block_cache": dict(placement.placement),
            "audio_frozen": True, "audio_sigma": 0.0,
            "mapper_weight": MAPPER_WEIGHT, "predicted_x0_weight": 1 - MAPPER_WEIGHT,
            "ltx_lora_strength": 0.8, "route": route, "seed": seed, "video_sha256": None,
            "frames": geometry.output_frames, "fps": FPS, "resolution": [WIDTH, HEIGHT],
            "step_seconds_rank0": timings,
        }
        job = decode_output(assets["ltx_video_vae"], final, waveform, generator, geometry, target, device,
                            cache=cache, stats=stats, metadata=metadata, defer_media=defer_media)
        if defer_media:
            return job
    if world > 1:
        dist.barrier()
