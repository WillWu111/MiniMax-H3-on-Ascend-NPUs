"""Decode the generated H3 audio latent with its original H3 audio VAE."""
from pathlib import Path

from .runtime import check_shape, save_tensors


def decode_h3_audio(vae_path, h3_latents_path, target, geometry, device):
    import torch

    device = torch.device(device)
    packet = torch.load(h3_latents_path, map_location='cpu', weights_only=True)
    if not isinstance(packet, dict) or 'audio' not in packet:
        raise ValueError('H3 latents must contain generated audio')
    latent = check_shape(packet['audio'], (2, 32, geometry.h3_audio), 'H3 audio latent')
    model = load_audio_decoder(vae_path, device)
    audio = decode_audio(model, latent, geometry, device)
    save_tensors(target, {'audio': audio})
    return Path(target)


def load_audio_decoder(vae_path, device):
    import torch
    from diffusers import AutoencoderKLMiniMaxH3Audio

    model, loading = AutoencoderKLMiniMaxH3Audio.from_pretrained(
        str(vae_path), torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError('H3 audio VAE did not load strictly')
    if int(model.config.sampling_rate) != 32000 or int(model.hop_length) != 800:
        raise ValueError('Unexpected H3 audio VAE sample rate or hop length')
    model.eval().requires_grad_(False).to(device)
    return model


def decode_audio(model, latent, geometry, device):
    import torch

    mean = torch.tensor(model.config.latents_mean, device=device).reshape(1, -1, 1)
    std = torch.tensor(model.config.latents_std, device=device).reshape(1, -1, 1)
    if tuple(mean.shape) != (1, 32, 1) or tuple(std.shape) != (1, 32, 1) or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()):
        raise ValueError('Invalid H3 audio normalization')
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        decoded = model.decode(latent.to(device).float() * std + mean, return_dict=False)[0]
    expected_native = geometry.h3_audio * 800
    native = check_shape(decoded, (2, 1, expected_native), 'H3 decoded audio').float().permute(1, 0, 2)
    samples = round(geometry.output_frames * 32000 / 24)
    if samples > expected_native:
        raise ValueError('H3 audio decoder output is shorter than requested video duration')
    audio = native[..., :samples].clamp(-1, 1).cpu().contiguous()
    check_shape(audio, (1, 2, samples), 'H3 delivered audio')
    return audio
