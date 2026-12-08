"""Prepare the original fixed post-connector LTX video/audio context."""

from pathlib import Path

from .runtime import check_shape, save_tensors


QUALITY_PROMPT = "4K, refined, high quality, cinematic detail, clean textures, natural motion."


def _check_contexts(contexts):
    import torch

    if set(contexts) != {"video", "audio"}:
        raise ValueError("Expected both post-connector LTX contexts")
    validated = {}
    for name, width in (("video", 4096), ("audio", 2048)):
        value = contexts[name].detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        validated[name] = check_shape(value, (1, 1024, width), f"LTX {name} context")
    return validated


def prepare_ltx_text(assets, source, output, device_kind):
    import torch

    if source is not None:
        packet = torch.load(source, weights_only=True, map_location="cpu")
        if packet.get("prompt") != QUALITY_PROMPT:
            raise ValueError("LTX cache must encode the fixed SOL quality prompt")
        contexts = _check_contexts(packet["contexts"])
        origin = "precomputed"
    else:
        if str(device_kind).startswith("npu"):
            import torch_npu  # Register Ascend before creating the device object.

        contexts = _encode(assets["ltx_gemma"], assets["ltx_transformer"], torch.device(device_kind))
        origin = "native BF16 Gemma and AV connector"
    save_tensors(output, {"prompt": QUALITY_PROMPT, "contexts": contexts, "source": origin})


def _encode(gemma, transformer, device):
    import torch
    from ltx_core.loader.registry import ModelRegistry
    from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder
    from ltx_core.text_encoders.gemma import (EMBEDDINGS_PROCESSOR_KEY_OPS, EmbeddingsProcessorConfigurator,
                                             GemmaTextEncoderConfigurator, get_gemma_ops, resolve_gemma_weight_paths)

    gemma, transformer = str(Path(gemma)), str(Path(transformer))
    registry = ModelRegistry(cache_models=False, cache_weights=False)
    keys, operations = get_gemma_ops(gemma)
    text_builder = SingleGPUModelBuilder(model_path=resolve_gemma_weight_paths(gemma),
                       model_class_configurator=GemmaTextEncoderConfigurator.with_gemma_model_path(gemma),
                       model_sd_ops=keys, module_ops=operations, registry=registry)
    av_builder = SingleGPUModelBuilder(model_path=(transformer, gemma),
                       model_class_configurator=EmbeddingsProcessorConfigurator.with_gemma_model_path(gemma),
                       model_sd_ops=EMBEDDINGS_PROCESSOR_KEY_OPS, registry=registry)
    with torch.inference_mode():
        text = text_builder.build(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        (states, mask), = text.encode([QUALITY_PROMPT])
        del text
        connector = av_builder.build(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        encoded = connector.process_hidden_states(states, mask)
        return _check_contexts({"video": encoded.video_encoding, "audio": encoded.audio_encoding})
