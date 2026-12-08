"""Prepare prompt-bound native H3 Qwen3VL text conditioning."""
import hashlib
import json
from pathlib import Path

from .runtime import check_shape, save_tensors


def _prompt_hash(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Prompt must be a nonempty string')
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def _validate(packet, prompt):
    import torch

    if not isinstance(packet, dict) or not {'prompt_embeds', 'text_token_tags'} <= packet.keys():
        raise ValueError('Expected H3 embeddings and text tags')
    emb, tags = packet['prompt_embeds'], packet['text_token_tags']
    if (not torch.is_tensor(emb) or emb.ndim != 3 or emb.shape[0] != 1 or emb.shape[1] == 0 or
            emb.shape[2] != 5120 or emb.dtype != torch.bfloat16):
        raise ValueError('Expected BF16 H3 embeddings [1,tokens,5120]')
    check_shape(emb, (1, emb.shape[1], 5120), 'H3 text embeddings')
    if (not torch.is_tensor(tags) or tags.ndim != 1 or len(tags) != emb.shape[1] or
            tags.dtype not in (torch.int32, torch.int64) or not bool((tags == 1).all())):
        raise ValueError('Expected one text-only integer tag per token')
    return {'prompt_embeds': emb.detach().cpu().contiguous(),
            'text_token_tags': tags.detach().cpu().long().contiguous(),
            'prompt_sha256': _prompt_hash(prompt)}


def _device(device_kind):
    import torch

    label = str(device_kind or 'cpu')
    if label.startswith('npu'):
        import torch_npu  # noqa: F401: register device type
    device = torch.device(label)
    if device.type not in ('cpu', 'cuda', 'npu'):
        raise ValueError('H3 text device must be cpu, cuda, or npu')
    return device


def encode_h3_text(model_root, prompt, target, device_kind='cpu'):
    """Encode exactly the supplied prompt, using historical hidden_states[50]."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    digest = _prompt_hash(prompt)
    device = _device(device_kind)
    model_root = str(model_root)
    processor = Qwen3VLProcessor.from_pretrained(model_root, subfolder='processor', local_files_only=True)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_root, subfolder='text_encoder', dtype=torch.bfloat16,
        local_files_only=True, attn_implementation='sdpa').eval().requires_grad_(False).to(device)
    ids = processor.tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids']
    if not ids:
        raise ValueError('The H3 tokenizer produced no tokens')
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mm = torch.tensor(processor.create_mm_token_type_ids([ids]), dtype=torch.long, device=device)
    with torch.inference_mode():
        result = encoder.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                               mm_token_type_ids=mm, use_cache=False, output_hidden_states=True)
        emb = result.hidden_states[50][0].to(dtype=torch.bfloat16, device='cpu').contiguous().unsqueeze(0)
    payload = _validate({'prompt_embeds': emb, 'text_token_tags': torch.ones(len(ids), dtype=torch.long)}, prompt)
    assert payload['prompt_sha256'] == digest
    save_tensors(target, payload)
    return Path(target)


def prepare_h3_text(prompt, assets, supplied_cache, target, device_kind='cpu'):
    """Copy a prompt-bound supplied cache, or encode and save a new one.

    Older caches may bind the prompt in adjacent ``conditioning.json`` with a
    payload SHA; both identities must match before using that sidecar.
    """
    import torch

    wanted = _prompt_hash(prompt)
    if supplied_cache is None:
        if 'h3_text_model' not in assets:
            raise ValueError('h3_text_model is required without a bound H3 text cache')
        return encode_h3_text(assets['h3_text_model'], prompt, target, device_kind)
    source = Path(supplied_cache)
    packet = torch.load(source, map_location='cpu', weights_only=True)
    embedded = packet.get('prompt_sha256') if isinstance(packet, dict) else None
    if embedded is None:
        candidates = [source.parent / 'conditioning.json', source.with_suffix('.json')]
        valid = False
        for sidecar in candidates:
            if sidecar.is_file():
                record = json.loads(sidecar.read_text())
                recorded_sha = record.get('payload_sha256')
                if (record.get('prompt_sha256') == wanted and recorded_sha == _sha(source) and
                        ('prompt' not in record or record['prompt'] == prompt)):
                    valid = True
                    break
        if not valid:
            raise ValueError('Supplied H3 cache lacks matching prompt and payload SHA')
    elif embedded != wanted:
        raise ValueError('Supplied H3 cache was encoded for another prompt')
    canonical = _validate(packet, prompt)
    if source.resolve() == Path(target).resolve():
        if embedded != wanted:
            raise ValueError('Use a new output path to bind the historical cache')
        return source
    save_tensors(target, canonical)
    return Path(target)
