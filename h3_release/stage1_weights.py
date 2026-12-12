"""Assemble and export the released stage-one weights on CPU."""
from __future__ import annotations

import errno
import gc
import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .merge_lora import PREMERGED_RECEIPT, TRANSFORMER_INDEX, read_premerged_manifest

_KEEP = tuple(i for i in range(50) if i not in {6, 7, 8, 9, 13, 15, 16, 22, 23, 26})
_HASH = {
    'third_fm': 'ef40c3917a1313be85f30993324710d5c78fb14480dc2fce9061d80af259a5a4',
    'third_student': '95c95a204a9c0984eb688df05b21ca92bfe3ff4f3cef91c847157c1c8693987e',
    'half_student': '5746d163490c249551f81cd4b586616414587a20ed6928069209e1e752e5a147',
    'fasth3': '42dc502a2078f166c396a1fa75f29728d1844363652d345d5ef3e2b444ed6470',
}
_FAST_HEADER = '38a57da46fb2c2710e9b926340f49baf5f813a287119de80f86b9d30684ab7f4'
_EXPECTED_MERGE = {
    'projections': 'c65ed08bd675aec7e22185620742ba8171f2d8ebb8f99a98bfd53a2e474bfd1b',
    'overlays': 'e920989a8fa07fbf5887dd36f9ee13928ea7d2d1269645658e8f41c32a90734b',
    'gates': '736eaab2cca02e446a2a99e6362d2d09356ea4f9ddd3933619305215d663ca94',
}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(path, expected=None):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(16 << 20), b''):
            h.update(part)
    after = path.stat()
    _check((before.st_ino, before.st_size, before.st_mtime_ns) ==
           (after.st_ino, after.st_size, after.st_mtime_ns), f'File changed while hashing: {path}')
    digest = h.hexdigest()
    _check(expected is None or digest == expected, f'Incorrect SHA256: {path}')
    return {'path': str(path), 'bytes': after.st_size, 'sha256': digest}


def _finite(t, name):
    _check(torch.is_tensor(t) and not t.is_meta and t.device.type == 'cpu', f'Invalid CPU tensor: {name}')
    for part in t.detach().reshape(-1).split(1 << 20):
        _check(bool(torch.isfinite(part).all()), f'Nonfinite tensor: {name}')


def _digest(h, name, tensor):
    x = tensor.detach().cpu().contiguous()
    h.update(name.encode() + b'\0')
    h.update(str((str(x.dtype), tuple(x.shape))).encode() + b'\0')
    raw = x.view(torch.uint8).reshape(-1).numpy()
    for i in range(0, raw.size, 16 << 20):
        h.update(memoryview(raw[i:i + (16 << 20)]))


def _fm_targets():
    roots = [f'transformer_blocks.{i}.attn' for i in range(50)]
    roots += [f'token_refiner.refiner_blocks.{i}.attn' for i in range(2)]
    return {f'{r}.{p}' for r in roots for p in ('to_q', 'to_k', 'to_v', 'to_out.0')}


def _fast_targets():
    suffixes = ('attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'ff.net.0.proj', 'ff.net.2')
    roots = [f'transformer_blocks.{i}' for i in range(50)]
    roots += [f'token_refiner.refiner_blocks.{i}' for i in range(2)]
    return {f'{r}.{s}' for r in roots for s in suffixes} | {
        f'transformer_blocks.{i}.adaln_proj.linear' for i in range(50)}


def _fast_header(path):
    with Path(path).open('rb') as f:
        prefix = f.read(8)
        _check(len(prefix) == 8, 'FastH3 header missing')
        size, = struct.unpack('<Q', prefix)
        _check(size == 106120, 'Unexpected FastH3 header length')
        raw = f.read(size)
    _check(hashlib.sha256(raw).hexdigest() == _FAST_HEADER, 'FastH3 header SHA mismatch')
    header = json.loads(raw)
    metadata = header.pop('__metadata__', {})
    expected = {'format': 'fastvideo-lora-v2', 'base_model': 'MiniMaxAI/MiniMax-H3',
                'base_revision': '9bfb6693f2cf6de171db46d1aa586f67d773a1da',
                'finetuned_model': 'FastVideo/FastVideo-FastH3-4-step-v1',
                'finetuned_revision': 'b790390377918066c5f5902ec6cc96e21a55926e',
                'rank': '64', 'low_rank_tensors': '724', 'diff_tensors': '82', 'set_weight_tensors': '50'}
    _check(all(metadata.get(k) == v for k, v in expected.items()), 'Wrong FastH3 metadata')
    factors = {f'{p}.lora_{side}.weight' for p in _fast_targets() for side in ('A', 'B')}
    gates = {f'transformer_blocks.{i}.attn.to_gate_compress.set_weight' for i in range(50)}
    diffs = set(header) - factors - gates
    _check(len(header) == 856 and factors | gates <= set(header) and len(diffs) == 82 and
           all(k.endswith(('.diff', '.diff_b')) for k in diffs) and
           all(v['dtype'] == 'BF16' for v in header.values()), 'Wrong FastH3 tensor partition')
    return metadata, factors, gates, diffs


class FrozenFastLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight, self.bias)


class OfficialGateLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype), None)


class StudentLinear(nn.Module):
    """Live unit-scale student factors; half mode casts input like the original runner."""
    def __init__(self, base, a, b, rank, cast_input):
        super().__init__()
        _check(isinstance(base, nn.Linear), 'Student target must be Linear')
        _check(a.dtype == b.dtype == torch.float32 and tuple(a.shape) == (rank, base.in_features)
               and tuple(b.shape) == (base.out_features, rank), 'Student factor shape/dtype mismatch')
        _finite(a, 'student A'); _finite(b, 'student B')
        self.base = base.requires_grad_(False)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.rank, self.alpha, self.scale = rank, rank, 1.0
        self.cast_input = cast_input
        self.lora_A = nn.Parameter(a.detach().clone(), requires_grad=False)
        self.lora_B = nn.Parameter(b.detach().clone(), requires_grad=False)

    def forward(self, x):
        if self.cast_input:
            x = x.to(self.base.weight.dtype)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return self.base(x) + delta * self.scale


def _merge(weight, a, b, rank, name):
    _check(weight.device.type == 'cpu' and weight.ndim == 2 and
           tuple(a.shape) == (rank, weight.shape[1]) and tuple(b.shape) == (weight.shape[0], rank),
           f'Invalid LoRA geometry: {name}')
    _finite(a, name + '.A'); _finite(b, name + '.B')
    af = a.float()
    with torch.no_grad():
        for start in range(0, weight.shape[0], 1024):
            end = min(start + 1024, weight.shape[0])
            result = weight[start:end].detach().float().clone()
            result.add_(b[start:end].float() @ af)
            _finite(result, name + '.result')
            cast = result.to(weight.dtype)
            _finite(cast, name + '.cast')
            weight[start:end].copy_(cast)


def _merge_linear(layer, a, b, rank, name):
    weight = layer.weight.detach().clone()
    _merge(weight, a, b, rank, name)
    layer.weight = nn.Parameter(weight, requires_grad=False)


def _gate_layer(model, compact):
    attn = model.transformer_blocks[compact].attn
    _check(attn.to_q.in_features == 5376 and attn.inner_dim == 7168, 'Gate geometry mismatch')
    with torch.device('meta'):
        gate = OfficialGateLinear(5376, 7168, bias=False, dtype=torch.float32)
    attn._modules['to_gate_compress'] = gate
    return gate


def _gate(model, compact, source):
    _check(source.dtype == torch.bfloat16 and tuple(source.shape) == (7168, 5376), 'Invalid FastH3 gate')
    _finite(source, f'gate {compact}')
    gate = _gate_layer(model, compact)
    gate.weight = nn.Parameter(source.float(), requires_grad=False)
    return gate.weight


def _factors(weights, suffix, expected, rank, model=None):
    keys = {f'{target}.lora_{side}{suffix}' for target in expected for side in ('A', 'B')}
    _check(set(weights) == keys, 'Student/FM tensor names or count mismatch')
    out = {}
    for target in sorted(expected):
        a, b = (weights[f'{target}.lora_{side}{suffix}'] for side in ('A', 'B'))
        _check(a.dtype == b.dtype == torch.float32 and a.ndim == b.ndim == 2 and
               a.shape[0] == b.shape[1] == rank, f'Invalid factor: {target}')
        _finite(a, target + '.A'); _finite(b, target + '.B')
        if model is not None:
            projection = model.get_submodule(target)
            _check(isinstance(projection, nn.Linear) and a.shape[1] == projection.in_features
                   and b.shape[0] == projection.out_features, f'Factor shape mismatch: {target}')
        out[target] = (a, b)
    return out


def _install(model, pairs, rank, cast_input):
    for name, (a, b) in pairs.items():
        parent, leaf = name.rsplit('.', 1)
        base = model.get_submodule(name)
        model.get_submodule(parent)._modules[leaf] = StudentLinear(base, a, b, rank, cast_input)


def _load_base(path, fm_pairs=None, *, premerged=False):
    from accelerate.utils import set_module_tensor_to_device
    from diffusers import MiniMaxH3Transformer3DModel
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
    from safetensors import safe_open
    path = Path(path)
    config_path = path / 'config.json'
    index_path = path / TRANSFORMER_INDEX
    config, index = json.loads(config_path.read_text()), json.loads(index_path.read_text())['weight_map']
    _check(config.get('num_layers') == 50, 'Raw transformer must contain 50 blocks')
    with torch.device('meta'):
        model = MiniMaxH3Transformer3DModel.from_config(config)
    if premerged:
        for target in _fast_targets():
            model.get_submodule(target).__class__ = FrozenFastLinear
        for i in range(50):
            _gate_layer(model, i)
    expected = model.state_dict()
    _check(set(index) == set(expected), 'Transformer state keys do not match model config')
    if fm_pairs is not None:
        for name, (a, b) in fm_pairs.items():
            layer = model.get_submodule(name)
            _check(isinstance(layer, nn.Linear) and a.shape[1] == layer.in_features and
                   b.shape[0] == layer.out_features, f'FM shape mismatch: {name}')
    shards = {}
    for key, filename in index.items():
        if fm_pairs is not None and key.startswith('transformer_blocks.'):
            block = int(key.split('.')[1])
            if block not in _KEEP:
                continue
        _check(Path(filename).name == filename, 'Unsafe shard filename')
        shards.setdefault(filename, []).append(key)
    loaded, merged = set(), set()
    for filename, names in sorted(shards.items()):
        with safe_open(str(path / filename), framework='pt', device='cpu') as src:
            if premerged:
                _check(set(src.keys()) == set(names), f'Unexpected premerged shard keys: {filename}')
            for key in names:
                value = src.get_tensor(key)
                if premerged:
                    _check(value.shape == expected[key].shape, f'Invalid premerged tensor shape: {key}')
                    _check(value.is_floating_point() == expected[key].is_floating_point(),
                           f'Invalid premerged tensor type: {key}')
                    if key.endswith('.attn.to_gate_compress.weight'):
                        _check(value.dtype == torch.float32, f'Invalid premerged gate dtype: {key}')
                target = key.removesuffix('.weight')
                if fm_pairs is not None and key.endswith('.weight') and target in fm_pairs:
                    value = value.clone()
                    _merge(value, *fm_pairs[target], 64, target)
                    merged.add(target)
                set_module_tensor_to_device(model, key, 'cpu', value=value, dtype=value.dtype)
                loaded.add(key)
    _check(len(loaded) == sum(map(len, shards.values())), 'Not all selected raw tensors loaded')
    if fm_pairs is not None:
        expected_merged = {n for n in fm_pairs if not n.startswith('transformer_blocks.') or
                           int(n.split('.')[1]) in _KEEP}
        _check(merged == expected_merged and len(merged) == 168, 'Wrong retained FM projection set')
        model.transformer_blocks = nn.ModuleList([model.transformer_blocks[i] for i in _KEEP])
        model.register_to_config(num_layers=40)
    model.rope = MiniMaxH3RotaryPosEmbed(model.config.rope_freq_dim, model.config.rope_theta)
    _check(not any(p.is_meta for _, p in list(model.named_parameters()) + list(model.named_buffers())),
           'A selected base tensor remains on meta device')
    model.eval().requires_grad_(False)
    return model, {'config': _identity(config_path), 'index': _identity(index_path),
                   'shard_files': sorted(shards), 'loaded_tensors': len(loaded),
                   'full_shard_sha256_verified': False, 'dtype_policy': 'preserve each source tensor dtype',
                   'retained_fm_projections': len(merged)}


def _load_fast_half_base(assets):
    from safetensors import safe_open

    if 'half_premerged' in assets:
        path = Path(assets['half_premerged'])
        manifest = read_premerged_manifest(path)
        _check(manifest.get('fast_merge_digests') == _EXPECTED_MERGE,
               'FastH3 export does not match the published merge receipt')
        _check(isinstance(manifest.get('fasth3_metadata'), dict), 'Missing FastH3 export metadata')
        model, base = _load_base(path, premerged=True)
        verified = {'half_premerged': _identity(path / PREMERGED_RECEIPT)}
        return model, base, verified, manifest

    _check(all(key in assets for key in ('h3_transformer', 'fasth3')), 'Missing raw FastH3 base assets')
    verified = {'fasth3': _identity(assets['fasth3'], _HASH['fasth3'])}
    _check(verified['fasth3']['bytes'] == 5339117712, 'FastH3 source size mismatch')
    fast_meta, fast_factors, fast_gates, fast_diffs = _fast_header(assets['fasth3'])
    model, base = _load_base(assets['h3_transformer'])
    _check(len(model.transformer_blocks) == 50, 'Unexpected assembled transformer block count')

    hashes = {key: hashlib.sha256() for key in ('projections', 'overlays', 'gates')}
    applied = set()
    with torch.no_grad(), safe_open(str(assets['fasth3']), framework='pt', device='cpu') as fast:
        for target in sorted(_fast_targets()):
            layer = model.get_submodule(target)
            _check(isinstance(layer, nn.Linear), f'FastH3 target is not Linear: {target}')
            ka, kb = f'{target}.lora_A.weight', f'{target}.lora_B.weight'
            a, b = fast.get_tensor(ka), fast.get_tensor(kb)
            _check(a.dtype == b.dtype == torch.bfloat16, 'FastH3 factor dtype mismatch')
            _merge_linear(layer, a, b, 64, target)
            layer.__class__ = FrozenFastLinear
            _digest(hashes['projections'], target + '.weight', layer.weight)
            applied.update((ka, kb))
        for key in sorted(fast_diffs):
            suffix, attr = ('.diff_b', 'bias') if key.endswith('.diff_b') else ('.diff', 'weight')
            target = key[:-len(suffix)]
            _check(attr != 'weight' or target not in _fast_targets(), 'FastH3 overlay overlaps LoRA')
            module = model.get_submodule(target)
            parameter = getattr(module, attr, None)
            delta = fast.get_tensor(key)
            _check(parameter is not None and parameter.shape == delta.shape, f'Overlay shape: {key}')
            _finite(delta, key)
            result = (parameter.detach().float() + delta.float()).to(parameter.dtype)
            _finite(result, key + '.result')
            setattr(module, attr, nn.Parameter(result, requires_grad=False))
            _digest(hashes['overlays'], target + '.' + attr, result)
            applied.add(key)
        for key in sorted(fast_gates):
            i = int(key.split('.')[1])
            gate = _gate(model, i, fast.get_tensor(key))
            _digest(hashes['gates'], f'transformer_blocks.{i}.attn.to_gate_compress.weight', gate)
            applied.add(key)
    _check(applied == fast_factors | fast_gates | fast_diffs, 'Incomplete FastH3 application')
    actual_hashes = {key: digest.hexdigest() for key, digest in hashes.items()}
    _check(actual_hashes == _EXPECTED_MERGE, 'FastH3 merged projection/overlay/gate digest differs from reference')
    return model, base, verified, {
        'format': 'ascend-h3-half-premerged', 'schema': 1, 'blocks': 50, 'student_merged': False,
        'source_sha256': {'fasth3': _HASH['fasth3']},
        'fast_merge_digests': actual_hashes, 'fasth3_metadata': fast_meta,
    }


def _half_student_factors(assets, model):
    _check('half_student' in assets, 'Missing the half_student adapter')
    path = assets['half_student']
    identity = _identity(path, _HASH['half_student'])
    packet = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
    meta = packet['metadata']
    _check(packet.get('kind') == 'weights' and packet.get('checkpoint_format_version') == 2 and
           meta.get('experiment_version') == 'fasth3_merged_existing_densefm6437_lora_frozengate_pdmd_gan_30533_v1' and
           meta.get('step') == meta.get('student_updates') == 50 and meta.get('original_fm_step') == 6437 and
           meta.get('rank') == meta.get('alpha') == 64 and meta.get('scale') == 1.0 and
           meta.get('trainable_factor_tensors') == 416 and meta.get('frozen_gate_tensors') == 50 and
           meta.get('fasth3_source_sha256') == _HASH['fasth3'] and
           meta.get('required_base') == 'original_h3_plus_official_fasth3_only_physical_merge' and
           meta.get('existing_fm_replacement') is True and meta.get('original_fm_physically_merged') is False,
           'Wrong half student checkpoint metadata')
    return _factors(packet['weights'], '.lowres_score.weight', _fm_targets(), 64, model), identity


def _write_transformer_shards(model, output, *, shard_bytes=2 << 30):
    from safetensors.torch import save_file

    state = model.state_dict()
    groups, pending, pending_bytes, total_bytes = [], {}, 0, 0
    for name in sorted(state):
        tensor = state[name]
        size = tensor.numel() * tensor.element_size()
        if pending and pending_bytes + size > shard_bytes:
            groups.append(pending)
            pending, pending_bytes = {}, 0
        pending[name] = tensor
        pending_bytes += size
        total_bytes += size
    if pending:
        groups.append(pending)
    weight_map = {}
    for number, tensors in enumerate(groups, start=1):
        name = f'diffusion_pytorch_model-{number:05d}-of-{len(groups):05d}.safetensors'
        save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, str(output / name),
                  metadata={'format': 'pt'})
        weight_map.update({key: name for key in tensors})
    index = {'metadata': {'total_size': total_bytes}, 'weight_map': weight_map}
    (output / TRANSFORMER_INDEX).write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')


def export_merged_half(assets, output, *, merge_student=True):
    """Write a self-contained FastH3 transformer export and return its receipt."""
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Export destination already exists: {output}')
    if merge_student:
        _check('half_student' in assets, 'Missing the half_student adapter')
    model, _, _, manifest = _load_fast_half_base(assets)
    _check(not manifest['student_merged'], 'The supplied FastH3 export already contains the student adapter')
    if merge_student:
        pairs, _ = _half_student_factors(assets, model)
        for target, (a, b) in pairs.items():
            _merge_linear(model.get_submodule(target), a, b, 64, target)
        manifest = {
            **manifest, 'student_merged': True,
            'source_sha256': {**manifest['source_sha256'], 'half_student': _HASH['half_student']},
        }
    base_path = Path(assets.get('half_premerged') or assets['h3_transformer'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'weights'
        staging.mkdir()
        shutil.copyfile(base_path / 'config.json', staging / 'config.json')
        _write_transformer_shards(model, staging)
        receipt = json.dumps(manifest, indent=2, sort_keys=True) + '\n'
        (staging / PREMERGED_RECEIPT).write_text(receipt, encoding='utf-8')
        read_premerged_manifest(staging)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Export destination already exists: {output}')
        try:
            staging.rename(output)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            raise FileExistsError(f'Export destination already exists: {output}') from exc
    return manifest


def _load_third_stage1(assets):
    from safetensors.torch import load_file

    required = ('h3_transformer', 'third_fm', 'third_student')
    _check(all(key in assets for key in required), 'Missing stage-one asset')
    verified = {key: _identity(assets[key], _HASH[key]) for key in required if key in _HASH}
    # The pinned historical checkpoint contains pickle metadata; verify SHA first.
    packet = torch.load(str(assets['third_fm']), map_location='cpu', weights_only=False, mmap=True)
    _check(packet['metadata']['step'] == 4000, 'Not third-resolution FM4000')
    fm = _factors(packet['weights'], '.lowres_score.weight', _fm_targets(), 64)
    model, base = _load_base(assets['h3_transformer'], fm)
    del packet, fm
    gc.collect()
    raw = load_file(str(assets['third_student']), device='cpu')
    _check(len(raw) == 504 and all(k.startswith('transformer.') and k.endswith('.weight') for k in raw),
           'Unexpected third student payload')
    factors = {k.removeprefix('transformer.').removesuffix('.weight'): v for k, v in raw.items()}
    projections = ('attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'ff.net.0.proj', 'ff.net.2')
    roots = [f'transformer_blocks.{i}' for i in range(40)]
    roots += [f'token_refiner.refiner_blocks.{i}' for i in range(2)]
    targets = {f'{root}.{projection}' for root in roots for projection in projections}
    pairs = _factors(factors, '', targets, 128, model)
    _check(len(pairs) == 252, 'Third student must contain exactly 252 factor pairs')
    _check(sum(x.numel() for x in factors.values()) == 558759936, 'Third student parameter count mismatch')
    _install(model, pairs, 128, False)
    detail = {'fm_physically_merged': True, 'fm_step': 4000, 'student_step': 200,
              'student_rank': 128, 'retained_original_block_ids': list(_KEEP),
              'student_factor_pairs': 252, 'attention': 'dense',
              'fasth3_applied': False, 'gates_attached': 0}
    return model, base, verified, detail


def load_stage1_transformer(profile, assets, *, quantize=False):
    """Return the frozen CPU transformer and a receipt for its source weights."""
    name = profile.name
    _check(name in ('third', 'half'), 'Unknown stage-one profile')
    count = 40 if name == 'third' else 50
    _check(profile.blocks == count, f'Expected {count} blocks for {name}')
    student_merged = False
    if name == 'third':
        model, base, verified, detail = _load_third_stage1(assets)
    else:
        if quantize and 'half_premerged' in assets:
            _check(not read_premerged_manifest(assets['half_premerged'])['student_merged'],
                   'H3 W8A8 needs the separate student adapter; use a FastH3-only export or --no-quantize')
        model, base, verified, manifest = _load_fast_half_base(assets)
        student_merged = manifest['student_merged']
        if not student_merged:
            pairs, verified['half_student'] = _half_student_factors(assets, model)
            _install(model, pairs, 64, True)
        detail = {'fasth3_physically_merged': True, 'fast_merge_digests': manifest['fast_merge_digests'],
                  'official_gates_attached': 50, 'student_step': 50, 'student_rank': 64,
                  'fm_original_step': 6437, 'student_factors_physically_merged': student_merged,
                  'offline_export_loaded': 'half_premerged' in assets}
    _check(len(model.transformer_blocks) == count, 'Unexpected assembled transformer block count')
    model.eval().requires_grad_(False)
    receipt = {'profile': name, 'assets': verified, 'base': base, 'detail': detail,
               'attention_processor_installed': False, 'real_device_forward_validated': False,
               'quality_validated': False,
               'student_wrapper': None if student_merged else
               'StudentLinear: base + low-rank delta, preserve explicitly in quantization'}
    if name == 'half':
        receipt['fasth3_metadata'] = manifest['fasth3_metadata']
    return model, receipt
