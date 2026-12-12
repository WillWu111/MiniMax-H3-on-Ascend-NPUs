"""Format checks shared by the offline exporter and the asset resolver."""

import json
from pathlib import Path


PREMERGED_RECEIPT = 'merge_receipt.json'
TRANSFORMER_INDEX = 'diffusion_pytorch_model.safetensors.index.json'


def read_premerged_manifest(path):
    """Read a half-resolution export receipt without initializing PyTorch."""
    from .assets import CHECKPOINT_SHA256

    path = Path(path)
    try:
        receipt = json.loads((path / PREMERGED_RECEIPT).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read {path / PREMERGED_RECEIPT}: {exc}') from exc
    if (not isinstance(receipt, dict) or receipt.get('format') != 'ascend-h3-half-premerged'
            or receipt.get('schema') != 1 or receipt.get('blocks') != 50
            or type(receipt.get('student_merged')) is not bool):
        raise ValueError(f'Unsupported half-resolution export: {path}')
    expected = {'fasth3': CHECKPOINT_SHA256['fasth3']}
    if receipt['student_merged']:
        expected['half_student'] = CHECKPOINT_SHA256['half_student']
    if receipt.get('source_sha256') != expected:
        raise ValueError(f'Unexpected source checkpoint identities for {path}')
    for name in ('config.json', TRANSFORMER_INDEX):
        if not (path / name).is_file():
            raise ValueError(f'Incomplete half-resolution export, missing {path / name}')
    try:
        weight_map = json.loads((path / TRANSFORMER_INDEX).read_text(encoding='utf-8'))['weight_map']
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise ValueError(f'Invalid half-resolution export index: {path / TRANSFORMER_INDEX}') from exc
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f'Missing weight entries in {path / TRANSFORMER_INDEX}')
    for name in weight_map.values():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors'):
            raise ValueError(f'Invalid shard name in {path / TRANSFORMER_INDEX}: {name!r}')
    for name in set(weight_map.values()):
        if not (path / name).is_file():
            raise ValueError(f'Incomplete half-resolution export, missing {path / name}')
    return receipt
