from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from h3_release.assets import CHECKPOINT_SHA256
from h3_release.merge_lora import PREMERGED_RECEIPT, TRANSFORMER_INDEX, read_premerged_manifest


def _receipt(student_merged=False):
    sources = {'fasth3': CHECKPOINT_SHA256['fasth3']}
    if student_merged:
        sources['half_student'] = CHECKPOINT_SHA256['half_student']
    return {'format': 'ascend-h3-half-premerged', 'schema': 1, 'blocks': 50,
            'student_merged': student_merged, 'source_sha256': sources, 'fasth3_metadata': {}}


class PremergedReceiptTests(unittest.TestCase):
    def test_source_pins_and_shard_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / PREMERGED_RECEIPT
            index = root / TRANSFORMER_INDEX
            (root / 'config.json').write_text('{}', encoding='utf-8')
            (root / 'part.safetensors').touch()
            index.write_text(json.dumps({'weight_map': {'weight': 'part.safetensors'}}), encoding='utf-8')
            for student_merged in (False, True):
                receipt.write_text(json.dumps(_receipt(student_merged)), encoding='utf-8')
                self.assertEqual(read_premerged_manifest(root)['student_merged'], student_merged)

            bad_receipt = _receipt(True)
            del bad_receipt['source_sha256']['half_student']
            receipt.write_text(json.dumps(bad_receipt), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'source checkpoint identities'):
                read_premerged_manifest(root)

            receipt.write_text(json.dumps(_receipt()), encoding='utf-8')
            index.write_text(json.dumps({'weight_map': {'weight': '../part.safetensors'}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Invalid shard name'):
                read_premerged_manifest(root)
            index.write_text(json.dumps({'weight_map': {'weight': 'missing.safetensors'}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Incomplete half-resolution export'):
                read_premerged_manifest(root)


@unittest.skipUnless(all(find_spec(name) for name in ('torch', 'safetensors', 'accelerate')),
                     'PyTorch, Safetensors, and Accelerate are needed for export tests')
class PremergedExportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn
        from h3_release import stage1_weights as weights

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Module()
                self.attn.to_q = nn.Linear(2, 2)

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(rope_freq_dim=2, rope_theta=4)
                self.transformer_blocks = nn.ModuleList(Block() for _ in range(50))

            @classmethod
            def from_config(cls, config):
                assert config['num_layers'] == 50
                return cls()

        def install_gate(model, block):
            with torch.device('meta'):
                gate = weights.OfficialGateLinear(2, 2, bias=False, dtype=torch.float32)
            model.transformer_blocks[block].attn.to_gate_compress = gate
            return gate

        self.torch, self.weights = torch, weights
        self.profile = SimpleNamespace(name='half', blocks=50)
        self.target = 'transformer_blocks.0.attn.to_q'
        self.model = Transformer()
        with torch.no_grad():
            for i, block in enumerate(self.model.transformer_blocks):
                block.attn.to_q.__class__ = weights.FrozenFastLinear
                block.attn.to_q.weight.fill_(2)
                gate = install_gate(self.model, i)
                gate.weight = nn.Parameter(torch.full((2, 2), 3.0), requires_grad=False)
        self.base_weight = self.model.get_submodule(self.target).weight.detach().clone()
        a, b = torch.zeros(64, 2), torch.zeros(2, 64)
        a[0] = torch.tensor([1.0, 2.0])
        b[:, 0] = torch.tensor([3.0, 4.0])
        student = ({self.target: (a, b)}, {'sha256': CHECKPOINT_SHA256['half_student']})
        self.expected_weight = self.base_weight + b @ a
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / 'raw'
        self.source.mkdir()
        (self.source / 'config.json').write_text(json.dumps({'num_layers': 50}), encoding='utf-8')
        self.manifest = {**_receipt(), 'fast_merge_digests': weights._EXPECTED_MERGE}

        diffusers = ModuleType('diffusers')
        diffusers.MiniMaxH3Transformer3DModel = Transformer
        transformer = ModuleType('diffusers.models.transformers.transformer_minimax_h3')
        transformer.MiniMaxH3RotaryPosEmbed = lambda *args: nn.Identity()
        self.enterContext(patch.dict(sys.modules, {diffusers.__name__: diffusers, transformer.__name__: transformer}))
        self.enterContext(patch.object(weights, '_gate_layer', side_effect=install_gate))
        self.enterContext(patch.object(weights, '_fast_targets', return_value={self.target}))
        self.enterContext(patch.object(weights, '_half_student_factors', return_value=student))

    def export_base(self, output):
        weights = self.weights
        with patch.object(weights, '_load_fast_half_base', return_value=(self.model, {}, {}, self.manifest)):
            weights.export_merged_half({'h3_transformer': self.source}, output, merge_student=False)

    def test_raw_overlay_digest_uses_the_merged_parameter(self):
        weights, torch = self.weights, self.torch
        layer = self.model.get_submodule(self.target)
        old_bias = layer.bias
        source_bias = old_bias.detach().clone()
        overlay = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        merged_bias = source_bias + overlay.float()
        tensors = {
            f'{self.target}.lora_A.weight': torch.zeros(64, 2, dtype=torch.bfloat16),
            f'{self.target}.lora_B.weight': torch.zeros(2, 64, dtype=torch.bfloat16),
            f'{self.target}.diff_b': overlay,
        }
        factors = {key for key in tensors if '.lora_' in key}
        overlays = set(tensors) - factors
        digests = {key: hashlib.sha256() for key in ('projections', 'overlays', 'gates')}
        weights._digest(digests['projections'], self.target + '.weight', layer.weight)
        weights._digest(digests['overlays'], self.target + '.bias', merged_bias)
        reference = {key: digest.hexdigest() for key, digest in digests.items()}
        fake_archive = SimpleNamespace(get_tensor=tensors.__getitem__)
        with patch('safetensors.safe_open', return_value=nullcontext(fake_archive)), \
             patch.object(weights, '_identity', return_value={'bytes': 5339117712}), \
             patch.object(weights, '_fast_header', return_value=({}, factors, set(), overlays)), \
             patch.object(weights, '_load_base', return_value=(self.model, {})), \
             patch.object(weights, '_EXPECTED_MERGE', reference):
            _, _, _, receipt = weights._load_fast_half_base(
                {'h3_transformer': self.source, 'fasth3': self.root / 'fast.safetensors'})
        self.assertEqual(receipt['fast_merge_digests'], reference)
        torch.testing.assert_close(layer.bias, merged_bias)
        torch.testing.assert_close(old_bias, source_bias)

    def test_round_trip_keeps_gate_and_optional_student(self):
        weights, torch = self.weights, self.torch
        base, fused = self.root / 'base', self.root / 'fused'
        write_shards = weights._write_transformer_shards
        with patch.object(weights, '_write_transformer_shards',
                          side_effect=lambda model, output: write_shards(model, output, shard_bytes=256)):
            self.export_base(base)
            self.assertGreater(len(list(base.glob('*.safetensors'))), 1)
            source_bytes = {file.name: file.read_bytes() for file in base.iterdir()}
            assets = {'half_premerged': base, 'half_student': 'pinned_student'}
            live, live_receipt = weights.load_stage1_transformer(self.profile, assets, quantize=True)
            weights.export_merged_half(assets, fused)
        self.assertEqual({file.name: file.read_bytes() for file in base.iterdir()}, source_bytes)
        loaded, receipt = weights.load_stage1_transformer(self.profile, {'half_premerged': fused})
        live_linear, fused_linear = live.get_submodule(self.target), loaded.get_submodule(self.target)
        self.assertIsInstance(live_linear, weights.StudentLinear)
        self.assertIsInstance(fused_linear, weights.FrozenFastLinear)
        self.assertFalse(live_receipt['detail']['student_factors_physically_merged'])
        self.assertTrue(receipt['detail']['student_factors_physically_merged'])
        self.assertTrue(receipt['detail']['offline_export_loaded'])
        torch.testing.assert_close(fused_linear.weight, self.expected_weight)
        x = torch.tensor([[2.0, 3.0]])
        torch.testing.assert_close(live_linear(x), fused_linear(x))
        gate = loaded.transformer_blocks[49].attn.to_gate_compress
        self.assertIsInstance(gate, weights.OfficialGateLinear)
        torch.testing.assert_close(gate.weight, torch.full((2, 2), 3.0))
        with self.assertRaisesRegex(ValueError, 'W8A8 needs the separate student adapter'):
            weights.load_stage1_transformer(self.profile, {'half_premerged': fused}, quantize=True)

    def test_serialization_and_concurrent_publication(self):
        weights = self.weights
        existing, output = self.root / 'reference', self.root / 'shared'
        self.export_base(existing)
        barrier = Barrier(2, timeout=10)
        writer = weights._write_transformer_shards

        def synchronized_writer(model, directory):
            writer(model, directory)
            barrier.wait()

        def contender():
            try:
                weights.export_merged_half({'h3_transformer': self.source}, output, merge_student=False)
            except FileExistsError:
                return False
            return True

        with patch.object(weights, '_write_transformer_shards', side_effect=synchronized_writer), \
             patch.object(weights, '_load_fast_half_base', return_value=(self.model, {}, {}, self.manifest)), \
             ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(contender) for _ in range(2)]
            self.assertEqual(sorted(future.result() for future in futures), [False, True])
        self.assertFalse(list(self.root.glob('.shared-*')))
        self.assertEqual({file.name: file.read_bytes() for file in existing.iterdir()},
                         {file.name: file.read_bytes() for file in output.iterdir()})

    def test_failed_export_does_not_publish(self):
        weights = self.weights
        output = self.root / 'failed'
        with patch.object(weights, '_write_transformer_shards', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.export_base(output)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob('.failed-*')))
