"""CPU contracts for the Ascend H3 distributed route and AdaLN switches."""

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is needed for NPU contract tests")
class NpuParallelTests(unittest.TestCase):
    def test_split_pads_an_empty_tail_rank(self):
        import torch
        from h3_release.npu.attention import PackedSequence

        sequence = PackedSequence((3, 4), (2, 2, 3), 8, 7, None)
        rows = torch.arange(sequence.tokens).unsqueeze(0)
        torch.testing.assert_close(sequence.split(rows, 1), rows.new_zeros((1, 3)))

    def test_native_route_accepts_all_shards(self):
        from h3_release.npu import attention

        for world in (2, 4, 8):
            for frames, grid in attention._HALF_GRIDS.items():
                with self.subTest(world=world, frames=frames):
                    blocks = [
                        SimpleNamespace(attn=Mock(heads=56, to_gate_compress=True)) for _ in range(50)
                    ]
                    model = SimpleNamespace(
                        transformer_blocks=blocks, token_refiner=SimpleNamespace(refiner_blocks=[])
                    )
                    auto, explicit = Mock(), Mock()
                    backend = SimpleNamespace(KERNEL="original")
                    prefix = (103, 414)
                    with (
                        patch.dict(sys.modules, {"torch_npu": Mock()}),
                        patch.object(attention.torch, "device", return_value=SimpleNamespace(type="npu")),
                        patch.object(attention.torch, "npu", Mock(), create=True),
                        patch.object(attention, "_load_v3", return_value=(auto, explicit, backend)),
                        patch.object(attention.PackedSequence, "install_hooks") as hooks,
                        patch.object(attention.dist, "is_initialized", return_value=True),
                        patch.object(attention.dist, "get_world_size", return_value=world),
                        patch.object(attention.dist, "get_backend", return_value="hccl"),
                        patch.object(attention.dist, "get_rank", return_value=world - 1),
                    ):
                        route = attention.install_vsa(model, frames, grid, prefix, "npu:0", world)
                        hooks.assert_called_once_with(model)
                    paired = frames == 345
                    page = "paired64" if paired else "direct"
                    self.assertEqual(route.route, f"v3_h{56 // world}_head_{page}")
                    self.assertEqual(route.sequence.rank, world - 1)
                    result = route.processors[0].kernel(1, 2, 3, 4)
                    explicit.forward.assert_called_once_with(
                        1, 2, 3, 4, prefix, grid, group=2, prefix_fa=True,
                        options={"route_layout": "TND", "route_joint": paired,
                                 "route_stack_tiles": 2 if paired else 4},
                        page=page,
                    )
                    self.assertIs(result, explicit.forward.return_value)
                    self.assertEqual(backend.KERNEL, "original")

    def test_cached_block_and_final_adaln_follow_input_precision(self):
        import torch
        from torch import nn
        from torch.nn import functional
        from h3_release.npu.placement import _cache_adaln

        class AdaProjection(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 8, dtype=torch.bfloat16)

            def forward(self, embedding):
                return self.linear(functional.silu(embedding).to(self.linear.weight.dtype)).chunk(2, dim=-1)

        for rounded in (False, True):
            with self.subTest(rounded=rounded), torch.inference_mode():
                projection = AdaProjection()
                final = nn.Linear(4, 4, dtype=torch.bfloat16)
                block = SimpleNamespace(adaln_proj=projection)
                norm = SimpleNamespace(linear=final)
                model = SimpleNamespace(
                    time_proj=nn.Unflatten(0, (2, 1)), time_embedder=nn.Linear(1, 4),
                    transformer_blocks=[block], norm_out=norm,
                )
                times = (torch.tensor([0.121, 0.315]), torch.tensor([0.504, 0.998]))
                clock = [None]
                _cache_adaln(model, "cpu", times, clock, rounded_block_inputs=rounded)
                for idx, time in enumerate(times):
                    clock[0] = idx
                    embedding = model.time_embedder(model.time_proj(time))
                    block_input = embedding.bfloat16().float() if rounded else embedding
                    for actual, expected in zip(block.adaln_proj(block_input), projection(block_input)):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    torch.testing.assert_close(
                        norm.linear(embedding), final(functional.silu(embedding).bfloat16()), atol=0, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
