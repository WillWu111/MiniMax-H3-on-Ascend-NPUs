import unittest
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch is needed for LTX route tests")
class AscendSolTests(unittest.TestCase):
    def test_head_shards_keep_frame_specific_sol_routes(self):
        from h3_release.ltx_npu import SolCalls
        from h3_release.profiles import SOL_TAUS

        core = SimpleNamespace(transformer_blocks=[])
        config = {
            str(tokens): {str(tau): {} for tau in SOL_TAUS}
            for tokens in (16128, 44352)
        }
        for world in (1, 2, 4, 8):
            for tokens in (16128, 44352):
                with self.subTest(world=world, tokens=tokens):
                    backend = SimpleNamespace(_CONFIG=config, sol_attention=Mock(), _r5=Mock())
                    calls = SolCalls(core, backend, world)
                    heads = 32 // world
                    shard = torch.empty((1, tokens, heads, 128), device="meta", dtype=torch.bfloat16)
                    for index, tau in enumerate(SOL_TAUS):
                        calls.set_step(index, tau)
                        backend.sol_attention.reset_mock()
                        backend._r5.reset_mock()
                        calls.run_kernel(1, shard, shard, shard)
                        if world == 1:
                            backend.sol_attention.assert_called_once_with(shard, shard, shard, tau=tau)
                            backend._r5.assert_not_called()
                        elif tokens == 16128 and tau == 1.5:
                            backend.sol_attention.assert_called_once_with(shard, shard, shard, tau=tau, backend="r4")
                            backend._r5.assert_not_called()
                        else:
                            backend._r5.assert_called_once_with(shard, shard, shard, tau=tau, kernel="nzcent")
                            backend.sol_attention.assert_not_called()

    def test_wrong_shard_head_count_is_rejected(self):
        from h3_release.ltx_npu import SolCalls

        core = SimpleNamespace(transformer_blocks=[])
        for world in (1, 2, 4, 8):
            with self.subTest(world=world):
                calls = SolCalls(core, None, world)
                shard = torch.empty((1, 16128, 32 // world + 1, 128), device="meta", dtype=torch.bfloat16)
                with self.assertRaisesRegex(ValueError, "Unsupported SOL R5 kernel input"):
                    calls.run_kernel(1, shard, shard, shard)
