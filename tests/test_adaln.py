"""CPU checks for the shared H3 AdaLN cache and its Stage 1 entry points."""

from importlib.util import find_spec
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def small_h3(blocks):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 36, dtype=torch.bfloat16)
            self.input_dtypes = []

        def forward(self, embedding):
            self.input_dtypes.append(embedding.dtype)
            return self.linear(F.silu(embedding).to(self.linear.weight.dtype)).reshape(-1, 12).chunk(6, dim=-1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.adaln_proj = Projection()

        def forward(self, embedding):
            return self.adaln_proj(embedding)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_proj = nn.Unflatten(0, (-1, 1))
            self.time_embedder = nn.Linear(1, 4)
            self.transformer_blocks = nn.ModuleList(Block() for _ in range(blocks))
            self.norm_out = nn.Module()
            self.norm_out.linear = nn.Linear(4, 4, dtype=torch.bfloat16)

        def forward(self, *, timestep, hidden_states, audio_hidden_states, **_inputs):
            embedding = self.time_embedder(self.time_proj(timestep))
            for block in self.transformer_blocks:
                block(embedding)
            linear = self.norm_out.linear
            dtype = next(chain(linear.parameters(), linear.buffers())).dtype
            linear(F.silu(embedding).to(dtype))
            return torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states)

    return Model().eval()


@unittest.skipUnless(find_spec("torch"), "PyTorch is needed for AdaLN contract tests")
class AdaLNTests(unittest.TestCase):
    def test_cached_projections_match_both_block_input_precisions(self):
        import torch
        from torch.nn import functional as F
        from h3_release.adaln import AdaLNCache
        from h3_release.npu.placement import _cast_block_inputs

        times = (torch.tensor([0.0]), torch.tensor([0.121, 0.315]), torch.tensor([0.504, 0.998]))
        for rounded in (False, True):
            with self.subTest(rounded=rounded), torch.inference_mode():
                model = small_h3(2)
                originals = [block.adaln_proj for block in model.transformer_blocks]
                final = model.norm_out.linear
                if rounded:
                    for block in model.transformer_blocks:
                        _cast_block_inputs(block)
                references = []
                for time in times:
                    embedding = model.time_embedder(model.time_proj(time))
                    final_input = F.silu(embedding).to(final.weight.dtype)
                    references.append(([block(embedding) for block in model.transformer_blocks],
                                       final_input, final(final_input)))
                cache = AdaLNCache(model, "cpu", times, rounded_block_inputs=rounded)
                self.assertEqual(cache.projection_count, 3)
                dtype = torch.bfloat16 if rounded else torch.float32
                for original in originals:
                    self.assertEqual(original.input_dtypes, [dtype] * (2 * len(times)))
                for i, time in enumerate(times):
                    embedding = model.time_embedder(model.time_proj(time))
                    expected_blocks, final_input, expected_final = references[i]
                    with cache.step(i, time):
                        for block, expected in zip(model.transformer_blocks, expected_blocks, strict=True):
                            torch.testing.assert_close(block(embedding), expected, rtol=0, atol=0)
                        torch.testing.assert_close(model.norm_out.linear(final_input), expected_final, rtol=0, atol=0)
                for original in originals:
                    self.assertEqual(len(original.input_dtypes), 2 * len(times))

    def test_cache_rejects_stale_schedule_and_resets_after_failure(self):
        import torch
        from h3_release.adaln import AdaLNCache

        model = small_h3(1)
        timestep = torch.tensor([0.121, 0.315])
        cache = AdaLNCache(model, "cpu", (timestep,))
        inputs = {"timestep": timestep, "hidden_states": torch.ones(1), "audio_hidden_states": torch.zeros(1)}
        with self.assertRaisesRegex(ValueError, "differ from the AdaLN cache"):
            with cache.step(0, timestep.flip(0)):
                self.fail("accepted out-of-order timestep rows")
        with self.assertRaisesRegex(RuntimeError, "exactly once"):
            with cache.step(0, timestep):
                pass
        with self.assertRaisesRegex(OSError, "interrupted forward"):
            with cache.step(0, timestep):
                model.transformer_blocks[0](None)
                raise OSError("interrupted forward")
        with self.assertRaisesRegex(RuntimeError, "Select the H3 AdaLN timestep"):
            model(**inputs)

        other_model = small_h3(1)
        other_cache = AdaLNCache(other_model, "cpu", (timestep,))
        with cache.step(0, timestep):
            with self.assertRaisesRegex(RuntimeError, "Select the H3 AdaLN timestep"):
                other_model(**inputs)
            with other_cache.step(0, timestep):
                other_model(**inputs)
            model(**inputs)

    def test_stage1_dispatch_uses_cache_on_every_backend_branch(self):
        import torch
        from h3_release import adaln, stage1
        from h3_release.adaln import AdaLNCache
        from h3_release.npu.placement import H3Placement, _cast_block_inputs
        from h3_release.profiles import validate_route

        def prepare_npu(model, _device, steps, world, *, quantize, precompute_adaln):
            cache = None
            if world > 1:
                for block in model.transformer_blocks:
                    _cast_block_inputs(block)
            if precompute_adaln:
                cache = AdaLNCache(model, "cpu", [row["timestep"] for row in steps], rounded_block_inputs=world > 1)
            return H3Placement(model, torch.device("cpu"), len(steps), cache, int(quantize), 0, False)

        routes = [("third", backend, 1) for backend in ("cuda", "npu")]
        routes.extend(("half", backend, world) for backend in ("cuda", "npu") for world in (1, 4))
        for name, backend, world in routes:
            for precompute in (None, False):
                with self.subTest(name=name, backend=backend, world=world, precompute=precompute):
                    profile, _ = validate_route(name, backend, world, 124)
                    model = small_h3(profile.blocks)
                    shape = (1, 24, 1, 2, 2)
                    geometry = SimpleNamespace(h3_audio=1, input_frames=124, video_shape=lambda _profile: shape)
                    request = object.__new__(stage1.PackedRequest)
                    request.layout = {"audio_indices": torch.tensor([1, 2])}
                    request.embedding = torch.zeros(1, 1, 5120, dtype=torch.bfloat16)
                    request.grid, request.prefix, request.length = (1, 1, 1), (1, 2), 4
                    grids = [torch.tensor(values) for values in (profile.video_sigmas, profile.audio_sigmas)]
                    latents = torch.zeros(shape), torch.zeros(2, 32, 1)
                    audit = Mock()
                    with (
                        patch.object(stage1, "PackedRequest", return_value=request),
                        patch.object(stage1, "initial_states", return_value=latents),
                        patch.object(stage1, "noise_schedule", return_value=grids),
                        patch.object(stage1, "offload_transformer_blocks"),
                        patch.object(stage1, "synchronize"),
                        patch.object(stage1, "save_tensors"),
                        patch.object(stage1, "write_json") as receipt,
                        patch.object(adaln, "AdaLNCache", side_effect=lambda model, _, values: AdaLNCache(model, "cpu", values)),
                        patch("torch.load", return_value={}),
                        patch("torch.distributed.barrier"),
                        patch("h3_release.h3_dense.DenseCalls", return_value=audit),
                        patch("h3_release.npu_backend.install_vsa", return_value=audit),
                        patch("h3_release.npu_backend.prepare_h3", side_effect=prepare_npu),
                        patch("h3_release.cuda_backend.install_vsa", return_value=audit),
                        patch("h3_release.stage1_weights.load_stage1_transformer", return_value=(model, {})),
                    ):
                        stage1.generate(profile, geometry, {"vsa_v3": Path("vsa")}, Path("text.pt"), Path("out"),
                                        42, SimpleNamespace(type=backend), 0, world, precompute_adaln=precompute)
                    audit.verify.assert_called_once_with()
                    placement = receipt.call_args.args[1]["placement"]
                    self.assertEqual(placement["precompute_adaln"], precompute is None)
                    self.assertEqual(placement["adaln_cached_projections"], profile.blocks + 1 if precompute is None else 0)
                    self.assertEqual(placement["steps_completed"], profile.steps)


if __name__ == "__main__":
    unittest.main()
