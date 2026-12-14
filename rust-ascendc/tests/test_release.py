from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from h3_release.assets import read_assets
from h3_release.cli import describe, make_parser, prepare_text, start
from h3_release.engine import Engine
from h3_release.profiles import GEOMETRIES, LTX_SIGMAS, PROFILES, SUPPORTED_DEVICE_COUNTS, validate_route


class RecipeTests(unittest.TestCase):
    def test_third_is_dense_two_steps(self):
        for backend in ("cuda", "npu"):
            profile, geometry = validate_route("third", backend, 1, 124)
            result = describe(profile, geometry, backend, 1)
            self.assertEqual(result["h3"]["attention"], "dense")
            self.assertEqual(result["h3"]["steps"], 2)
            self.assertEqual(result["h3"]["blocks"], 40)
            self.assertEqual(result["h3"]["checkpoint_student_updates"], 200)
            self.assertEqual(result["h3"]["resolution"], [448, 256])
            self.assertEqual(profile.video_sigmas, (1.0, 0.8, 0.0))
            self.assertEqual(profile.audio_sigmas, (1.0, 6 / 7, 0.0))
            self.assertEqual(geometry.video_shape(profile), (1, 24, 37, 16, 28))
            self.assertEqual(geometry.output_frames, 121)

    def test_half_supports_all_device_counts_and_both_lengths(self):
        for backend in ("cuda", "npu"):
            for frames, latent_frames in ((124, 37), (345, 102)):
                for count in (1, 2, 4, 8):
                    with self.subTest(backend=backend, frames=frames, count=count):
                        profile, geometry = validate_route("half", backend, count, frames)
                        result = describe(profile, geometry, backend, count)
                        self.assertIn("VSA", result["h3"]["attention"])
                        self.assertEqual((profile.blocks, profile.student_updates, profile.steps), (50, 50, 4))
                        self.assertEqual(geometry.video_shape(profile), (1, 24, latent_frames, 24, 42))
                        self.assertEqual(result["ltx"]["mapper_weight"], 0.4)
                        self.assertEqual(result["ltx"]["predicted_x0_weight"], 0.6)
                        self.assertEqual(result["ltx"]["sigmas"], LTX_SIGMAS)
                        self.assertTrue(result["ltx"]["audio_frozen"])
                        self.assertEqual(result["ltx"]["audio_sigma"], 0.0)
                        active = backend == "npu" and count > 1
                        self.assertEqual(result["h3"]["optimizations"],
                                         {"quantize": active, "precompute_adaln": active})

    def test_reject_third_multi_device_or_long_route(self):
        for backend in ("cuda", "npu"):
            for count in (2, 4, 8):
                with self.assertRaises(ValueError):
                    validate_route("third", backend, count, 124)
            with self.assertRaises(ValueError):
                validate_route("third", backend, 1, 345)

    def test_ascend_optimization_flags_are_independent(self):
        parser = make_parser()
        for count in (1, 2, 4, 8):
            profile, geometry = validate_route("half", "npu", count, 124)
            for quant in (False, True):
                for ada in (False, True):
                    options = ["--quantize" if quant else "--no-quantize",
                               "--precompute-adaln" if ada else "--no-precompute-adaln"]
                    args = parser.parse_args(["profile", "--profile", "half", "--backend", "npu",
                                              "--devices", str(count), *options])
                    actual = describe(profile, geometry, "npu", count, quantize=args.quantize,
                                      precompute_adaln=args.precompute_adaln)
                    self.assertEqual(actual["h3"]["optimizations"], {"quantize": quant, "precompute_adaln": ada})
        for name, backend, count in (("third", "npu", 1), ("half", "cuda", 4)):
            profile, geometry = validate_route(name, backend, count, 124)
            for key in ("quantize", "precompute_adaln"):
                with self.assertRaisesRegex(ValueError, "requires --profile half --backend npu"):
                    describe(profile, geometry, backend, count, **{key: True})

    def test_launch_pins_optimizations_and_uses_requested_world_size(self):
        with tempfile.TemporaryDirectory() as tmp, patch("h3_release.cli.inspect_assets", return_value=({}, {}, [])), \
                patch("h3_release.cli.subprocess.run") as launch, patch("builtins.print"):
            parser = make_parser()
            for count in SUPPORTED_DEVICE_COUNTS:
                output = Path(tmp) / str(count)
                args = parser.parse_args(["run", "--profile", "half", "--backend", "npu", "--devices", str(count),
                                          "--no-quantize", "--precompute-adaln", "--prompt", "A red kite",
                                          "--assets", "assets.json", "--output", str(output)])
                launch.reset_mock()
                start(args, *validate_route("half", "npu", count, 124))
                request = json.loads((output / "request.json").read_text())
                self.assertEqual(request["h3"]["optimizations"], {"quantize": False, "precompute_adaln": True})
                self.assertEqual(request["devices"], count)
                self.assertEqual(launch.call_count, 4)
                for call, phase in zip(launch.call_args_list, ("text", "h3", "audio", "ltx")):
                    command = call.args[0]
                    self.assertEqual(command[-3:-1], ["worker", phase])
                    self.assertEqual(f"--nproc-per-node={count}" in command, count > 1 and phase in ("h3", "ltx"))

    def test_manifest_paths_are_relative_to_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "assets.json"
            manifest.write_text(json.dumps({"schema": 1, "paths": {"third_fm": "weights/fm4000.pt"}}))
            paths, _ = read_assets(manifest)
        self.assertEqual(paths["third_fm"], (manifest.parent / "weights/fm4000.pt").resolve())

    def test_prepare_only_ltx_without_h3_model_or_prompt(self):
        with tempfile.TemporaryDirectory() as tmp, patch("h3_release.ltx_text.prepare_ltx_text") as ltx:
            root = Path(tmp).resolve()
            paths = {"ltx_gemma": "gemma.safetensors", "ltx_transformer": "ltx.safetensors"}
            for path in paths.values():
                (root / path).touch()
            manifest = root / "assets.json"
            manifest.write_text(json.dumps({"schema": 1, "paths": paths}))
            output = root / "cached"
            args = make_parser().parse_args(["prepare-text", "--component", "ltx", "--text-device", "cuda:0",
                                             "--assets", str(manifest), "--output", str(output)])
            with patch("builtins.print"):
                prepare_text(args)
            ltx.assert_called_once_with({name: root / file for name, file in paths.items()}, None,
                                        output / "ltx_text.pt", "cuda:0")
            with self.assertRaises(FileExistsError):
                prepare_text(args)

    def test_prepare_h3_requires_prompt_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "assets.json"
            manifest.write_text(json.dumps({"schema": 1, "paths": {}}))
            output = root / "cached"
            args = make_parser().parse_args(["prepare-text", "--component", "h3",
                                             "--assets", str(manifest), "--output", str(output)])
            with self.assertRaisesRegex(ValueError, "nonempty text prompt"):
                prepare_text(args)
            self.assertFalse(output.exists())


class EngineTests(unittest.TestCase):
    def test_rust_and_python_schedules_match(self):
        engine = Engine()
        if engine.name != "rust":
            self.skipTest("Build the Rust engine to check the native ABI")

        def events(runtime):
            log = []
            for ranks in SUPPORTED_DEVICE_COUNTS:
                runtime.run(ranks, lambda phase, size: log.append((phase, size)))
            for stage, count in (("h3", 2), ("h3", 4), ("ltx", 3)):
                def predict(i):
                    log.append(("predict", stage, i))
                    return i

                def update(i, value, fuse):
                    self.assertEqual(value, i)
                    log.append(("update", stage, i, fuse))

                runtime.sample(stage, count, predict, update)
            return log

        self.assertEqual(events(engine), events(Engine("python")))

    def test_block_budget_preserves_whole_blocks(self):
        if Engine().name != "rust" or not find_spec("torch") or not find_spec("accelerate"):
            self.skipTest("Build Rust and install Torch/Accelerate to test block placement")
        import torch

        engine = Engine("rust", resident_mib=1)
        blocks = [torch.nn.Linear(512, 512, bias=False, dtype=torch.float32) for _ in range(2)]
        x = torch.randn(2, 512)
        with torch.inference_mode():
            expected = blocks[1](blocks[0](x))
            engine.place_blocks(blocks, torch.device("cpu"))
            self.assertEqual(engine.placement, {"resident_blocks": 1, "resident_bytes": 1 << 20,
                                                "streamed_blocks": 1})
            for _ in range(2):
                torch.testing.assert_close(blocks[1](blocks[0](x)), expected, rtol=0, atol=0)

    def test_callback_failure_never_commits_or_restarts(self):
        engine = Engine()
        actions = []
        failure = RuntimeError("forward failed")

        def predict(i):
            actions.append(("predict", i))
            if i == 1:
                raise failure
            return i

        with self.assertRaises(RuntimeError) as caught:
            engine.sample("ltx", 3, predict, lambda i, _, fuse: actions.append(("update", i, fuse)))
        self.assertIs(caught.exception, failure)
        self.assertEqual(actions, [("predict", 0), ("update", 0, True), ("predict", 1)])


class TensorTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is needed for numerical tests")
        self.torch = torch

    def test_fusion_uses_mapper_point_four_and_original_gaussian(self):
        from h3_release.fusion import fuse_and_renoise

        torch = self.torch
        x0 = torch.tensor([3, 2, -3], dtype=torch.bfloat16)
        mapped = torch.tensor([1, 4, -1], dtype=torch.bfloat16)
        epsilon = torch.tensor([0, -5, 2], dtype=torch.bfloat16)
        actual = fuse_and_renoise(x0, mapped, epsilon, 0.725)
        expected = ((x0.float() * 0.6 + mapped.float() * 0.4) * 0.275 + epsilon.float() * 0.725).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pack_roundtrip_and_channel_order(self):
        from h3_release.stage1 import pack_video, unpack_video

        torch = self.torch
        video = torch.arange(1 * 24 * 2 * 4 * 6).reshape(1, 24, 2, 4, 6)
        rows = pack_video(video)
        torch.testing.assert_close(rows[0, 0], video[0, :, 0, :2, :2].reshape(-1))
        torch.testing.assert_close(unpack_video(rows, tuple(video.shape)), video)

    def test_coarse_noise_matches_historical_channel_order(self):
        from h3_release.stage1 import initial_states

        torch = self.torch
        geometry = GEOMETRIES[124]
        for name in ("third", "half"):
            profile = PROFILES[name]
            first = initial_states(profile, geometry, 42, torch.device("cpu"))
            second = initial_states(profile, geometry, 42, torch.device("cpu"))
            for got, again in zip(first, second):
                torch.testing.assert_close(got, again, rtol=0, atol=0)
            self.assertEqual(tuple(first[0].shape), geometry.video_shape(profile))
            self.assertEqual(tuple(first[1].shape), (2, 32, 207))

    @unittest.skipUnless(find_spec("ltx_core") and find_spec("ltx_pipelines"), "Native LTX packages are needed")
    def test_ltx_audio_condition_uses_zero_sigma_on_every_video_step(self):
        from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
        from ltx_core.tools import AudioLatentTools, VideoLatentTools
        from ltx_core.types import AudioLatentShape, VideoLatentShape
        from ltx_pipelines.utils.denoisers import SimpleDenoiser
        from h3_release.stage2 import frozen_audio_state

        torch = self.torch
        device = torch.device("cpu")
        dtype = torch.bfloat16
        shape = AudioLatentShape(1, 8, 5, 16)
        tools = AudioLatentTools(AudioPatchifier(1), shape)
        audio = torch.arange(640).reshape(shape).to(dtype)
        frozen = frozen_audio_state(tools, audio)
        clean_tokens = tools.create_initial_state(device, dtype, audio).latent
        v = VideoLatentTools(VideoLatentPatchifier(1), VideoLatentShape(1, 128, 2, 2, 2), 24.0)
        video = v.create_initial_state(device, dtype)
        denoiser = SimpleDenoiser(v_context=torch.zeros(1, 2, 4), a_context=torch.zeros(1, 2, 4))
        sigmas = torch.tensor(LTX_SIGMAS)
        self.assertTrue(frozen.frozen)
        self.assertEqual(frozen.denoise_mask.count_nonzero().item(), 0)

        for index, expected_sigma in enumerate(sigmas[:-1]):
            def inspect(*, video, audio, perturbations):
                self.assertTrue(audio.enabled)
                torch.testing.assert_close(audio.latent, clean_tokens, rtol=0, atol=0)
                torch.testing.assert_close(audio.sigma, torch.zeros_like(audio.sigma), rtol=0, atol=0)
                torch.testing.assert_close(audio.timesteps, torch.zeros_like(audio.timesteps), rtol=0, atol=0)
                torch.testing.assert_close(video.sigma, expected_sigma.expand_as(video.sigma), rtol=0, atol=0)
                return video.latent, audio.latent

            with self.subTest(step=index):
                denoiser(inspect, video, frozen, sigmas, index)


if __name__ == "__main__":
    unittest.main()
