import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from h3_release.assets import CHECKPOINT_SHA256, COMMON, DIRECTORIES, read_assets, verify_assets
from h3_release.cli import main
from h3_release.merge_lora import PREMERGED_RECEIPT, TRANSFORMER_INDEX
from h3_release.profiles import PROFILES


def write_export(path, *, student_merged):
    path.mkdir()
    source = {"fasth3": CHECKPOINT_SHA256["fasth3"]}
    if student_merged:
        source["half_student"] = CHECKPOINT_SHA256["half_student"]
    receipt = {"format": "ascend-h3-half-premerged", "schema": 1, "blocks": 50,
               "student_merged": student_merged, "source_sha256": source}
    (path / PREMERGED_RECEIPT).write_text(json.dumps(receipt))
    (path / "config.json").write_text("{}")
    (path / TRANSFORMER_INDEX).write_text(json.dumps({"weight_map": {"weight": "weights.safetensors"}}))
    (path / "weights.safetensors").touch()


class MergeCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.manifest = self.root / "assets.json"
        self.export = self.root / "merged"
        self.paths = {name: self.root / name for name in (*COMMON, "vsa_v3", "sol_r5", "half_student")}
        for name, path in self.paths.items():
            if name in DIRECTORIES:
                path.mkdir()
            else:
                path.touch()
        self.write_assets()

    def write_assets(self):
        self.manifest.write_text(json.dumps({"schema": 1, "paths": {n: str(p) for n, p in self.paths.items()}}))

    def test_folded_checkpoint_replaces_all_raw_half_weights(self):
        write_export(self.export, student_merged=True)
        del self.paths["half_student"]
        self.write_assets()
        options = dict(half_premerged=self.export, text_cache=True, fine_cache=True, verify_sha=False)
        paths, _, errors = verify_assets(self.manifest, PROFILES["half"], "npu", **options)
        self.assertEqual(paths["half_premerged"], self.export.resolve())
        self.assertEqual(errors, [])
        _, _, errors = verify_assets(self.manifest, PROFILES["half"], "npu", quantize=True, **options)
        self.assertEqual(len(errors), 1)
        self.assertIn("--no-quantize", errors[0])

    def test_fasth3_only_checkpoint_keeps_the_student_asset(self):
        write_export(self.export, student_merged=False)
        self.paths["half_premerged"] = self.export
        options = dict(text_cache=True, fine_cache=True, verify_sha=False, quantize=True)
        self.write_assets()
        _, _, errors = verify_assets(self.manifest, PROFILES["half"], "npu", **options)
        self.assertEqual(errors, [])
        del self.paths["half_student"]
        self.write_assets()
        _, _, errors = verify_assets(self.manifest, PROFILES["half"], "npu", **options)
        self.assertEqual(errors, ["half_student: missing from manifest"])

    def test_one_command_prepares_once_and_passes_checkpoint_to_workers(self):
        for devices in (1, 2):
            with self.subTest(devices=devices):
                export, first, second = (self.root / f"{name}-{devices}" for name in ("merged", "run", "reuse"))
                calls = []

                def export_weights(assets, destination, *, merge_student):
                    self.assertEqual(assets, self.paths)
                    write_export(destination, student_merged=merge_student)
                    calls.append(merge_student)

                def inspect(args, _profile):
                    assets = dict(self.paths)
                    if args.half_premerged is not None:
                        assets["half_premerged"] = args.half_premerged
                        self.assertTrue((args.half_premerged / PREMERGED_RECEIPT).is_file())
                    return assets, {}, []

                module = ModuleType("h3_release.stage1_weights")
                module.export_merged_half = export_weights
                args = ["run", "--profile", "half", "--backend", "npu", "--devices", str(devices),
                        "--assets", str(self.manifest), "--prompt", "A garden", "--merge-lora", str(export)]
                original = self.manifest.read_bytes()
                with patch.dict(sys.modules, {module.__name__: module}), \
                     patch("h3_release.cli.inspect_assets", side_effect=inspect), \
                     patch("h3_release.cli.subprocess.run") as run_worker, \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main([*args, "--output", str(first)]), 0)
                    self.assertEqual(main([*args, "--output", str(second)]), 0)
                self.assertEqual(calls, [devices == 1])
                self.assertEqual(run_worker.call_count, 8)
                self.assertEqual(self.manifest.read_bytes(), original)
                for directory in (first, second):
                    request = json.loads((directory / "request.json").read_text())
                    self.assertEqual(request["half_premerged"], str(export.resolve()))
                    assets, _ = read_assets(Path(request["assets"]), half_premerged=request["half_premerged"])
                    self.assertEqual(assets["half_premerged"], export.resolve())

    def test_standalone_prepare_needs_only_the_source_manifest(self):
        module = ModuleType("h3_release.stage1_weights")
        module.export_merged_half = Mock()
        with patch.dict(sys.modules, {module.__name__: module}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["merge-lora", "--assets", str(self.manifest),
                                   "--output", str(self.export), "--keep-student-lora"]), 0)
        module.export_merged_half.assert_called_once_with(self.paths, self.export, merge_student=False)
