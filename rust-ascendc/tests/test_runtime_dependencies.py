import unittest
from unittest.mock import patch

from h3_release.cli import inspect_assets, make_parser
from h3_release.profiles import PROFILES


class RuntimeDependencyTests(unittest.TestCase):
    def test_doctor_checks_openimageio_in_current_python(self):
        args = make_parser().parse_args([
            "doctor", "--profile", "third", "--backend", "npu", "--assets", "assets.json",
        ])
        with patch("h3_release.cli.verify_assets", return_value=({}, {}, [])), \
                patch("h3_release.cli.shutil.which", return_value="/bin/ffmpeg"), \
                patch("h3_release.cli.import_module", side_effect=ImportError("OpenImageIO missing")) as load:
            _, _, errors = inspect_assets(args, PROFILES["third"])
        load.assert_called_once_with("OpenImageIO")
        self.assertEqual(len(errors), 1)
        self.assertIn("OpenImageIO==3.1.9.0", errors[0])


if __name__ == "__main__":
    unittest.main()
