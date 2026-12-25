"""PSD/PSB files as inputs: discovery, preflight and flattened export."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.discovery import discover_clip_files
from clip_converter.input_inspect import inspect_input
from clip_converter.job_manager import run_conversion_sync
from clip_converter.models import ConversionRequest
from clip_converter.planning import build_preflight


def write_psd(path: Path, pixels: np.ndarray, icc: bytes | None = None) -> None:
    from psd_tools import PSDImage
    from psd_tools.constants import Resource
    from psd_tools.psd.image_resources import ImageResource

    document = PSDImage.frompil(Image.fromarray(pixels, "RGB"))
    if icc:
        document._record.image_resources[Resource.ICC_PROFILE] = ImageResource(key=Resource.ICC_PROFILE, data=icc)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))


class PsdInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "in"
        self.out = self.root / "out"
        rng = np.random.default_rng(5)
        self.pixels = rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _request(self, formats, input_path=None, **extra) -> ConversionRequest:
        return ConversionRequest(input_path=str(input_path or self.src), output_path=str(self.out), formats=formats,
                                 workers=1, log_dir=str(self.root / "logs"), **extra)

    def test_discovery_includes_psd_but_not_exports_of_clips(self) -> None:
        (self.src / "Exports").mkdir(parents=True)
        (self.src / "Art.clip").write_bytes(b"x")
        for name in ("Art.psd", "Exports/Art.psd", "Exports/ART_flat.psd", "Solo.psd", "Big.psb"):
            (self.src / name).write_bytes(b"x")
        (self.src / "notes.txt").write_text("x")
        names = sorted(path.relative_to(self.src.resolve()).as_posix() for path in discover_clip_files(self.src))
        self.assertEqual(names, ["Art.clip", "Big.psb", "Solo.psd"])
        chip = inspect_input([str(self.src)], True)
        self.assertEqual((chip["count"], chip["by_type"]), (3, {".clip": 1, ".psd": 1, ".psb": 1}))
        self.assertEqual(len(discover_clip_files(self.src / "Exports")), 2)  # no .clip there: both are inputs
        with self.assertRaises(ValueError):
            discover_clip_files(self.src / "notes.txt")

    def test_flattened_exports_use_saved_composite_and_skip_layered_output(self) -> None:
        source = self.src / "Painting.psd"
        write_psd(source, self.pixels, icc=self.icc)
        job = run_conversion_sync(self._request(["psd", "png", "jpeg", "flat_psd"], input_path=source),
                                  heartbeat_interval_sec=0.05)
        self.assertEqual(job.summary.status, "completed", [r.to_dict() for r in job.results])
        result = job.results[0]
        by_format = {item.format: item for item in result.outputs}
        self.assertEqual(by_format["psd"].status, "skipped")
        self.assertTrue(any("not made from a Photoshop input" in w for w in result.warnings))
        self.assertFalse((self.out / "Painting.psd").exists())
        for fmt in ("png", "jpeg", "flat_psd"):
            self.assertEqual(by_format[fmt].status, "written")
        with Image.open(self.out / "Painting.png") as png:
            self.assertTrue(np.array_equal(np.asarray(png.convert("RGB")), self.pixels))
            self.assertEqual(png.info.get("icc_profile"), self.icc)

    def test_psd_only_request_for_psd_input_is_skipped_with_message(self) -> None:
        source = self.src / "Only.psd"
        write_psd(source, self.pixels)
        job = run_conversion_sync(self._request(["psd"], input_path=source), heartbeat_interval_sec=0.05)
        self.assertEqual(job.results[0].status, "skipped")
        self.assertIn("already a layered file", job.results[0].warnings[0])

    def test_missing_merged_image_recomposites_with_warning(self) -> None:
        source = self.src / "NoComposite.psd"
        write_psd(source, self.pixels)
        with patch("psd_tools.PSDImage.has_preview", return_value=False):
            job = run_conversion_sync(self._request(["png"], input_path=source), heartbeat_interval_sec=0.05)
        result = job.results[0]
        self.assertEqual(result.status, "completed", result.to_dict())
        self.assertTrue(any("no saved merged image" in w for w in result.warnings), result.warnings)

    def test_preview_only_merged_images_are_recomposited(self) -> None:
        from clip_converter.flatten_outputs import _merged_image_is_only_a_preview

        real = Image.fromarray(self.pixels, "RGB")
        self.assertIsNone(_merged_image_is_only_a_preview(self.root / "x.psd", real))
        enlarged = real.resize((800, 480), Image.NEAREST)
        self.assertIn("low-resolution preview", _merged_image_is_only_a_preview(self.root / "x.psd", enlarged))
        blank = Image.new("RGB", (300, 200), (255, 255, 255))
        self.assertIn("blank", _merged_image_is_only_a_preview(self.root / "x.psd", blank))
        source = self.src / "Made by app.psd"
        write_psd(source, self.pixels)
        (self.src / "Made by app.psd.clip-export.json").write_text("{}", encoding="utf-8")
        self.assertIn("exported by Multi-Exporter for Clip Studio Paint", _merged_image_is_only_a_preview(source, real))
        job = run_conversion_sync(self._request(["png"], input_path=source), heartbeat_interval_sec=0.05)
        result = job.results[0]
        self.assertEqual(result.status, "completed", result.to_dict())
        self.assertTrue(any("export from the original .clip" in w for w in result.warnings), result.warnings)
        self.assertFalse(any("Maximize Compatibility" in w for w in result.warnings))

    def test_preflight_marks_layered_output_not_applicable(self) -> None:
        write_psd(self.src / "A.psd", self.pixels)
        write_psd(self.src / "sub" / "A.psd", self.pixels)
        preflight = build_preflight(self._request(["psd", "png"], mirror_tree=True))
        actions = {(Path(f["input_path"]).parent.name, o["format"]): o["action"]
                   for f in preflight["files"] for o in f["outputs"]}
        self.assertEqual(actions[("in", "psd")], "not_applicable")
        self.assertEqual(actions[("sub", "png")], "will_write")
        self.assertFalse(preflight["has_collisions"])

    def test_mixed_clip_and_psd_folder_job_runs_both(self) -> None:
        sys.path.insert(0, str(Path(__file__).parent))
        from clip_fixtures import L, build_clip, solid

        self.src.mkdir(parents=True)
        build_clip(self.src / "Clip art.clip", 64, 48, [L("paint", solid(64, 48, (10, 200, 30, 255)))])
        write_psd(self.src / "Photo art.psd", self.pixels)
        job = run_conversion_sync(self._request(["png"]), heartbeat_interval_sec=0.05)
        self.assertEqual(job.summary.status, "completed", [r.to_dict() for r in job.results])
        self.assertTrue((self.out / "Clip art.png").is_file())
        self.assertTrue((self.out / "Photo art.png").is_file())


if __name__ == "__main__":
    unittest.main()
