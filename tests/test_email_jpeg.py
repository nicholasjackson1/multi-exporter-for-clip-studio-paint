"""Email-size JPEG: max long edge, target file size, preset, CLI and web payload."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import run
import web_app
from clip_converter import flatten_outputs
from clip_converter.models import ConversionPreset, ConversionRequest
from clip_converter.preset_store import BUILTIN_PRESET_NAMES, PresetStore


def _art(width=1600, height=1000) -> Image.Image:
    rng = np.random.default_rng(9)
    base = np.linspace(0, 255, width, dtype=np.float32)[None, :, None].repeat(height, 0).repeat(3, 2)
    noise = rng.normal(0, 40, (height, width, 3))
    pixels = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgba = np.concatenate([pixels, np.full((height, width, 1), 255, np.uint8)], axis=2)
    return Image.fromarray(rgba, "RGBA")


class EmailJpegTests(unittest.TestCase):
    def _export(self, tmp: Path, **options):
        rendered = (_art(), None, 300, [], None)
        with patch.object(flatten_outputs, "_render_clip_image", return_value=rendered):
            return flatten_outputs.export_flattened_formats(
                psd_path=None, output_base=tmp / "art", formats=["jpeg", "png"], jpeg_quality=92, dpi=300,
                use_source_dpi=False, overwrite=False, source_clip=tmp / "art.clip", **options)

    def test_max_edge_shrinks_only_the_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            results, warnings = self._export(tmp, jpeg_max_edge=800)
            self.assertEqual([r.status for r in results], ["written", "written"])
            with Image.open(tmp / "art.jpeg") as jpeg, Image.open(tmp / "art.png") as png:
                self.assertEqual(jpeg.size, (800, 500))
                self.assertEqual(png.size, (1600, 1000))
            self.assertEqual(warnings, [])

    def test_max_edge_never_enlarges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._export(Path(tmp), jpeg_max_edge=5000)
            with Image.open(Path(tmp) / "art.jpeg") as jpeg:
                self.assertEqual(jpeg.size, (1600, 1000))

    def test_target_size_lowers_quality_to_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, warnings = self._export(tmp, jpeg_max_edge=1200, jpeg_target_kb=150)
            size = (tmp / "art.jpeg").stat().st_size
            self.assertLessEqual(size, 150 * 1024)
            self.assertTrue(any("quality lowered from 92" in w for w in warnings), warnings)

    def test_unreachable_target_warns_and_keeps_smallest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            results, warnings = self._export(tmp, jpeg_target_kb=20)
            self.assertEqual(results[0].status, "written")
            self.assertTrue(any("could not reach 20 KB" in w for w in warnings), warnings)

    def test_encoder_search_returns_highest_fitting_quality(self) -> None:
        image = _art(600, 400).convert("RGB")
        kwargs = {"format": "JPEG", "quality": 90, "subsampling": 0}
        data, quality, fits = flatten_outputs._encode_jpeg_for_target(image, 90, 60, kwargs)
        self.assertTrue(fits)
        self.assertLessEqual(len(data), 60 * 1024)
        if quality < 90:
            import io
            bigger = io.BytesIO()
            image.save(bigger, optimize=True, **{**kwargs, "quality": quality + 1})
            self.assertGreater(len(bigger.getvalue()), 60 * 1024)

    def test_validation_and_zero_means_off(self) -> None:
        self.assertIsNone(ConversionPreset(jpeg_max_edge=0, jpeg_target_kb=0).normalized().jpeg_max_edge)
        for bad in ({"jpeg_max_edge": 10}, {"jpeg_target_kb": 5}, {"jpeg_max_edge": "abc"}, {"jpeg_max_edge": True}):
            with self.assertRaises((ValueError, TypeError)):
                ConversionPreset(**bad).normalized()
        request = ConversionRequest(input_path="a", output_path="b", formats=["jpeg"], workers=1,
                                    jpeg_max_edge=2000, jpeg_target_kb=900).validated()
        self.assertEqual((request.jpeg_max_edge, request.jpeg_target_kb), (2000, 900))
        # Older history entries without the fields still load.
        legacy = ConversionRequest(input_path="a", output_path="b", formats=["jpeg"], workers=1).validated()
        self.assertIsNone(legacy.jpeg_max_edge)

    def test_email_preset_and_existing_preset_files(self) -> None:
        self.assertIn("email_jpeg", BUILTIN_PRESET_NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "presets.json"
            path.write_text('{"mine": {"formats": ["png"]}}', encoding="utf-8")
            presets = PresetStore(path).load()
            self.assertEqual((presets["email_jpeg"].jpeg_max_edge, presets["email_jpeg"].jpeg_target_kb), (2000, 900))
            self.assertIsNone(presets["mine"].jpeg_max_edge)

    def test_cli_flags(self) -> None:
        args = run.build_parser().parse_args(["convert", "in", "--output", "out", "--jpeg-max-edge", "1500",
                                              "--jpeg-target-kb", "700"])
        overrides = run._build_overrides(args)
        self.assertEqual((overrides["jpeg_max_edge"], overrides["jpeg_target_kb"]), (1500, 700))

    def test_web_payload_zero_overrides_preset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saved = web_app.preset_store
            web_app.preset_store = PresetStore(Path(tmp) / "presets.json")
            try:
                base = {"input_path": tmp, "output_path": str(Path(tmp) / "out"), "preset": "email_jpeg"}
                from_preset = web_app._build_request_from_payload(dict(base))
                self.assertEqual(from_preset.jpeg_max_edge, 2000)
                cleared = web_app._build_request_from_payload({**base, "jpeg_max_edge": 0, "jpeg_target_kb": 0})
                self.assertEqual((cleared.jpeg_max_edge, cleared.jpeg_target_kb), (None, None))
            finally:
                web_app.preset_store = saved


if __name__ == "__main__":
    unittest.main()
