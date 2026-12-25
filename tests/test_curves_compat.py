"""Generated Curves resources only; never opens artwork."""
import json
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.adjustments import Curves as CurvesLayer
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import ColorMode, Tag
from psd_tools.psd.adjustments import Curves, CurvesExtraItem, CurvesExtraMarker
from psd_tools.psd.layer_and_mask import LayerRecord, ChannelDataList
from psd_tools.psd.tagged_blocks import TaggedBlock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter.flatten_outputs import export_flattened_formats, _load_flattened_image, FlattenExportError


def resource(tables, is_map=True):
    return Curves(is_map=is_map, version=1, count_map=sum(1 << c for c in tables),
                  data=list(tables.values()), extra=CurvesExtraMarker(
                      version=3 if is_map else 4,
                      items=[CurvesExtraItem(channel_id=c, points=p) for c, p in tables.items()]))


def fixture(path, tables, is_map=True, alpha=255):
    ramp = np.arange(256, dtype=np.uint8)
    pixels = np.stack([ramp, ramp[::-1], np.roll(ramp, 80), np.full(256, alpha, dtype=np.uint8)], axis=1)[None, ...]
    psd = PSDImage.new("RGBA", (256, 1))
    psd._record.header.version = 2 if path.suffix == ".psb" else 1
    PixelLayer.frompil(Image.fromarray(pixels), psd, "ramp")
    record = LayerRecord(top=0, left=0, bottom=1, right=256, name="curves")
    record.tagged_blocks[Tag.CURVES] = TaggedBlock(key=Tag.CURVES, data=resource(tables, is_map))
    psd.append(CurvesLayer(psd, record, ChannelDataList()))
    # Saving with adjustments asks upstream to render a preview. The fixture
    # intentionally retains a stale preview, so application tests must render.
    with patch.object(PSDImage, "composite", return_value=Image.fromarray(pixels)):
        psd.save(path)
    return pixels


class CurvesCompatibilityTests(unittest.TestCase):
    def test_mapping_psd_psb_png_pixels_and_jpeg(self):
        tables_cases = [
            {0: list(range(256))},
            {0: list(range(255, -1, -1))},
            {1: [min(255, i * 2) for i in range(256)]},
            {0: list(range(255, -1, -1)), 1: [i // 2 for i in range(256)],
             3: [(i * i + 127) // 255 for i in range(256)]},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for extension in ("psd", "psb"):
                for n, tables in enumerate(tables_cases):
                    with self.subTest(extension=extension, tables=n):
                        source = root / f"case-{n}.{extension}"
                        original = fixture(source, tables)
                        expected = original.copy()
                        for c in (1, 2, 3):
                            if c in tables:
                                expected[..., c - 1] = np.array(tables[c], dtype=np.uint8)[original[..., c - 1]]
                        if 0 in tables:
                            expected[..., :3] = np.array(tables[0], dtype=np.uint8)[expected[..., :3]]
                        results, warnings = export_flattened_formats(source, root / f"out-{extension}-{n}",
                            ["png", "jpeg"], 90, 300, False, False)
                        self.assertEqual([r.status for r in results], ["written", "written"])
                        self.assertEqual(warnings, [])
                        with Image.open(results[0].path) as png:
                            actual = np.array(png.convert("RGBA"))
                            # Existing float32 adjustment blending followed by
                            # truncating byte conversion can lose one code value.
                            self.assertLessEqual(np.abs(actual[..., :3].astype(int) - expected[..., :3]).max(), 1)
                            np.testing.assert_array_equal(actual[..., 3], expected[..., 3])
                            if 0 not in tables or tables[0] == list(range(256)):
                                for c in (1, 2, 3):
                                    if c not in tables:
                                        np.testing.assert_array_equal(actual[..., c - 1], original[..., c - 1])
                            self.assertNotIn("icc_profile", png.info)
                        with Image.open(results[1].path) as jpeg:
                            jpeg.load()
                            self.assertEqual(jpeg.size, (256, 1))
                            self.assertEqual(jpeg.mode, "RGB")
                            self.assertEqual(jpeg.info["dpi"], (300, 300))
                            reference = io.BytesIO()
                            Image.fromarray(expected[..., :3]).save(reference, format="JPEG", quality=90, optimize=True, subsampling=0, dpi=(300, 300))
                            reference.seek(0)
                            with Image.open(reference) as encoded_expected:
                                self.assertLessEqual(np.abs(np.array(jpeg).astype(int) - np.array(encoded_expected).astype(int)).max(), 12)
                        hashes = [Path(r.path).read_bytes() for r in results]
                        again, _ = export_flattened_formats(source, root / f"out-{extension}-{n}",
                            ["png", "jpeg"], 90, 300, False, False)
                        self.assertEqual([r.status for r in again], ["skipped", "skipped"])
                        self.assertEqual([Path(r.path).read_bytes() for r in again], hashes)
                        self.assertEqual(list(root.glob(".*.tmp*")), [])

    def test_point_curves_remain_identical_to_upstream(self):
        tables = {0: [(0, 0), (80, 100), (255, 255)], 2: [(0, 0), (180, 120), (255, 255)]}
        with tempfile.TemporaryDirectory() as td:
            for extension in ("psd", "psb"):
                source = Path(td) / ("points." + extension)
                fixture(source, tables, is_map=False, alpha=128)
                upstream = PSDImage.open(source).composite(force=True, ignore_preview=True)
                actual, _, _, _ = _load_flattened_image(source)
                self.assertEqual(actual.convert("RGBA").tobytes(), upstream.convert("RGBA").tobytes())

    def test_direct_byte_tables_exact_master_channel_order_alpha_and_identity(self):
        from clip_converter.curves_compat import _apply_mapping
        ramp = np.arange(256, dtype=np.float32) / np.float32(255)
        image = np.stack([ramp, ramp[::-1], np.roll(ramp, 80), ramp[::-1]], axis=1)[None, ...]
        tables = {0: list(range(255, -1, -1)), 1: [i // 2 for i in range(256)],
                  3: [(i * i + 127) // 255 for i in range(256)]}
        layer = types.SimpleNamespace(data=resource(tables), _psd=types.SimpleNamespace(depth=8))
        result = _apply_mapping(image, ColorMode.RGB, layer)
        expected_bytes = np.rint(image[..., :3] * 255).astype(np.uint8)
        for c in (1, 3):
            expected_bytes[..., c - 1] = np.array(tables[c], dtype=np.uint8)[expected_bytes[..., c - 1]]
        expected_bytes = np.array(tables[0], dtype=np.uint8)[expected_bytes]
        np.testing.assert_array_equal(result[..., :3], expected_bytes.astype(np.float32) / np.float32(255))
        np.testing.assert_array_equal(result[..., 3], image[..., 3])
        # Even fractional composited values remain exact under an identity LUT.
        fractional = image * np.float32(0.98765)
        layer.data = resource({0: list(range(256)), 1: list(range(256))})
        np.testing.assert_array_equal(_apply_mapping(fractional, ColorMode.RGB, layer), fractional)
        layer.data = resource({2: list(range(255, -1, -1))})
        actual = _apply_mapping(image, ColorMode.RGB, layer)
        np.testing.assert_array_equal(actual[..., [0, 2, 3]], image[..., [0, 2, 3]])

    def test_malformed_and_unsupported_maps_fail_explicitly(self):
        from clip_converter.curves_compat import _apply_mapping
        good = list(range(256))
        cases = [resource({0: good[:-1]}), resource({0: good + [1]}),
                 resource({0: [256] + good[1:]}), resource({0: [-1] + good[1:]}),
                 resource({0: [0.0] + good[1:]}), resource({0: [True] + good[1:]}),
                 resource({0: [(0, 0)] + good[1:]}), resource({4: good})]
        missing = resource({0: good}); missing.extra = None; cases.append(missing)
        wrong_version = resource({0: good}); wrong_version.extra.version = 4; cases.append(wrong_version)
        wrong_mask = resource({0: good}); wrong_mask.count_map = 2; cases.append(wrong_mask)
        duplicate = resource({0: good}); duplicate.extra.append(CurvesExtraItem(0, good)); cases.append(duplicate)
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                _apply_mapping(np.zeros((1, 1, 4), dtype=np.float32), ColorMode.RGB,
                               types.SimpleNamespace(data=data, _psd=types.SimpleNamespace(depth=8)))
        for mode, depth in ((ColorMode.RGB, 16), (ColorMode.RGB, 32), (ColorMode.GRAYSCALE, 8), (ColorMode.CMYK, 8)):
            with self.subTest(mode=mode, depth=depth), self.assertRaisesRegex(ValueError, "8-bit RGB"):
                _apply_mapping(np.zeros((1, 1, 3), dtype=np.float32), mode,
                               types.SimpleNamespace(data=resource({0: good}), _psd=types.SimpleNamespace(depth=depth)))

    def test_scoped_handler_restores_on_success_failure_and_delegates_points(self):
        from clip_converter.curves_compat import curves_mapping_compatibility
        from psd_tools.composite.adjustments import ADJUSTMENT_FUNC
        original = ADJUSTMENT_FUNC["curves"]
        psd = types.SimpleNamespace(depth=8, color_mode=ColorMode.RGB,
            descendants=lambda: [types.SimpleNamespace(kind="curves", data=resource({0: list(range(256))}), is_visible=lambda: True)])
        sentinel = object()
        with patch.dict(ADJUSTMENT_FUNC, {"curves": lambda *args: sentinel}):
            delegate = ADJUSTMENT_FUNC["curves"]
            with curves_mapping_compatibility(psd):
                self.assertIs(ADJUSTMENT_FUNC["curves"](None, None, types.SimpleNamespace(data=resource({}, False))), sentinel)
            self.assertIs(ADJUSTMENT_FUNC["curves"], delegate)
            with self.assertRaisesRegex(RuntimeError, "controlled"):
                with curves_mapping_compatibility(psd):
                    raise RuntimeError("controlled")
            self.assertIs(ADJUSTMENT_FUNC["curves"], delegate)
        self.assertIs(ADJUSTMENT_FUNC["curves"], original)
        psd.color_mode = ColorMode.LAB
        with self.assertRaisesRegex(ValueError, "8-bit RGB"):
            with curves_mapping_compatibility(psd):
                self.fail("Visible unsupported mapping must fail before upstream skips it")
        self.assertIs(ADJUSTMENT_FUNC["curves"], original)

    def test_mapping_alpha_roundtrip_and_failed_render_preserves_outputs(self):
        from psd_tools.composite.adjustments import ADJUSTMENT_FUNC
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "alpha.psd"
            original = fixture(source, {1: list(range(255, -1, -1))}, alpha=128)
            actual, _, _, _ = _load_flattened_image(source)
            np.testing.assert_array_equal(np.array(actual.convert("RGBA"))[..., 3], original[..., 3])
            for c in (1, 2):
                np.testing.assert_array_equal(np.array(actual.convert("RGBA"))[..., c], original[..., c])
            encoded, _ = export_flattened_formats(source, root / "transparent", ["png", "jpeg"], 90, 300, False, False)
            with Image.open(encoded[0].path) as png:
                self.assertEqual(png.convert("RGBA").tobytes(), actual.convert("RGBA").tobytes())
            matte = Image.alpha_composite(Image.new("RGBA", actual.size, "white"), actual.convert("RGBA")).convert("RGB")
            reference = io.BytesIO()
            matte.save(reference, format="JPEG", quality=90, optimize=True, subsampling=0, dpi=(300, 300))
            self.assertEqual(Path(encoded[1].path).read_bytes(), reference.getvalue())
            parsed = PSDImage.open(source)
            parsed[-1].data.extra[0].points = [1]  # malformed in-memory parsed object
            destination = root / "out.png"
            Image.new("RGB", (2, 2), "blue").save(destination)
            before = destination.read_bytes()
            handler = ADJUSTMENT_FUNC["curves"]
            with patch.object(PSDImage, "open", return_value=parsed), self.assertRaises(FlattenExportError) as raised:
                export_flattened_formats(source, root / "out", ["png"], 90, 300, False, True)
            self.assertEqual(raised.exception.failed_stage, "psd_render")
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            self.assertEqual(destination.read_bytes(), before)
            self.assertIs(ADJUSTMENT_FUNC["curves"], handler)
            self.assertEqual(list(root.glob(".*.tmp*")), [])

    def test_unsupported_mapping_persists_full_diagnostics(self):
        from clip_converter.job_manager import run_conversion_sync
        from clip_converter.models import ConversionRequest
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "generated.clip"
            source.write_bytes(b"controlled fixture")
            generated = root / "unsupported.psd"
            fixture(generated, {4: list(range(256))})

            def engine(input_clip, output_psd, **kwargs):
                output_psd.write_bytes(generated.read_bytes())
                return types.SimpleNamespace(warnings=[])

            with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=engine):
                job = run_conversion_sync(ConversionRequest(str(source), str(root / "outputs"), ["png"],
                    workers=1, log_dir=str(root / "logs")))
            self.assertEqual(job.summary.failed_files, 1)
            events = [json.loads(line) for line in Path(job.summary.events_path).read_text().splitlines()]
            event = next(e["payload"] for e in events if e["type"] == "flatten_failed")
            report = json.loads(Path(event["diagnostic_path"]).read_text())
            self.assertEqual(report["stage"], "psd_render")
            self.assertEqual(report["root_exception_type"], "ValueError")
            self.assertIn("_apply_mapping", report["traceback"])
            self.assertIn("unique RGB indices", report["traceback"])
            self.assertFalse((root / "outputs/generated.png").exists())


if __name__ == "__main__":
    unittest.main()
