import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter import flatten_outputs as exports
from clip_converter.job_manager import run_conversion_sync
from clip_converter.models import ConversionRequest


class Phase2ATests(unittest.TestCase):
    def export(self, root, formats, **kwargs):
        return exports.export_flattened_formats(root / "source.psd", root / "art", formats,
            93, 300, False, kwargs.pop("overwrite", False), **kwargs)

    def test_healthy_outputs_skip_without_opening_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (8, 8), "red").save(root / "art.png")
            with patch.object(exports, "_load_flattened_image") as load:
                results, warnings = self.export(root, ["png"])
            load.assert_not_called()
            self.assertEqual([r.status for r in results], ["skipped"])
            self.assertEqual(warnings, [])

    def test_missing_layered_output_with_healthy_raster_does_not_render(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "generated.clip"
            source.write_bytes(b"controlled source stub, never artwork")
            outputs = root / "outputs"
            outputs.mkdir()
            png = outputs / "generated.png"
            Image.new("RGB", (8, 8), "red").save(png)
            previous = png.read_bytes()
            def generate(input_clip, output_psd, **kwargs):
                from psd_tools import PSDImage
                PSDImage.frompil(Image.new("RGB", (8, 8), "blue")).save(output_psd)
                return type("Result", (), {"warnings": []})()
            request = ConversionRequest(str(source), str(outputs), ["psd", "png"],
                workers=1, log_dir=str(root / "logs"))
            with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=generate) as engine, \
                    patch.object(exports, "_load_flattened_image") as load:
                result = run_conversion_sync(request)
            engine.assert_called_once()
            load.assert_not_called()
            self.assertEqual(result.summary.completed_files, 1)
            self.assertEqual([(r.format, r.status) for r in result.results[0].outputs],
                [("psd", "written"), ("png", "skipped")])
            self.assertEqual(png.read_bytes(), previous)

    def test_explicit_keep_preserves_invalid_file_without_render(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "art.png"
            target.write_bytes(b"deliberately invalid")
            with patch.object(exports, "_load_flattened_image") as load:
                result, _ = self.export(root, ["png"], output_actions={str(target): "skip"})
            load.assert_not_called()
            self.assertEqual(result[0].status, "skipped")
            self.assertEqual(target.read_bytes(), b"deliberately invalid")

    def test_invalid_output_rechecked_after_render_and_replaced_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "art.png"
            target.write_bytes(b"truncated")
            (root / "art.tiff").write_bytes(b"truncated")
            with patch.object(exports, "inspect_output", wraps=exports.inspect_output) as inspect, \
                    patch.object(exports, "_load_flattened_image", return_value=(Image.new("RGBA", (8, 8), "blue"), None, None, [])):
                results, warnings = self.export(root, ["png", "tiff"])
            # PNG is checked before/after render and again after encoding;
            # TIFF shares that render and is checked before/after its encoder.
            self.assertEqual(inspect.call_count, 5)
            self.assertEqual([call.args[1] for call in inspect.call_args_list], ["png", "png", "png", "tiff", "tiff"])
            self.assertEqual(results[0].status, "written")
            self.assertTrue(any("Invalid existing" in item for item in warnings))
            with Image.open(target) as image:
                self.assertEqual(image.size, (8, 8))
            self.assertEqual(list(root.glob(".*.tmp*")), [])

    def test_replace_renders_even_when_existing_output_is_healthy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "art.png"
            Image.new("RGB", (8, 8), "red").save(target)
            with patch.object(exports, "_load_flattened_image", return_value=(Image.new("RGB", (8, 8), "blue"), None, None, [])) as load:
                results, _ = self.export(root, ["png"], output_actions={str(target): "replace"})
            load.assert_called_once()
            self.assertEqual(results[0].status, "written")
            with Image.open(target) as image:
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))

    def test_matting_shared_in_both_encoder_orders_with_equivalent_pixels(self):
        for formats in (["jpeg", "png", "pdf"], ["pdf", "jpeg"]):
            with self.subTest(formats=formats), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                image = Image.new("RGBA", (16, 16), (10, 80, 190, 90))
                original = image.tobytes()
                with patch.object(exports, "_load_flattened_image", return_value=(image, None, 300, [])), \
                        patch.object(exports, "_flatten_to_rgb", wraps=exports._flatten_to_rgb) as matte:
                    results, _ = self.export(root, formats)
                self.assertEqual(matte.call_count, 1)
                self.assertEqual(image.tobytes(), original)
                self.assertEqual([r.format for r in results], formats)
                reference = root / "reference.jpeg"
                exports._flatten_to_rgb(image).save(reference, format="JPEG", quality=93, optimize=True, subsampling=0, dpi=(300, 300))
                self.assertEqual((root / "art.jpeg").read_bytes(), reference.read_bytes())

    def test_load_failure_keeps_preceding_skips(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            Image.new("RGB", (8, 8), "red").save(root / "art.png")
            with patch.object(exports, "_load_flattened_image", side_effect=exports.FlattenExportError("controlled", [], [])):
                with self.assertRaises(exports.FlattenExportError) as caught:
                    self.export(root, ["png", "jpeg"])
            self.assertEqual([(r.format, r.status) for r in caught.exception.partial_results], [("png", "skipped")])

    def test_pdf_failure_after_shared_matte_preserves_old_pdf_and_jpeg_result(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / "art.pdf"
            pdf.write_bytes(b"previous PDF")
            real_save = exports.perf.save_image
            def save(image, path, **kwargs):
                if kwargs["format"] == "PDF":
                    Path(path).write_bytes(b"partial PDF")
                    raise OSError("controlled PDF failure")
                return real_save(image, path, **kwargs)
            with patch.object(exports, "_load_flattened_image", return_value=(Image.new("RGBA", (8, 8), (25, 50, 70, 80)), None, None, [])), \
                    patch.object(exports.perf, "save_image", side_effect=save), \
                    patch.object(exports, "_flatten_to_rgb", wraps=exports._flatten_to_rgb) as matte:
                with self.assertRaises(exports.FlattenExportError) as caught:
                    self.export(root, ["jpeg", "pdf"], overwrite=True)
            self.assertEqual(matte.call_count, 1)
            self.assertEqual([(r.format, r.status) for r in caught.exception.partial_results], [("jpeg", "written")])
            self.assertEqual(pdf.read_bytes(), b"previous PDF")
            self.assertEqual(list(root.glob(".*.tmp*")), [])

    def test_skip_one_matted_format_only_converts_the_pending_format(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jpeg = root / "art.jpeg"
            Image.new("RGB", (8, 8), "red").save(jpeg)
            previous = jpeg.read_bytes()
            with patch.object(exports, "_load_flattened_image", return_value=(Image.new("RGBA", (8, 8), (25, 50, 70, 80)), None, None, [])), \
                    patch.object(exports, "_flatten_to_rgb", wraps=exports._flatten_to_rgb) as matte:
                results, _ = self.export(root, ["jpeg", "pdf"])
            self.assertEqual(matte.call_count, 1)
            self.assertEqual([(r.format, r.status) for r in results], [("jpeg", "skipped"), ("pdf", "written")])
            self.assertEqual(jpeg.read_bytes(), previous)

    def test_output_created_during_render_is_kept_without_replace_authorization(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "art.png"
            def load(*args, **kwargs):
                Image.new("RGB", (8, 8), "red").save(target)
                return Image.new("RGB", (8, 8), "blue"), None, None, []
            with patch.object(exports, "_load_flattened_image", side_effect=load):
                results, _ = self.export(root, ["png"])
            self.assertEqual(results[0].status, "skipped")
            with Image.open(target) as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    def test_cancellation_after_skip_preserves_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "art.png"
            Image.new("RGB", (8, 8), "red").save(target)
            cancel = threading.Event()
            def inspect(*args):
                cancel.set()
                return True, None
            with patch.object(exports, "inspect_output", side_effect=inspect), patch.object(exports, "_load_flattened_image") as load:
                with self.assertRaises(exports.FlattenCanceledError) as caught:
                    self.export(root, ["png", "jpeg"], cancel_event=cancel)
            load.assert_not_called()
            self.assertEqual(caught.exception.partial_results[0].status, "skipped")

    def test_comparison_normalizes_only_icc_creation_time(self):
        import importlib.util
        from PIL import ImageCms
        script = Path(__file__).resolve().parents[1] / "scripts/benchmark_phase2a.py"
        spec = importlib.util.spec_from_file_location("phase2a_benchmark", script)
        benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(benchmark)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            image = Image.new("RGB", (8, 8), "red")
            path = root / "generated.png"
            image.save(path, icc_profile=profile)
            original, original_raw = benchmark.output_hashes(root)
            changed_time = profile[:24] + bytes(12) + profile[36:]
            image.save(path, icc_profile=changed_time)
            same, changed_raw = benchmark.output_hashes(root)
            self.assertEqual(original, same)
            self.assertNotEqual(original_raw, changed_raw)
            changed_tag = changed_time[:-1] + bytes([changed_time[-1] ^ 1])
            image.save(path, icc_profile=changed_tag)
            self.assertNotEqual(original, benchmark.output_hashes(root)[0])
            Image.new("RGB", (8, 8), "blue").save(path, icc_profile=profile)
            self.assertNotEqual(original, benchmark.output_hashes(root)[0])

    def test_shared_matte_preserves_source_and_configured_dpi_choices(self):
        import re
        for use_source, expected_dpi in [(True, 900), (False, 300)]:
            with self.subTest(use_source=use_source), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                with patch.object(exports, "_load_flattened_image", return_value=(Image.new("RGBA", (8, 8), (10, 80, 190, 90)), None, 900, [])):
                    exports.export_flattened_formats(root / "source.psd", root / "art", ["jpeg", "pdf"],
                        93, 300, use_source, False)
                with Image.open(root / "art.jpeg") as image:
                    self.assertEqual(image.info["dpi"], (expected_dpi, expected_dpi))
                box = re.search(rb"/MediaBox\s*\[([^]]+)\]", (root / "art.pdf").read_bytes())
                values = [float(value) for value in box[1].split()]
                self.assertAlmostEqual(values[2], 8 * 72 / expected_dpi)
                self.assertAlmostEqual(values[3], 8 * 72 / expected_dpi)


if __name__ == "__main__":
    unittest.main()
