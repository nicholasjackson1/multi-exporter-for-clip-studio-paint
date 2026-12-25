from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from clip_converter import failure_diagnostics as diagnostics
from clip_converter.engine_upstream import run_clip_to_psd, ConverterProcessError
from clip_converter.job_manager import run_conversion_sync, ConversionRunner
from clip_converter.models import ConversionRequest
from photoshop_fixtures import photoshop_bytes


class FailureDiagnosticTests(unittest.TestCase):
    def test_chained_traceback_persists_without_frame_locals(self):
        with tempfile.TemporaryDirectory() as td:
            private_artwork_data = b"DO-NOT-SERIALIZE-THIS-LOCAL"
            try:
                try:
                    value = 42
                    value[0]
                except TypeError as cause:
                    raise RuntimeError("stage wrapper") from cause
            except RuntimeError as exc:
                evidence = diagnostics.persist_failure(Path(td), "job-controlled", exc,
                    {"input_path": "fixture.clip", "stage": "psd_render", "formats": ["png"],
                     "elapsed_ms": 123, "canceled": False})
            report = json.loads(Path(evidence["diagnostic_path"]).read_text())
            self.assertIn("value[0]", report["traceback"])
            self.assertIn("TypeError: 'int' object is not subscriptable", report["traceback"])
            self.assertIn("RuntimeError: stage wrapper", report["traceback"])
            self.assertEqual(report["root_exception_type"], "TypeError")
            self.assertNotIn(private_artwork_data.decode(), report["traceback"])
            self.assertFalse(report["traceback_truncated"])
            self.assertEqual(report["job_id"], "job-controlled")

    def test_reports_have_size_and_shared_count_quota_without_deleting_history(self):
        with tempfile.TemporaryDirectory() as td, patch.object(diagnostics, "MAX_REPORTS", 3), \
                patch.object(diagnostics, "MAX_REPORT_BYTES", 4096):
            root = Path(td)
            history = root / "old-job/summary.json"
            history.parent.mkdir()
            history.write_text("preserved history")
            for index in range(8):
                report = diagnostics.persist_failure(root, f"job-{index}",
                    ValueError("oversized" * 10000), {"stage": "injected"})
                self.assertNotIn("diagnostic_error", report)
            paths = list((root / "_failure_diagnostics").glob("failure-*.json"))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.stat().st_size <= 4096 for path in paths))
            self.assertTrue(all(json.loads(path.read_text())["traceback_truncated"] for path in paths))
            self.assertEqual(history.read_text(), "preserved history")
            self.assertEqual(list(root.rglob("*.tmp")), [])

    def test_diagnostic_disk_failure_does_not_replace_original_error(self):
        with tempfile.TemporaryDirectory() as td, patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            evidence = diagnostics.persist_failure(Path(td), "job", TypeError("original"), {})
            self.assertEqual(evidence["diagnostic_error"], "OSError")
            self.assertIn("TypeError: original", evidence["traceback"])

    def test_actual_child_failure_traceback_and_batch_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inputs = root / "inputs"
            inputs.mkdir()
            for name in ("bad.clip", "good.clip"):
                (inputs / name).write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor = root / "controlled_vendor.py"
            vendor.write_text("import sys\nfrom pathlib import Path\n"
                "if Path(sys.argv[1]).name == 'bad.clip':\n    value = 42\n    value[0]\n"
                f"Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes({photoshop_bytes()!r})\n")
            request = ConversionRequest(str(inputs), str(root / "outputs"), ["psd"], workers=1,
                                        log_dir=str(root / "logs"))
            job = run_conversion_sync(request, vendor_script=vendor)
            self.assertEqual((job.summary.completed_files, job.summary.failed_files), (1, 1))
            bad = next(item for item in job.results if item.status == "failed")
            self.assertEqual(bad.outputs[0].format, "psd")
            self.assertLess(len(bad.error), 1100)
            self.assertIn("TypeError", bad.error)
            events = [json.loads(line) for line in Path(job.summary.events_path).read_text().splitlines()]
            event = next(row["payload"] for row in events if row["type"] == "conversion_attempt_failed")
            report = json.loads(Path(event["diagnostic_path"]).read_text())
            child = report["exception_context"]
            self.assertEqual(child["returncode"], 1)
            self.assertIn("value[0]", child["subprocess_traceback"])
            self.assertIn("TypeError", child["subprocess_traceback"])
            self.assertGreaterEqual(child["elapsed_ms"], 0)
            self.assertEqual(report["format"], "psd")
            self.assertFalse(report["canceled"])
            self.assertFalse((root / "outputs/bad.psd").exists())
            self.assertEqual(list((root / "outputs").glob(".*.tmp*")), [])

    def test_unexpected_worker_exception_is_persisted_and_counted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "fixture.clip"
            source.write_bytes(b"controlled")
            request = ConversionRequest(str(source), str(root / "outputs"), ["png"], workers=1,
                                        log_dir=str(root / "logs"))
            with patch.object(ConversionRunner, "_profiled_file_task", side_effect=TypeError("worker scalar")):
                job = run_conversion_sync(request)
            self.assertEqual(job.summary.failed_files, 1)
            events = [json.loads(line) for line in Path(job.summary.events_path).read_text().splitlines()]
            event = next(row["payload"] for row in events if row["type"] == "worker_failed")
            report = json.loads(Path(event["diagnostic_path"]).read_text())
            self.assertIn("TypeError: worker scalar", report["traceback"])
            self.assertEqual(report["stage"], "worker_future")

    def test_concise_subprocess_error_preserves_recovery_matching_text(self):
        process = type("Process", (), {"returncode": 1, "pid": 123})()
        text = "Traceback (most recent call last):\n  assert packing_type == (1, 4)\nAssertionError"
        error = ConverterProcessError(text, process, text, 15, 1)
        self.assertEqual(str(error), "AssertionError")
        self.assertIn("assert packing_type", error.recovery_message)

    def test_actual_assertion_traceback_still_allows_existing_psb_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "fixture.clip"
            source.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor = root / "controlled_vendor.py"
            vendor.write_text("import sys\nfrom pathlib import Path\n"
                "if sys.argv[sys.argv.index('--psd-version') + 1] == '1':\n"
                "    packing_type = 0\n    assert packing_type == (1, 4)\n"
                f"Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes({photoshop_bytes(version=2)!r})\n")
            job = run_conversion_sync(ConversionRequest(str(source), str(root / "outputs"), ["psd"],
                workers=1, log_dir=str(root / "logs")), vendor_script=vendor)
            self.assertEqual(job.summary.completed_files, 1)
            self.assertEqual(job.results[0].outputs[0].format, "psb")
            self.assertTrue((root / "outputs/fixture.psb").is_file())

    def test_render_failures_persist_stage_dimensions_and_memory_state(self):
        from psd_tools import PSDImage
        for error in (TypeError("'int' object is not subscriptable"), MemoryError("controlled allocation failure")):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                source = root / "fixture.clip"
                source.write_bytes(b"controlled")

                def engine(input_clip, output_psd, **kwargs):
                    output_psd.write_bytes(photoshop_bytes())
                    return type("Result", (), {"warnings": []})()

                request = ConversionRequest(str(source), str(root / "outputs"), ["png"], workers=1,
                                            log_dir=str(root / "logs"))
                with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=engine), \
                        patch.object(PSDImage, "composite", side_effect=error):
                    job = run_conversion_sync(request)
                self.assertEqual(job.summary.failed_files, 1)
                events = [json.loads(line) for line in Path(job.summary.events_path).read_text().splitlines()]
                event = next(row["payload"] for row in events if row["type"] == "flatten_failed")
                report = json.loads(Path(event["diagnostic_path"]).read_text())
                self.assertEqual(report["stage"], "psd_render")
                self.assertEqual(report["root_exception_type"], type(error).__name__)
                self.assertEqual(len(report["exception_context"]["dimensions"]), 2)
                self.assertIn("available_bytes", report["resource_state"])
                self.assertIn("disk_free_bytes", report)
                self.assertEqual(list((root / "outputs").glob("*.png")), [])

    def test_generated_groups_clipping_transparency_and_psb_paths(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import Group, PixelLayer
        from psd_tools.psd.image_resources import ImageResource, ResoulutionInfo
        from psd_tools.constants import Resource
        from clip_converter.flatten_outputs import export_flattened_formats

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for version, extension in ((1, "psd"), (2, "psb")):
                psd = PSDImage.new("RGBA", (16, 16))
                psd._record.header.version = version
                group = Group.new(psd, "controlled group")
                PixelLayer.frompil(Image.new("RGBA", (16, 16), (80, 120, 170, 128)), group, "base")
                clipped = PixelLayer.frompil(Image.new("RGBA", (16, 16), (150, 40, 70, 80)), group, "clipped")
                clipped.clipping = True
                # A scalar fixed-point value below one DPI safely falls back to vertical.
                psd.image_resources[Resource.RESOLUTION_INFO] = ImageResource(
                    key=Resource.RESOLUTION_INFO, data=ResoulutionInfo(horizontal=42, vertical=4718592))
                source = root / ("generated." + extension)
                psd.save(source)
                results, warnings = export_flattened_formats(source, root / ("output-" + extension),
                    ["png"], 90, 300, True, False)
                self.assertEqual(results[0].status, "written")
                with Image.open(results[0].path) as png:
                    self.assertEqual(png.size, (16, 16))
                    self.assertAlmostEqual(png.info["dpi"][0], 72, places=1)
                    self.assertEqual(png.convert("RGBA").tobytes(), PSDImage.open(source).composite(
                        force=True, ignore_preview=True).convert("RGBA").tobytes())


if __name__ == "__main__":
    unittest.main()
