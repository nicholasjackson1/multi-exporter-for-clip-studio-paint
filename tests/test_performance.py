import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from clip_converter import performance as perf
from clip_converter.profile_vendor import Instrument, write
from clip_converter.resource_sampler import descendants, disk_bytes
from clip_converter.engine_upstream import run_clip_to_psd
from clip_converter.job_manager import ConversionRunner
from clip_converter.models import ConversionRequest
from clip_converter.output_validation import inspect_output


class PerformanceTests(unittest.TestCase):
    def test_child_reports_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            paths = [recorder.child_report() for _ in range(140)]
            self.assertEqual(len(recorder.child_reports), 128)
            self.assertEqual(recorder.child_reports_omitted, 12)
            self.assertEqual(len(set(paths[128:])), 1)

    def test_vendor_report_failure_preserves_success(self):
        from clip_converter import profile_vendor
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "generated.py"
            source.write_text("value = 1\n", encoding="utf-8")
            with patch.object(sys, "argv", ["profile_vendor", str(source), str(Path(directory) / "report.json")]), \
                    patch.object(perf.Recorder, "finish", side_effect=OSError("controlled diagnostic failure")):
                profile_vendor.main()

    def test_sampler_launch_failure_is_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            with patch.object(subprocess, "Popen", side_effect=OSError("controlled launch failure")):
                recorder.start_resources()
            self.assertIsNone(recorder.sampler)
            self.assertFalse(recorder.resources["available"])

    def test_stage_state_files_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(128):
                (root / ("state-" + str(index) + ".json")).write_text("{}")
            recorder = perf.Recorder(root)
            recorder.publish_stage("layer_compositing")
            self.assertEqual(len(list(root.glob("state-*.json"))), 128)
            self.assertEqual(recorder.sample_stage, "layer_compositing")

    def test_disk_probe_distinguishes_arbitrary_output_folder_from_temporary_area(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "Exports"
            root.mkdir()
            (root / "generated.png").write_bytes(b"committed output")
            (root / ".generated.uuid.tmp.png").write_bytes(b"pending")
            self.assertEqual(disk_bytes([str(root)], output_roots=[str(root)]), (7, False))
            self.assertEqual(disk_bytes([directory], output_roots=[str(root)]), (7, False))
            self.assertEqual(disk_bytes([str(root)])[0], 23)

    def test_component_psb_reencodes_rle_and_masks(self):
        from PIL import Image
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        spec = importlib.util.spec_from_file_location("component_benchmark", APP / "scripts/benchmark_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "generated.psd"
            document = PSDImage.new("RGBA", (8, 8))
            layer = PixelLayer.frompil(Image.new("RGBA", (8, 8), (37, 100, 170, 128)), document)
            layer.create_mask(Image.new("L", (8, 8), 177))
            document.save(source)
            document = PSDImage.open(source)
            expected = document.composite(force=True, ignore_preview=True).tobytes()
            merged = document.topil().tobytes()
            module.set_component_version(document, 2)
            target = source.with_suffix(".psb")
            document.save(target)
            reopened = PSDImage.open(target)
            self.assertEqual(reopened.version, 2)
            self.assertEqual(reopened.composite(force=True, ignore_preview=True).tobytes(), expected)
            self.assertEqual(reopened.topil().tobytes(), merged)
            self.assertEqual(reopened[0].mask.topil().tobytes(), PSDImage.open(source)[0].mask.topil().tobytes())

    def test_nested_timings_failures_and_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            with perf.bind(recorder):
                with perf.stage("outer"):
                    with perf.stage("lock_wait", "waiting"):
                        time.sleep(0.002)
                    with self.assertRaisesRegex(ValueError, "SECRET"):
                        with perf.stage("failure"):
                            raise ValueError("SECRET private path and artwork name")
            row = recorder.finish(Path(directory) / "report.json")
            self.assertGreater(row["stages"]["outer"]["inclusive_ns"], row["stages"]["outer"]["exclusive_ns"])
            self.assertEqual(row["stages"]["failure"]["failed_calls"], 1)
            self.assertNotIn("SECRET", json.dumps(row))
            self.assertNotIn(directory, json.dumps(row))
            self.assertIsNone(perf.current())

    def test_disabled_save_retains_original_argument(self):
        class Fake:
            def save(self, path, **kwargs):
                self.path, self.kwargs = path, kwargs
        image = Fake()
        perf.save_image(image, Path("generated.png"), format="PNG")
        self.assertEqual(image.path, "generated.png")

    def test_external_sampler_excludes_owned_launcher_subtree(self):
        self.assertEqual(descendants({10: 1, 20: 10, 21: 20, 30: 10, 31: 30}, 10, 20), {10, 30, 31})

    def test_disk_probe_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "generated").write_bytes(b"123")
            self.assertEqual(disk_bytes([root]), (3, False))
            self.assertTrue(disk_bytes([root], limit=0)[1])

    def test_vendor_instrumentation_preserves_bytes_and_failure(self):
        code = '''import io, zlib
def rle_compress(data):
    return data[::-1]
def extract_csp():
    handle = io.BytesIO()
    handle.write(zlib.decompress(zlib.compress(b"generated")))
    return rle_compress(handle.getvalue())
'''
        namespace = {"_profile_timed": perf.timed, "_profile_call": perf.call, "_profile_write": write}
        tree = ast.fix_missing_locations(Instrument().visit(ast.parse(code)))
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            with perf.bind(recorder):
                exec(compile(tree, "generated", "exec"), namespace)
                self.assertEqual(namespace["extract_csp"](), b"detareneg")
            self.assertIn("rle_compression", recorder.stages)
            self.assertIn("sqlite_extraction_write", recorder.stages)

    def test_actual_converter_wrapper_and_child_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor = root / "generated_vendor.py"
            (root / "generated.clip").write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            (root / "controlled_helper.py").write_text('VALUE = b"generated"\n', encoding="utf-8")
            vendor.write_text('import pathlib, sys, controlled_helper\n'
                'def extract_csp():\n'
                '    pathlib.Path(sys.argv[sys.argv.index("-o")+1]).write_bytes(controlled_helper.VALUE)\n'
                'extract_csp()\n', encoding="utf-8")
            recorder = perf.Recorder(root / "profile")
            with perf.bind(recorder):
                result = run_clip_to_psd(root / "generated.clip", root / "generated.psd", vendor_script=vendor)
            report = recorder.finish(root / "report.json")
            self.assertEqual((root / "generated.psd").read_bytes(), b"generated")
            self.assertIn("source_conversion", report["children"][0]["stages"])
            self.assertEqual(result.stderr, "")

    def test_generated_pdf_embedded_properties(self):
        from PIL import Image
        spec = importlib.util.spec_from_file_location("component_pdf_benchmark", APP / "scripts/benchmark_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "generated.pdf"
            Image.new("RGB", (16, 8), (37, 100, 170)).save(output, format="PDF", resolution=300)
            self.assertEqual(module.pdf_image_properties(output.read_bytes()), [{"Width": 16,
                "Height": 8, "BitsPerComponent": 8, "ColorSpace": "/DeviceRGB", "Filter": "/DCTDecode"}])

    def test_real_windows_sampler_collects_without_recording_paths(self):
        if sys.platform != "win32":
            self.skipTest("Windows sampler")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = perf.Recorder(root / "profile")
            recorder.start_resources([root])
            allocated = bytearray(8 * 1024 * 1024)
            child = subprocess.Popen([sys.executable, "-c", "import time; x=bytearray(4000000); time.sleep(.8)"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                (root / "temporary").write_bytes(allocated)
                time.sleep(0.45)
                report = recorder.finish(root / "report.json")
            finally:
                child.wait(timeout=5)
            self.assertTrue(report["resources"]["available"])
            self.assertGreater(report["resources"]["sampled_peak_bytes"]["children"]["working_set"], 0)
            self.assertGreaterEqual(report["resources"]["temporary_disk_peak_bytes"], len(allocated))
            self.assertNotIn(directory, json.dumps(report))

    def test_runner_preserves_results_and_queue_skip_validation(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "generated.clip"
            source.write_bytes(b"disposable stub; no clip ingestion claim")
            out = root / "outputs"
            out.mkdir()
            Image.new("RGB", (2, 2)).save(out / "generated.png")
            request = ConversionRequest(str(source), str(out), ["png"], workers=1, log_dir=str(root / "logs"))
            result = ConversionRunner(profile_dir=root / "profile", profile_temp_roots=[out]).run(request)
            self.assertEqual(result.summary.skipped_files, 1)
            report = json.loads(next((root / "profile").rglob("performance.json")).read_text())
            self.assertIn("queue_wait", report["stages"])
            self.assertIn("output_validation", report["stages"])
            self.assertIsNone(report["first_output_ns"])

    def test_layered_first_output_is_commit_not_cleanup_or_intermediate(self):
        from PIL import Image
        from psd_tools import PSDImage
        from clip_converter import job_manager
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "generated.clip"
            source.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)  # framing-only stub
            fixture = root / "generated_fixture.psd"
            PSDImage.frompil(Image.new("RGB", (2, 2), (37, 100, 170))).save(fixture)
            vendor = root / "generated_vendor.py"
            vendor.write_text('import shutil, sys\ndef extract_csp():\n'
                f'    shutil.copyfile({str(fixture)!r}, sys.argv[sys.argv.index("-o")+1])\n'
                'extract_csp()\n', encoding="utf-8")
            for fmt in ("psd", "png"):
                observed = []
                def check_cleanup(*args, **kwargs):
                    observed.append(perf.current().first_output_ns is not None)
                    return None
                request = ConversionRequest(str(source), str(root / fmt), [fmt], workers=1,
                    log_dir=str(root / (fmt + "_logs")))
                with patch.object(job_manager, "_report_temp_cleanup", side_effect=check_cleanup) as cleanup:
                    result = ConversionRunner(vendor_script=vendor, profile_dir=root / (fmt + "_profile")).run(request)
                self.assertEqual(result.summary.completed_files, 1, result.results)
                cleanup.assert_called()
                # The framing-only stub has no layer database, so PNG uses the legacy
                # PSD fallback; cleaning up that intermediate is never first output.
                self.assertEqual(observed[0], fmt == "psd")
                if fmt == "psd":
                    self.assertTrue(observed[-1])

    def test_cancel_request_observation_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            event = threading.Event()
            recorder.watch_cancellation(event)
            event.set()
            perf.cancellation(event, "request", requested=True)
            perf.cancellation(event, "cancel_observed_test")
            report = recorder.finish(Path(directory) / "report.json", event)
            self.assertGreaterEqual(report["boundaries_ns"]["cancel_observed_test"], report["boundaries_ns"]["cancellation_requested"])
            self.assertNotIn(id(event), perf._events)

    def test_profiled_flat_encoders_match_uninstrumented_pixels(self):
        from PIL import Image
        from psd_tools import PSDImage
        from clip_converter.flatten_outputs import export_flattened_formats
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("RGBA", (16, 16), (37, 100, 170, 128))
            source = root / "generated.psd"
            PSDImage.frompil(image).save(source)
            formats = ["flat_psd", "png", "tiff", "jpeg", "pdf"]
            plain, _ = export_flattened_formats(source, root / "plain", formats, 90, 300, False, False)
            recorder = perf.Recorder(root / "profile")
            with perf.bind(recorder):
                measured, _ = export_flattened_formats(source, root / "measured", formats, 90, 300, False, False)
            self.assertEqual([row.status for row in plain], [row.status for row in measured])
            self.assertEqual(recorder.stages["layer_compositing"]["calls"], 1)
            for expected, actual in zip(plain, measured):
                self.assertTrue(inspect_output(Path(actual.path), actual.format)[0])
                if actual.format == "pdf":
                    self.assertEqual(Path(expected.path).read_bytes().count(b"/DCTDecode"), Path(actual.path).read_bytes().count(b"/DCTDecode"))
                elif actual.format == "flat_psd":
                    self.assertEqual(PSDImage.open(expected.path).topil().tobytes(), PSDImage.open(actual.path).topil().tobytes())
                else:
                    with Image.open(expected.path) as left, Image.open(actual.path) as right:
                        self.assertEqual(left.tobytes(), right.tobytes())
                        self.assertEqual(left.info.get("dpi"), right.info.get("dpi"))

    def test_profiled_lock_cancel_does_not_start_render(self):
        from clip_converter import flatten_outputs as flat
        with tempfile.TemporaryDirectory() as directory:
            recorder = perf.Recorder(directory)
            event = threading.Event()
            recorder.watch_cancellation(event)
            def cancel():
                event.set()
                perf.cancellation(event, "request", requested=True)
            flat._FLATTEN_EXPORT_LOCK.acquire()
            timer = threading.Timer(0.03, cancel)
            timer.start()
            try:
                with perf.bind(recorder), patch.object(flat, "_load_flattened_image") as render:
                    with self.assertRaises(flat.FlattenCanceledError):
                        flat.export_flattened_formats(Path("generated.psd"), Path(directory) / "out", ["png"], 90, 300, False, False, cancel_event=event)
                    render.assert_not_called()
            finally:
                flat._FLATTEN_EXPORT_LOCK.release()
                timer.join()
            report = recorder.finish(Path(directory) / "report.json", event)
            self.assertEqual(report["stages"]["flatten_lock_wait"]["category"], "waiting")
            self.assertIn("cancel_observed_flatten_boundary", report["boundaries_ns"])

    def test_controlled_native_manifest_rejects_production_and_traversal(self):
        spec = importlib.util.spec_from_file_location("clip_benchmark", APP / "scripts/benchmark_clip_exports.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"origin": "production", "production_artwork": True}))
            with self.assertRaises(ValueError):
                module.controlled_sources(root)
            manifest.write_text(json.dumps({"origin": "generated_in_clip_studio", "production_artwork": False,
                "fixtures": [{"file": "../private.clip", "sha256": "none"}]}))
            with self.assertRaises(ValueError):
                module.controlled_sources(root)


if __name__ == "__main__":
    unittest.main()
