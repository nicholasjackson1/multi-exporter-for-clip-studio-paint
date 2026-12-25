from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import run as run_module
from clip_converter.models import ConversionJob, JobSummary
from clip_converter.preset_store import PresetStore
from clip_converter.request_builder import build_request


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.presets_path = self.tmp_path / "presets.json"
        self.store = PresetStore(self.presets_path)
        self.store.ensure_exists()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_formats_override_preset(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(
            [
                "convert",
                "input.clip",
                "--output",
                "out",
                "--preset",
                "preview_bundle",
                "--formats",
                "psd",
            ]
        )
        overrides = run_module._build_overrides(args)
        req = build_request(
            input_path="input.clip",
            output_path="out",
            preset_name=args.preset,
            preset_store=self.store,
            overrides=overrides,
            default_log_dir=self.tmp_path / "logs",
        )
        self.assertEqual(req.formats, ["psd"])

    def test_formats_accept_flat_psd(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(
            [
                "convert",
                "input.clip",
                "--output",
                "out",
                "--formats",
                "psd,flat_psd,jpeg",
            ]
        )
        overrides = run_module._build_overrides(args)
        req = build_request(
            input_path="input.clip",
            output_path="out",
            preset_name=args.preset,
            preset_store=self.store,
            overrides=overrides,
            default_log_dir=self.tmp_path / "logs",
        )
        self.assertEqual(req.formats, ["psd", "flat_psd", "jpeg"])

    def test_formats_accept_psb(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(
            [
                "convert",
                "input.clip",
                "--output",
                "out",
                "--formats",
                "psb,jpeg",
            ]
        )
        overrides = run_module._build_overrides(args)
        req = build_request(
            input_path="input.clip",
            output_path="out",
            preset_name=args.preset,
            preset_store=self.store,
            overrides=overrides,
            default_log_dir=self.tmp_path / "logs",
        )
        self.assertEqual(req.formats, ["psb", "jpeg"])
    def test_no_layered_psd_flag_parses(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(["convert", "input.clip", "--output", "out", "--no-layered-psd"])
        self.assertFalse(args.layered_psd)

    def test_allow_large_file_parallelism_flag_parses(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(["convert", "input.clip", "--output", "out", "--allow-large-file-parallelism"])
        self.assertTrue(args.allow_large_file_parallelism)

    def test_web_command_parsing(self) -> None:
        parser = run_module.build_parser()
        args = parser.parse_args(["web", "--host", "0.0.0.0", "--port", "9000"])
        self.assertEqual(args.command, "web")
        self.assertEqual(args.host, "0.0.0.0")
        self.assertEqual(args.port, 9000)

    def test_run_convert_returns_nonzero_for_failed_job_status(self) -> None:
        args = SimpleNamespace(
            input_path="input.clip",
            output="out",
            preset=None,
            formats="psd",
            workers=None,
            jpeg_quality=None,
            dpi=None,
            log_dir=None,
            vendor_script=None,
            overwrite=None,
            use_source_dpi=None,
            blank_psd_preview=None,
            layered_psd=None,
            continue_on_error=None,
            allow_large_file_parallelism=None,
            recursive=None,
            mirror_tree=None,
        )

        fake_summary = JobSummary(
            job_id="job-x",
            status="failed",
            total_files=0,
            failed_files=0,
            completed_files=0,
            skipped_files=0,
            canceled_files=0,
        )
        fake_job = ConversionJob(summary=fake_summary, results=[])

        with patch("run.build_request", return_value=object()), patch("run.run_conversion_sync", return_value=fake_job):
            code = run_module.run_convert(args)

        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
