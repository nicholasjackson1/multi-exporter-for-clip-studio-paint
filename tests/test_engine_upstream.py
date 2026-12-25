from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.engine_upstream import ConversionCanceledError, run_clip_to_psd


class _FakeProcess:
    def __init__(self):
        self.returncode = None
        self.killed = False

    def poll(self):
        return None

    def kill(self):
        self.killed = True
        self.returncode = -9

    def communicate(self):
        return "", ""


class _FakeProcessSuccess:
    def __init__(self):
        self.returncode = None
        self._poll_count = 0

    def poll(self):
        self._poll_count += 1
        if self._poll_count > 1:
            self.returncode = 0
            return 0
        return None

    def kill(self):
        self.returncode = -9

    def communicate(self, timeout=None):
        return b"", b""


class EngineUpstreamTests(unittest.TestCase):
    def test_sqlite_cleanup_failure_is_reported_without_hiding_success(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, vendor = root / "a.clip", root / "vendor.py"
            source.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor.write_text("# controlled", encoding="utf-8")
            original_temporary = tempfile.NamedTemporaryFile
            def temporary(**kwargs):
                return original_temporary(dir=root, **kwargs)
            with patch("clip_converter.engine_upstream.tempfile.NamedTemporaryFile", side_effect=temporary), patch(
                    "clip_converter.engine_upstream.subprocess.Popen", return_value=_FakeProcessSuccess()), patch.object(
                    Path, "unlink", side_effect=PermissionError("controlled cleanup denial")):
                result = run_clip_to_psd(source, root / "a.psd", vendor_script=vendor, poll_interval_seconds=0.05)
            self.assertTrue(any("Temporary SQLite" in warning for warning in result.warnings))
            self.assertTrue(Path(result.sqlite_file).exists())

    def test_truncated_source_is_rejected_before_subprocess_or_output_creation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, vendor, output = root / "a.clip", root / "vendor.py", root / "new" / "a.psd"
            vendor.write_text("# controlled", encoding="utf-8")
            for raw in (b"clip", b"CSFCHUNK" + b"\0" * 16,
                        b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 4 + b"\0\0\0\x04" + b"x"):
                source.write_bytes(raw)
                with patch("clip_converter.engine_upstream.subprocess.Popen") as process:
                    with self.assertRaises(ValueError):
                        run_clip_to_psd(source, output, vendor_script=vendor)
                process.assert_not_called()
                self.assertFalse(output.parent.exists())

    def test_vendor_logged_content_error_cannot_report_success(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, vendor = root / "a.clip", root / "vendor.py"
            source.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor.write_text("# controlled", encoding="utf-8")
            def launch(*args, **kwargs):
                kwargs["stderr"].write(b"ERROR:root:can't parse bitmap id=controlled\n")
                return _FakeProcessSuccess()
            with patch("clip_converter.engine_upstream.subprocess.Popen", side_effect=launch):
                with self.assertRaisesRegex(RuntimeError, "content errors"):
                    run_clip_to_psd(source, root / "a.psd", vendor_script=vendor, poll_interval_seconds=0.05)

    def test_run_clip_to_psd_cancels_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_clip = root / "in.clip"
            output_psd = root / "out.psd"
            vendor_script = root / "clip_to_psd.py"

            input_clip.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor_script.write_text("print('fake')", encoding="utf-8")

            cancel_event = threading.Event()

            fake_proc = _FakeProcess()
            def launch(*args, **kwargs):
                cancel_event.set()
                return fake_proc
            with patch("clip_converter.engine_upstream.subprocess.Popen", side_effect=launch):
                with self.assertRaises(ConversionCanceledError):
                    run_clip_to_psd(
                        input_clip=input_clip,
                        output_psd=output_psd,
                        vendor_script=vendor_script,
                        cancel_event=cancel_event,
                    )

            self.assertTrue(fake_proc.killed)

    def test_run_clip_to_psd_uses_temp_sqlite_and_psd_version_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_clip = root / "in.clip"
            output_psd = root / "out.psb"
            vendor_script = root / "clip_to_psd.py"

            input_clip.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor_script.write_text("print('fake')", encoding="utf-8")

            captured_command = {"value": []}

            def fake_popen(command, **kwargs):
                captured_command["value"] = list(command)
                return _FakeProcessSuccess()

            with patch("clip_converter.engine_upstream.subprocess.Popen", side_effect=fake_popen):
                result = run_clip_to_psd(
                    input_clip=input_clip,
                    output_psd=output_psd,
                    vendor_script=vendor_script,
                    psd_version=2,
                )

            self.assertIn("--sqlite-file", captured_command["value"])
            self.assertIn("--psd-version", captured_command["value"])
            self.assertIn("2", captured_command["value"])
            self.assertNotIn("--icc-profile", captured_command["value"])
            self.assertFalse(Path(result.sqlite_file).exists())

    def test_run_clip_to_psd_passes_icc_profile_file_and_removes_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_clip = root / "in.clip"
            vendor_script = root / "clip_to_psd.py"
            input_clip.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
            vendor_script.write_text("print('fake')", encoding="utf-8")
            seen = {}

            def fake_popen(command, **kwargs):
                path = Path(command[command.index("--icc-profile") + 1])
                seen["bytes"] = path.read_bytes()
                seen["path"] = path
                return _FakeProcessSuccess()

            with patch("clip_converter.engine_upstream.subprocess.Popen", side_effect=fake_popen):
                run_clip_to_psd(input_clip=input_clip, output_psd=root / "out.psd",
                                vendor_script=vendor_script, icc_profile=b"profile-bytes")

            self.assertEqual(seen["bytes"], b"profile-bytes")
            self.assertFalse(seen["path"].exists())


if __name__ == "__main__":
    unittest.main()
