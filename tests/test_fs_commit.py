from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.engine_upstream import ConversionCanceledError
from clip_converter.fs_commit import is_transient_lock_error, replace_when_unlocked, unlink_when_unlocked


def _sharing_violation(path) -> PermissionError:
    exc = PermissionError(13, "The process cannot access the file because it is being used by another process",
                          str(path), 32)
    exc.winerror = 32  # set by Python itself only on Windows
    return exc


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FsCommitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / ".a.tmp.psd"
        self.destination = self.root / "a.psd"
        self.source.write_bytes(b"new")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_replace_retries_transient_lock_then_commits(self) -> None:
        clock = FakeClock()
        real_replace = os.replace
        calls = []

        def flaky_replace(src, dst):
            calls.append(clock.now)
            if len(calls) < 4:
                raise _sharing_violation(src)
            real_replace(src, dst)

        with patch("clip_converter.fs_commit.os.replace", side_effect=flaky_replace):
            replace_when_unlocked(self.source, self.destination, sleep=clock.sleep, clock=clock)
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.destination.read_bytes(), b"new")
        self.assertFalse(self.source.exists())

    def test_replace_gives_up_after_timeout_with_clear_message(self) -> None:
        clock = FakeClock()
        with patch("clip_converter.fs_commit.os.replace", side_effect=lambda s, d: (_ for _ in ()).throw(
                _sharing_violation(s))):
            with self.assertRaises(PermissionError) as ctx:
                replace_when_unlocked(self.source, self.destination, timeout_seconds=10,
                                      sleep=clock.sleep, clock=clock)
        self.assertEqual(getattr(ctx.exception, "winerror", 32), 32)  # the attribute exists only on Windows
        self.assertIn("still locked after waiting 10s", str(ctx.exception))
        self.assertGreaterEqual(clock.now, 10)
        self.assertLess(clock.now, 13)
        self.assertTrue(self.source.exists())

    def test_non_transient_errors_are_not_retried(self) -> None:
        clock = FakeClock()
        with patch("clip_converter.fs_commit.os.replace", side_effect=FileNotFoundError("gone")) as mocked:
            with self.assertRaises(FileNotFoundError):
                replace_when_unlocked(self.source, self.destination, sleep=clock.sleep, clock=clock)
        self.assertEqual(mocked.call_count, 1)
        # Without a Windows error code a PermissionError is a real denial, not a sync lock.
        self.assertFalse(is_transient_lock_error(PermissionError("locked")))

    def test_cancel_stops_waiting(self) -> None:
        clock = FakeClock()
        cancel = threading.Event()
        cancel.set()
        with patch("clip_converter.fs_commit.os.replace", side_effect=lambda s, d: (_ for _ in ()).throw(
                _sharing_violation(s))) as mocked:
            with self.assertRaises(ConversionCanceledError):
                replace_when_unlocked(self.source, self.destination, cancel_event=cancel,
                                      sleep=clock.sleep, clock=clock)
        self.assertEqual(mocked.call_count, 1)
        self.assertTrue(self.source.exists())

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_real_open_handle_without_share_delete_is_waited_out(self) -> None:
        # Python's open() on Windows omits FILE_SHARE_DELETE, like Google Drive's upload handle.
        handle = self.source.open("rb")
        with self.assertRaises(PermissionError) as ctx:
            os.replace(self.source, self.destination)
        self.assertTrue(is_transient_lock_error(ctx.exception))
        timer = threading.Timer(0.6, handle.close)
        timer.start()
        try:
            replace_when_unlocked(self.source, self.destination, timeout_seconds=10)
        finally:
            timer.cancel()
            handle.close()
        self.assertEqual(self.destination.read_bytes(), b"new")
        self.assertFalse(self.source.exists())

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_unlink_waits_for_real_handle(self) -> None:
        handle = self.source.open("rb")
        timer = threading.Timer(0.6, handle.close)
        timer.start()
        try:
            unlink_when_unlocked(self.source, timeout_seconds=10)
        finally:
            timer.cancel()
            handle.close()
        self.assertFalse(self.source.exists())


if __name__ == "__main__":
    unittest.main()
