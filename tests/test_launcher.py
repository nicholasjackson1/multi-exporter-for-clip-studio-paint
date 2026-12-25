import io
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run


class LauncherTests(unittest.TestCase):
    def test_browser_waits_for_converter_health(self):
        responses = [
            OSError("not ready"),
            io.BytesIO(b'{"ok": true, "service": "another-app"}'),
            io.BytesIO(b'{"ok": true, "service": "clip-converter"}'),
        ]
        with patch.object(run, "urlopen", side_effect=responses) as health, patch.object(
            run.webbrowser, "open", return_value=True
        ) as browser:
            run._open_when_ready("http://127.0.0.1:8135", threading.Event())
        self.assertEqual(health.call_count, 3)
        browser.assert_called_once_with("http://127.0.0.1:8135")

    def test_failed_server_start_cancels_browser_wait(self):
        stopped = threading.Event()
        stopped.set()
        with patch.object(run, "urlopen") as health, patch.object(run.webbrowser, "open") as browser:
            run._open_when_ready("http://127.0.0.1:8135", stopped)
        health.assert_not_called()
        browser.assert_not_called()

    def test_existing_server_reopens_browser(self):
        args = run.build_parser().parse_args(["web"])
        with patch.object(run, "_is_web_server_running", return_value=True), patch.object(
            run.webbrowser, "open", return_value=True
        ) as browser:
            self.assertEqual(run.run_web(args), 0)
        browser.assert_called_once_with("http://127.0.0.1:8135")
