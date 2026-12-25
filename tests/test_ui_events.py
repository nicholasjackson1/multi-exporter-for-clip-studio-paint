import shutil
import subprocess
import unittest
from pathlib import Path


class UiEventTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js required for embedded UI behavioral test")
    def test_event_bounds_pagination_and_failure_context(self):
        result = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("ui_events.cjs"))],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
