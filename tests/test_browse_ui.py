import shutil
import subprocess
import unittest
from pathlib import Path


class BrowseUiTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js required for Browse UI behavior tests")
    def test_handlers_and_path_return_survive_failed_or_hung_startup(self):
        result = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("browse_ui.cjs"))],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
