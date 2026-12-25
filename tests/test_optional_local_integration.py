from __future__ import annotations

import json
import unittest
from pathlib import Path

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.discovery import discover_clip_files


class OptionalLocalIntegrationTests(unittest.TestCase):
    def test_local_samples_if_configured(self) -> None:
        config_path = Path(__file__).resolve().parent / "local_samples.json"
        if not config_path.exists():
            self.skipTest("local_samples.json not configured; skipping optional integration test.")

        data = json.loads(config_path.read_text(encoding="utf-8"))
        # Unset keys must not become Path("") (the current directory).
        sample_single = Path(data["sample_single"]) if data.get("sample_single") else None
        sample_folder = Path(data["sample_folder"]) if data.get("sample_folder") else None

        if not (sample_single and sample_single.exists()) and not (sample_folder and sample_folder.exists()):
            self.skipTest("Configured sample paths do not exist on this machine.")

        if sample_single and sample_single.exists():
            files = discover_clip_files(sample_single)
            self.assertGreaterEqual(len(files), 1)

        if sample_folder and sample_folder.exists():
            files = discover_clip_files(sample_folder, recursive=True)
            self.assertGreaterEqual(len(files), 1)


if __name__ == "__main__":
    unittest.main()