from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.browse_state import BrowseLocationStore


class BrowseLocationStoreTests(unittest.TestCase):
    def test_remembered_locations_survive_store_recreation_and_are_separate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            input_dir = root / "inputs"
            output_dir = root / "exports"
            input_dir.mkdir()
            output_dir.mkdir()
            selected_file = input_dir / "art.clip"
            selected_file.write_bytes(b"clip")
            state_path = root / "settings" / "browse.json"

            first_store = BrowseLocationStore(state_path)
            first_store.remember("input_file", str(selected_file))
            first_store.remember("output_folder", str(output_dir))

            reopened_store = BrowseLocationStore(state_path)
            self.assertEqual(reopened_store.get("input_file"), str(input_dir.resolve()))
            self.assertEqual(reopened_store.get("output_folder"), str(output_dir.resolve()))
            self.assertIsNone(reopened_store.get("input_folder"))


if __name__ == "__main__":
    unittest.main()
