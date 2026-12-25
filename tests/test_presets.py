from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.preset_store import PresetStore
from clip_converter.request_builder import build_request


class PresetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "presets.json"
        self.store = PresetStore(self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_defaults_are_created(self) -> None:
        presets = self.store.load_raw()
        self.assertIn("psd_only", presets)
        self.assertIn("preview_bundle", presets)
        self.assertIn("print_bundle", presets)
        self.assertIn("large_clip_safe", presets)
        self.assertIn("allow_large_file_parallelism", presets["psd_only"])
        self.assertFalse(bool(presets["psd_only"]["allow_large_file_parallelism"]))

    def test_invalid_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save_raw({"bad": {"formats": ["psd"], "unexpected": 1}})

    def test_boolean_preset_fields_reject_truthy_strings(self) -> None:
        with self.assertRaisesRegex(ValueError, "overwrite must be a boolean"):
            self.store.save_raw({"unsafe": {"formats": ["psd"], "overwrite": "false"}})

    def test_loading_existing_presets_does_not_rewrite_the_file(self) -> None:
        original = '{"custom": {"formats": ["png"], "description": "Proofs"}}\n'
        self.path.write_text(original, encoding="utf-8")
        self.assertIn("psd_only", self.store.load_raw())
        self.assertEqual(self.path.read_text(encoding="utf-8"), original)

    def test_custom_preset_create_update_rename_and_delete(self) -> None:
        created = self.store.create_custom(
            "Web Proof", {"formats": ["png", "jpeg"], "jpeg_quality": 82}, "Quick client review files."
        )
        self.assertEqual(created["Web Proof"]["formats"], ["png", "jpeg"])
        self.assertEqual(created["Web Proof"]["description"], "Quick client review files.")

        updated = self.store.update_custom(
            "Web Proof", "Web Proof 2", {"formats": ["png"]}, "Updated proof settings."
        )
        self.assertNotIn("Web Proof", updated)
        self.assertEqual(updated["Web Proof 2"]["description"], "Updated proof settings.")
        self.assertNotIn("Web Proof 2", self.store.delete_custom("Web Proof 2"))

    def test_custom_presets_cannot_overwrite_or_delete_builtins(self) -> None:
        with self.assertRaisesRegex(ValueError, "Built-in presets are protected"):
            self.store.create_custom("psd_only", {"formats": ["png"]})
        with self.assertRaisesRegex(ValueError, "Built-in presets cannot be edited"):
            self.store.update_custom("psd_only", "renamed", {"formats": ["png"]})
        with self.assertRaisesRegex(ValueError, "Built-in presets cannot be deleted"):
            self.store.delete_custom("psd_only")

    def test_duplicate_names_and_invalid_metadata_are_rejected(self) -> None:
        self.store.create_custom("Web Proof", {"formats": ["png"]})
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.create_custom("web proof", {"formats": ["jpeg"]})
        with self.assertRaisesRegex(ValueError, "description must be 240"):
            self.store.create_custom("Too Much", {"formats": ["png"]}, "x" * 241)

    def test_atomic_save_failure_preserves_the_previous_file(self) -> None:
        self.store.create_custom("Web Proof", {"formats": ["png"]})
        before = self.path.read_bytes()
        with patch("clip_converter.preset_store.os.replace", side_effect=OSError("simulated replace failure")):
            with self.assertRaisesRegex(OSError, "simulated replace failure"):
                self.store.create_custom("Print Proof", {"formats": ["tiff"]})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.glob(f".{self.path.name}.*.tmp")), [])

    def test_custom_preset_settings_are_used_by_job_request_builder(self) -> None:
        self.store.create_custom(
            "Client Preview",
            {"formats": ["jpeg"], "workers": 2, "jpeg_quality": 84, "overwrite": False},
            "Small preview exports.",
        )
        request = build_request(
            input_path="source.clip",
            output_path="exports",
            preset_name="Client Preview",
            preset_store=self.store,
            overrides={"formats": ["png"], "workers": None, "overwrite": False},
            default_log_dir=self.path.parent / "logs",
        )
        self.assertEqual(request.formats, ["png"])
        self.assertEqual(request.workers, 2)
        self.assertEqual(request.jpeg_quality, 84)
        self.assertFalse(request.overwrite)


if __name__ == "__main__":
    unittest.main()
