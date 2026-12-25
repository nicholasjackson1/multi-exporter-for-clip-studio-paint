from __future__ import annotations

import io
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter import flatten_outputs
from clip_converter.fidelity import compare_with_preview, fidelity_warning, read_canvas_preview


def _gradient(width: int, height: int) -> np.ndarray:
    ramp = np.tile(np.linspace(0, 255, width, dtype=np.float32), (height, 1))
    rgba = np.zeros((height, width, 4), np.uint8)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = ramp.astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


class FidelityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.full = _gradient(1600, 800)
        self.preview = _png(np.asarray(Image.fromarray(self.full, "RGBA").resize((400, 200), Image.BOX)))

    def test_matching_render_passes(self) -> None:
        stats = compare_with_preview(Image.fromarray(self.full, "RGBA"), self.preview)
        self.assertTrue(stats["ok"], stats)
        self.assertLess(stats["worst_band_diff"], 1.0)
        self.assertIsNone(fidelity_warning(stats))

    def test_shadow_shift_is_reported(self) -> None:
        darker = self.full.copy()
        shadows = darker[..., 0] < 64
        darker[..., :3][shadows] = np.clip(darker[..., :3][shadows].astype(int) - 6, 0, 255)
        stats = compare_with_preview(Image.fromarray(darker, "RGBA"), self.preview)
        self.assertFalse(stats["ok"])
        message = fidelity_warning(stats)
        self.assertIn("darker", message)
        self.assertIn("shadows", message)

    def test_transparency_is_compared_on_white(self) -> None:
        clear = self.full.copy()
        clear[..., 3] = 0
        white_preview = _png(np.full((200, 400, 4), 255, np.uint8))
        self.assertTrue(compare_with_preview(Image.fromarray(clear, "RGBA"), white_preview)["ok"])

    def test_unusable_previews_are_skipped(self) -> None:
        image = Image.fromarray(self.full, "RGBA")
        self.assertIsNone(compare_with_preview(image, b"not an image"))
        self.assertIsNone(compare_with_preview(image, _png(np.zeros((300, 300, 4), np.uint8))))  # other aspect
        self.assertIsNone(compare_with_preview(image, _png(np.zeros((20, 40, 4), np.uint8))))    # too small

    def test_read_canvas_preview(self) -> None:
        db = sqlite3.connect(":memory:")
        clip = types.SimpleNamespace(db=db)
        self.assertIsNone(read_canvas_preview(clip))
        db.execute("create table CanvasPreview(ImageData BLOB)")
        db.execute("insert into CanvasPreview values (?)", (self.preview,))
        self.assertEqual(read_canvas_preview(clip), self.preview)

    def test_export_adds_warning_but_still_writes(self) -> None:
        darker = self.full.copy()
        darker[..., :3] = np.clip(darker[..., :3].astype(int) - 10, 0, 255)
        rendered = (Image.fromarray(darker, "RGBA"), None, 300, [], self.preview)
        with tempfile.TemporaryDirectory() as tmp, patch.object(flatten_outputs, "_render_clip_image", return_value=rendered):
            results, warnings = flatten_outputs.export_flattened_formats(
                psd_path=None, output_base=Path(tmp) / "art", formats=["png"], jpeg_quality=90, dpi=300,
                use_source_dpi=False, overwrite=False, source_clip=Path(tmp) / "art.clip")
            self.assertEqual(results[0].status, "written")
            self.assertTrue(any(w.startswith("Fidelity check:") for w in warnings), warnings)
        ok_render = (Image.fromarray(self.full, "RGBA"), None, 300, [], self.preview)
        with tempfile.TemporaryDirectory() as tmp, patch.object(flatten_outputs, "_render_clip_image", return_value=ok_render):
            _, warnings = flatten_outputs.export_flattened_formats(
                psd_path=None, output_base=Path(tmp) / "art", formats=["png"], jpeg_quality=90, dpi=300,
                use_source_dpi=False, overwrite=False, source_clip=Path(tmp) / "art.clip")
            self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
