from __future__ import annotations

import tempfile
import unittest
import struct
from pathlib import Path

from PIL import Image

from clip_converter.output_validation import inspect_output, output_is_healthy
from photoshop_fixtures import photoshop_bytes


class OutputValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_valid_psd_psb_and_pdf_signatures(self) -> None:
        psd = self.root / "good.psd"
        psd.write_bytes(photoshop_bytes())
        psb = self.root / "good.psb"
        psb.write_bytes(photoshop_bytes(version=2))
        pdf = self.root / "good.pdf"
        pdf.write_bytes(b"%PDF-1.7\nvalid test document\n%%EOF\n")
        self.assertTrue(output_is_healthy(psd, "psd"))
        self.assertTrue(output_is_healthy(psb, "psb"))
        self.assertTrue(output_is_healthy(pdf, "pdf"))

    def test_every_truncated_prefix_is_unhealthy_for_each_compression_and_version(self) -> None:
        for fmt, version in (("psd", 1), ("psb", 2), ("flat_psd", 1)):
            for compression in (0, 1, 2, 3):
                data = photoshop_bytes(version, compression)
                path = self.root / fmt
                path.write_bytes(data)
                self.assertTrue(output_is_healthy(path, fmt), (fmt, compression, inspect_output(path, fmt)))
                for length in range(len(data)):
                    with self.subTest(fmt=fmt, compression=compression, length=length):
                        path.write_bytes(data[:length])
                        self.assertFalse(output_is_healthy(path, fmt))

    def test_invalid_properties_and_section_lengths_are_rejected(self) -> None:
        valid = photoshop_bytes()
        for data in (valid[:14] + b"\0" * 8 + valid[22:],
                     valid[:26] + struct.pack(">I", 1000000) + valid[30:],
                     photoshop_bytes(2), valid[:38] + b"\0\x09" + valid[40:]):
            path = self.root / "bad.psd"
            path.write_bytes(data)
            self.assertFalse(output_is_healthy(path, "psd"))

    def test_real_psd_tools_documents_pass_without_compositing(self) -> None:
        from psd_tools import PSDImage
        from psd_tools.constants import Compression
        from unittest.mock import patch
        for version in (1, 2):
            path = self.root / f"real-{version}.psd"
            document = PSDImage.new("RGB", (4, 3), color=(10, 20, 30))
            document._record.header.version = version
            document.save(path)
            with patch.object(PSDImage, "open", side_effect=AssertionError("must not parse layers")):
                self.assertTrue(output_is_healthy(path, "psb" if version == 2 else "psd"))
        for compression in Compression:
            path = self.root / f"real-compression-{compression}.psd"
            # More than 64 KiB decoded, exercising bounded ZIP output chunks.
            PSDImage.frompil(Image.new("RGB", (512, 200), "blue"), compression=compression).save(path)
            self.assertTrue(output_is_healthy(path, "psd"), inspect_output(path, "psd"))

    def test_invalid_or_empty_outputs_have_clear_reason(self) -> None:
        empty = self.root / "empty.png"
        empty.write_bytes(b"")
        valid = self.root / "wrong.psd"
        valid.write_bytes(b"not a photoshop file")
        self.assertIn("empty", inspect_output(empty, "png")[1].lower())
        self.assertIn("signature", inspect_output(valid, "psd")[1].lower())

    def test_image_decoders_reject_corrupt_existing_output(self) -> None:
        image_path = self.root / "image.jpeg"
        Image.new("RGB", (4, 3), "blue").save(image_path, format="JPEG")
        self.assertTrue(output_is_healthy(image_path, "jpeg"))
        image_path.write_bytes(b"not an image")
        self.assertFalse(output_is_healthy(image_path, "jpeg"))

    def test_canvases_above_pillow_bomb_limit_are_healthy(self) -> None:
        # Scaled down: a 230M-pixel export exceeded Pillow's 179M default cap.
        previous = Image.MAX_IMAGE_PIXELS
        try:
            for fmt in ("jpeg", "png", "tiff"):
                path = self.root / f"large.{fmt}"
                Image.new("RGB", (300, 200), "red").save(path, format=fmt.upper())
                Image.MAX_IMAGE_PIXELS = 10_000  # 60,000 pixels is > 2x: Pillow raises
                self.assertEqual(inspect_output(path, fmt), (True, None))
        finally:
            Image.MAX_IMAGE_PIXELS = previous


if __name__ == "__main__":
    unittest.main()
