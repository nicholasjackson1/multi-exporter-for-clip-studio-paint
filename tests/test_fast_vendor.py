from __future__ import annotations

import io
import random
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from psd_tools.compression import decompress
from psd_tools.compression.rle import decode
from PIL import Image
from psd_tools.psd import PSD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter import fast_vendor  # noqa: E402
from clip_fixtures import L, build_clip  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
VENDOR_SCRIPT = PROJECT_DIR / "vendor" / "clip_to_psd" / "clip_to_psd.py"
LAUNCHER = PROJECT_DIR / "clip_converter" / "fast_vendor.py"


def _vendor_namespace():
    return runpy.run_path(str(VENDOR_SCRIPT), run_name="clip_to_psd_vendor")


def _lines(seed=11, count=3000):
    rng = random.Random(seed)
    for _ in range(count):
        n = rng.choice([1, 2, 3, 127, 128, 129, 130, 256, 257, 385, rng.randint(1, 1500)])
        alphabet = rng.choice([1, 2, 3, 256])
        out = bytearray()
        while len(out) < n:
            out += bytes([rng.randrange(alphabet)]) * rng.choice([1, 2, 3, 128, 129, 257, rng.randint(1, 300)])
        yield bytes(out[:n])


def _decoded_channels(path: Path):
    with path.open("rb") as handle:
        psd = PSD.read(handle)
    header = psd.header
    info = psd.layer_and_mask_information.layer_info
    channels = []
    for record, data in zip(info.layer_records, info.channel_image_data):
        for channel, image in zip(record.channel_info, data):
            if channel.id in (-2, -3):
                mask = record.mask_data
                width, height = mask.right - mask.left, mask.bottom - mask.top
            else:
                width, height = record.width, record.height
            pixels = (decompress(image.data, image.compression, width, height, header.depth, header.version)
                      if width > 0 and height > 0 else bytes(image.data))
            channels.append((record.name, (record.top, record.left, record.bottom, record.right), channel.id, pixels))
    merged = decompress(psd.image_data.data, psd.image_data.compression, header.width,
                        header.height * header.channels, header.depth, header.version)
    return channels, merged


class CompiledEncoderTests(unittest.TestCase):
    def test_encoder_decodes_to_the_same_bytes_as_the_vendored_encoder(self) -> None:
        original = _vendor_namespace()["rle_compress"]
        fast = fast_vendor.compiled_rle_compress(original)
        self.assertIsNotNone(fast)
        for line in _lines():
            n = len(line)
            expected, actual = bytearray(2 * n + 4), bytearray(2 * n + 4)
            expected_size = original(bytearray(line), n, 128, expected)
            actual_size = fast(bytearray(line), n, 128, actual)
            self.assertLessEqual(actual_size, 2 * n + 4)
            self.assertEqual(decode(bytes(actual[:actual_size]), n), line)
            self.assertEqual(decode(bytes(expected[:expected_size]), n), line)

    def test_encodes_only_the_requested_prefix_and_keeps_the_buffer_size(self) -> None:
        fast = fast_vendor.compiled_rle_compress(_vendor_namespace()["rle_compress"])
        buffer = bytearray(64)
        size = fast(bytearray(b"\x07" * 10 + b"\x01\x02\x03" + b"\xff" * 50), 10, 128, buffer)
        self.assertEqual(len(buffer), 64)
        self.assertEqual(decode(bytes(buffer[:size]), 10), b"\x07" * 10)
        self.assertEqual(fast(bytearray(), 0, 128, buffer), 0)

    def test_unusual_segment_limit_uses_the_vendored_encoder(self) -> None:
        calls = []

        def original(line, n, max_seg, buf):
            calls.append(max_seg)
            return 0

        fast_vendor.compiled_rle_compress(original)(b"abc", 3, 64, bytearray(8))
        self.assertEqual(calls, [64])

    def test_missing_compiled_encoder_keeps_the_vendored_function(self) -> None:
        def original(*_args):
            return 0

        namespace = {"rle_compress": original}
        with patch.dict(sys.modules, {"psd_tools.compression._rle": None}):
            self.assertFalse(fast_vendor.install(namespace))
        self.assertIs(namespace["rle_compress"], original)

    def test_install_ignores_code_without_the_vendored_function(self) -> None:
        self.assertFalse(fast_vendor.install({}))


class LauncherTests(unittest.TestCase):
    def test_layered_psd_has_the_same_pixels_as_the_vendored_converter(self) -> None:
        rng = np.random.default_rng(5)
        width, height = 600, 300
        noise = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        runs = np.zeros((height, width, 4), np.uint8)
        runs[:, :200] = (255, 0, 0, 255)
        runs[:, 200:257] = (0, 128, 255, 200)
        runs[50:129, 300:] = (9, 9, 9, 255)
        mask = np.zeros((height, width), np.uint8)
        mask[:, ::3] = 255
        preview = io.BytesIO()
        Image.fromarray(noise[::4, ::4, :3]).save(preview, format="PNG")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clip = build_clip(root / "fixture.clip", width, height, [
                L("noise", pixels=noise), L("runs", pixels=runs, mask=mask)], preview=preview.getvalue())
            outputs = {}
            for name, command in (("original", [str(VENDOR_SCRIPT)]), ("fast", [str(LAUNCHER), str(VENDOR_SCRIPT)])):
                psd = root / f"{name}.psd"
                result = subprocess.run(
                    [sys.executable, *command, str(clip), "-o", str(psd), "--sqlite-file", str(root / f"{name}.sqlite")],
                    cwd=root, capture_output=True, text=True, timeout=120, check=False)
                self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
                outputs[name] = _decoded_channels(psd)
            original_channels, original_merged = outputs["original"]
            fast_channels, fast_merged = outputs["fast"]
            self.assertGreaterEqual(len(original_channels), 8)
            self.assertEqual(fast_channels, original_channels)
            self.assertEqual(fast_merged, original_merged)

    def test_launcher_reports_converter_failures_like_the_vendored_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.clip"
            result = subprocess.run([sys.executable, str(LAUNCHER), str(VENDOR_SCRIPT), str(missing),
                                     "-o", str(Path(directory) / "out.psd")],
                                    capture_output=True, text=True, timeout=60, check=False)
            self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
