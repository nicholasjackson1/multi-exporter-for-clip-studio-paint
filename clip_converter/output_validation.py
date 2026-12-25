from __future__ import annotations

from pathlib import Path
import struct
import zlib
from typing import Optional, Tuple

from . import performance as perf


def _inspect_photoshop(handle, size: int, fmt: str) -> None:
    """Check container bounds and merged image completeness without rendering layers.

    Adobe's PSD/PSB specification defines three length-prefixed sections after
    the 26-byte header. Seek over those sections, never allocate their payloads.
    This is a structural check, not a guarantee of layer/effect fidelity.
    """
    def read_exact(length: int) -> bytes:
        data = handle.read(length)
        if len(data) != length:
            raise ValueError("Photoshop file is truncated.")
        return data

    header = read_exact(6)
    if header[:4] != b"8BPS":
        raise ValueError("Photoshop signature is missing.")
    version = int.from_bytes(header[4:6], "big")
    if version != (2 if fmt == "psb" else 1):
        raise ValueError(f"Photoshop version {version} does not match {fmt}.")
    reserved, channels, height, width, depth, mode = struct.unpack(">6sHIIHH", read_exact(20))
    max_dimension = 300000 if version == 2 else 30000
    if (reserved != b"\0" * 6 or not 1 <= channels <= 56
            or not 1 <= height <= max_dimension or not 1 <= width <= max_dimension
            or depth not in {1, 8, 16, 32} or mode not in {0, 1, 2, 3, 4, 7, 8, 9}):
        raise ValueError("Photoshop header contains invalid image properties.")
    for name, length_bytes in (("color data", 4), ("image resources", 4),
                               ("layer/mask data", 8 if version == 2 else 4)):
        length = int.from_bytes(read_exact(length_bytes), "big")
        end = handle.tell() + length
        if end > size:
            raise ValueError(f"Photoshop {name} section is truncated.")
        handle.seek(end)

    compression = int.from_bytes(read_exact(2), "big")
    row_bytes = (width * depth + 7) // 8
    expected_bytes = row_bytes * height * channels
    remaining = size - handle.tell()
    if compression == 0:
        if remaining < expected_bytes:
            raise ValueError("Photoshop raw image data is truncated.")
    elif compression == 1:
        count_bytes = 4 if version == 2 else 2
        rows = height * channels
        table_bytes = rows * count_bytes
        if remaining < table_bytes:
            raise ValueError("Photoshop RLE row table is truncated.")
        encoded_bytes = 0
        # Read bounded chunks even for a PSB with millions of channel rows.
        for start in range(0, rows, 16384):
            chunk = read_exact(min(16384, rows - start) * count_bytes)
            for (length,) in struct.iter_unpack(">I" if version == 2 else ">H", chunk):
                if length == 0:
                    raise ValueError("Photoshop RLE row is empty.")
                encoded_bytes += length
        if remaining - table_bytes < encoded_bytes:
            raise ValueError("Photoshop RLE image data is truncated.")
    elif compression in {2, 3}:
        # ZIP has no outer length. Verify its end/checksum and decoded size in
        # bounded chunks; do not allocate a full-canvas decoded buffer.
        decoder = zlib.decompressobj()
        decoded_bytes = 0
        while not decoder.eof:
            chunk = handle.read(65536)
            if not chunk:
                raise ValueError("Photoshop ZIP image data is truncated.")
            while chunk:
                decoded_bytes += len(decoder.decompress(chunk, 65536))
                if decoded_bytes > expected_bytes:
                    raise ValueError("Photoshop ZIP image data exceeds canvas size.")
                chunk = decoder.unconsumed_tail
        if decoded_bytes != expected_bytes:
            raise ValueError("Photoshop ZIP image data does not match canvas size.")
    else:
        raise ValueError(f"Unsupported Photoshop compression {compression}.")


@perf.timed("output_validation")
def inspect_output(path: Path, output_format: str) -> Tuple[bool, Optional[str]]:
    """Return whether an existing export has a readable format signature/content."""
    path = Path(path)
    if not path.is_file():
        return False, "Output file is missing."
    try:
        if path.stat().st_size <= 0:
            return False, "Output file is empty."
        fmt = str(output_format).lower()
        if fmt in {"psd", "psb", "flat_psd"}:
            with path.open("rb") as handle:
                _inspect_photoshop(handle, path.stat().st_size, fmt)
            return True, None
        if fmt == "pdf":
            with path.open("rb") as handle:
                header = handle.read(5)
                handle.seek(max(0, path.stat().st_size - 2048))
                trailer = handle.read()
            if header != b"%PDF-":
                return False, "PDF signature is missing."
            if b"%%EOF" not in trailer:
                return False, "PDF end marker is missing."
            return True, None

        from PIL import Image

        # verify() does not decode pixels. Pillow's decompression-bomb cap (179M
        # pixels) rejected the app's own exports of larger canvases (e.g. 230M),
        # so healthy outputs were regenerated on every run.
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as image:
            image.verify()
        return True, None
    except Exception as exc:
        return False, f"Output could not be read: {exc}"


def output_is_healthy(path: Path, output_format: str) -> bool:
    return inspect_output(path, output_format)[0]
