"""Tiny generated Photoshop containers; never read user artwork."""
import struct
import zlib


def photoshop_bytes(version=1, compression=0):
    header = struct.pack(">4sH6sHIIHH", b"8BPS", version, b"\0" * 6, 3, 2, 3, 8, 3)
    sections = b"\0" * (16 if version == 2 else 12)
    pixels = b"\0" * 18
    if compression == 1:
        row = b"\x02\0\0\0"  # PackBits literal run of three pixels.
        pixels = struct.pack(">I" if version == 2 else ">H", len(row)) * 6 + row * 6
    elif compression in {2, 3}:
        pixels = zlib.compress(pixels)
    return header + sections + struct.pack(">H", compression) + pixels
