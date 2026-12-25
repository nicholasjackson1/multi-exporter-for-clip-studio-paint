"""Small preview images for inputs (.clip, .psd/.psb) and exported files.

Fast paths avoid decoding the artwork: a .clip's CanvasPreview is read from
its embedded database by seeking over the chunk table, and a PSD's thumbnail
comes from its image-resource section. Everything else is decoded with
Pillow and shrunk.
"""
from __future__ import annotations

import io
import sqlite3
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

THUMBNAIL_EXTENSIONS = {".clip", ".psd", ".psb", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MIN_SIZE, MAX_SIZE = 32, 512
_CACHE_LIMIT = 256
_cache: "OrderedDict[tuple, bytes]" = OrderedDict()
_cache_lock = threading.Lock()


class ThumbnailUnavailable(Exception):
    """The file has no preview that can be shown."""


def clip_canvas_preview(path: Path) -> Optional[bytes]:
    """Clip Studio's stored preview image, reading only the database chunk."""
    with open(path, "rb") as handle:
        if handle.read(8) != b"CSFCHUNK":
            raise ThumbnailUnavailable("Not a Clip Studio file.")
        handle.seek(24)
        while True:
            header = handle.read(16)
            if len(header) < 16:
                return None
            if header[:4] != b"CHNK":
                raise ThumbnailUnavailable("Unreadable Clip Studio chunk table.")
            size = int.from_bytes(header[12:16], "big")
            if header[4:8] == b"SQLi":
                sqlite_bytes = handle.read(size)
                break
            handle.seek(size, io.SEEK_CUR)
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(sqlite_bytes)
        row = db.execute("select ImageData from CanvasPreview").fetchone()
    except (sqlite3.Error, MemoryError):
        return None
    finally:
        db.close()
    value = row[0] if row else None
    return bytes(value) if value else None


def psd_resource_thumbnail(path: Path):
    """The JPEG thumbnail Photoshop-compatible apps store in image resources."""
    from PIL import Image

    with open(path, "rb") as handle:
        header = handle.read(26)
        if len(header) < 26 or header[:4] != b"8BPS":
            raise ThumbnailUnavailable("Not a Photoshop file.")
        (color_mode_length,) = struct.unpack(">I", handle.read(4))
        handle.seek(color_mode_length, io.SEEK_CUR)
        (resources_length,) = struct.unpack(">I", handle.read(4))
        resources = handle.read(resources_length)
    offset = 0
    found = {}
    while offset + 12 <= len(resources) and resources[offset:offset + 4] == b"8BIM":
        (resource_id,) = struct.unpack(">H", resources[offset + 4:offset + 6])
        name_length = resources[offset + 6]
        offset += 6 + ((name_length + 2) & ~1)  # Pascal string padded to even length
        (size,) = struct.unpack(">I", resources[offset:offset + 4])
        data = resources[offset + 4:offset + 4 + size]
        offset += 4 + size + (size & 1)
        if resource_id in (1033, 1036):
            found[resource_id] = data
    data = found.get(1036) or found.get(1033)
    if not data or len(data) <= 28:
        return None
    image = Image.open(io.BytesIO(data[28:]))
    image.load()
    if 1036 not in found and image.mode == "RGB":  # Photoshop 4 thumbnails are stored BGR
        b, g, r = image.split()
        image = Image.merge("RGB", (r, g, b))
    return image


def _source_image(path: Path):
    from PIL import Image

    suffix = path.suffix.lower()
    if suffix == ".clip":
        blob = clip_canvas_preview(path)
        if not blob:
            raise ThumbnailUnavailable("This .clip file has no stored preview.")
        image = Image.open(io.BytesIO(blob))
        image.load()
        return image
    if suffix in {".psd", ".psb"}:
        image = psd_resource_thumbnail(path)
        if image is not None:
            return image
        from psd_tools import PSDImage

        merged = PSDImage.open(str(path)).topil()
        if merged is None:
            raise ThumbnailUnavailable("This PSD has no stored preview.")
        return merged
    image = Image.open(path)
    image.draft("RGB", (MAX_SIZE, MAX_SIZE))  # JPEG: decode at reduced scale
    image.load()
    return image


def thumbnail_png(path: Path, size: int) -> bytes:
    """PNG bytes no larger than size x size, cached by path, size and file state."""
    from PIL import Image

    path = Path(path)
    size = max(MIN_SIZE, min(MAX_SIZE, int(size)))
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, size)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    image = _source_image(path)
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    image.thumbnail((size, size), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    data = buffer.getvalue()
    with _cache_lock:
        _cache[key] = data
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
    return data
