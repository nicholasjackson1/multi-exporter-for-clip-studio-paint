"""Builds small synthetic .clip files for renderer tests.

Only the structures the renderer reads are written: the CSFCHUNK container,
an embedded SQLite database (Canvas / Layer / Mipmap / MipmapInfo / Offscreen)
and external bitmap chunks split into 256x256 zlib blocks.
"""
from __future__ import annotations

import sqlite3
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

BEGIN = "BlockDataBeginChunk".encode("UTF-16BE")
END = "BlockDataEndChunk".encode("UTF-16BE")


def _u32(v: int) -> bytes:
    return struct.pack(">I", v)


def _str(s: str) -> bytes:
    return _u32(len(s)) + s.encode("UTF-16BE")


def offscreen_attribute(width: int, height: int, channels: int, default_white: bool = False) -> bytes:
    gw, gh = -(-width // 256), -(-height // 256)
    packing = [0] * 16
    packing[1], packing[2] = (1, 4) if channels == 5 else (1, 0)
    body = _str("Parameter") + b"".join(_u32(v) for v in (width, height, gw, gh)) + b"".join(_u32(v) for v in packing)
    body += _str("InitColor") + _u32(0) + _u32(int(default_white)) + _u32(0) + _u32(0) + _u32(0)
    return _u32(16) + _u32(102) + _u32(42) + _u32(0) + body


def bitmap_chunk(pixels: np.ndarray) -> bytes:
    """pixels: (h, w, 4) RGBA uint8 or (h, w) uint8 mask."""
    h, w = pixels.shape[:2]
    gw, gh = -(-w // 256), -(-h // 256)
    out = b""
    for by in range(gh):
        for bx in range(gw):
            tile = pixels[by * 256:(by + 1) * 256, bx * 256:(bx + 1) * 256]
            if pixels.ndim == 3:
                full = np.zeros((256, 256, 4), np.uint8)
                full[:tile.shape[0], :tile.shape[1]] = tile
                bgrx = np.zeros((256, 256, 4), np.uint8)
                bgrx[..., 0], bgrx[..., 1], bgrx[..., 2] = full[..., 2], full[..., 1], full[..., 0]
                raw = full[..., 3].tobytes() + bgrx.tobytes()
                present = full[..., 3].any()
            else:
                full = np.zeros((256, 256), np.uint8)
                full[:tile.shape[0], :tile.shape[1]] = tile
                raw = full.tobytes()
                present = True
            header = b"".join(_u32(v) for v in (by * gw + bx, 0, 0, 0))
            if present:
                data = zlib.compress(raw)
                block = header + _u32(1) + _u32(len(data) + 4) + struct.pack("<I", len(data)) + data
            else:
                block = header + _u32(0)
            size = 8 + len(BEGIN) + len(block) + 4 + len(END)
            out += _u32(size) + _u32(len(BEGIN) // 2) + BEGIN + block + b"\0\0\0\x11" + END
    return out


@dataclass
class L:
    name: str
    pixels: Optional[np.ndarray] = None  # (h, w, 4) RGBA, canvas-sized unless offset
    offset: tuple = (0, 0)
    opacity: int = 256
    blend: int = 0
    clip: bool = False
    visible: bool = True
    mask: Optional[np.ndarray] = None
    filter_info: Optional[bytes] = None
    children: Optional[List["L"]] = None  # folder when not None
    fill: Optional[tuple] = None  # solid color layer (r, g, b) 0..255
    effect: Optional[bytes] = None  # LayerEffectInfo, see border_effect()
    effect_range: int = 0  # 1 = "Mask image"
    _id: int = field(default=0, repr=False)


def build_clip(path: Path, width: int, height: int, layers: List[L], dpi: int = 300,
               icc: Optional[bytes] = None, preview: Optional[bytes] = None) -> Path:
    db_path = Path(tempfile.mkdtemp()) / "db.sqlite"
    db = sqlite3.connect(db_path)
    icc_cols = ", CanvasSrcProfile BLOB" if icc else ""
    db.execute("create table Canvas (MainId integer, CanvasUnit integer, CanvasWidth real, CanvasHeight real, "
               f"CanvasResolution real, CanvasRootFolder integer, CanvasUseColorAdjustment integer{icc_cols})")
    db.execute("create table Layer (MainId integer, LayerName text, LayerType integer, LayerFolder integer, "
               "LayerVisibility integer, LayerOpacity integer, LayerComposite integer, LayerClip integer, "
               "LayerFirstChildIndex integer, LayerNextIndex integer, LayerOffsetX integer, LayerOffsetY integer, "
               "LayerRenderOffscrOffsetX integer, LayerRenderOffscrOffsetY integer, LayerMaskOffsetX integer, "
               "LayerMaskOffsetY integer, LayerMaskOffscrOffsetX integer, LayerMaskOffscrOffsetY integer, "
               "LayerRenderMipmap integer, LayerLayerMaskMipmap integer, FilterLayerInfo blob, "
               "DrawColorEnable integer, DrawColorMainRed integer, DrawColorMainGreen integer, DrawColorMainBlue integer, "
               # Columns real files always have; the vendored layered PSD converter reads them.
               "LayerLock integer default 0, LayerMasking integer default 0, LayerSelect integer default 0)")
    db.execute("create table Mipmap (MainId integer, BaseMipmapInfo integer)")
    db.execute("create table MipmapInfo (MainId integer, Offscreen integer)")
    db.execute("create table Offscreen (MainId integer, LayerId integer, BlockData blob, Attribute blob)")
    chunks = []
    effects = []
    counter = [100]

    def next_id():
        counter[0] += 1
        return counter[0]

    def add_bitmap(layer_id, pixels):
        mip, info, off = next_id(), next_id(), next_id()
        chunk_id = b"extrnlid" + f"{off:032X}".encode()
        h, w = pixels.shape[:2]
        db.execute("insert into Mipmap values (?, ?)", (mip, info))
        db.execute("insert into MipmapInfo values (?, ?)", (info, off))
        db.execute("insert into Offscreen values (?, ?, ?, ?)",
                   (off, layer_id, chunk_id, offscreen_attribute(w, h, 5 if pixels.ndim == 3 else 1)))
        chunks.append((chunk_id, bitmap_chunk(pixels)))
        return mip

    def add(layers_list) -> int:
        ids = [next_id() for _ in layers_list]
        for i, layer in enumerate(layers_list):
            lid = ids[i]
            first = add(layer.children) if layer.children else 0
            render = add_bitmap(lid, layer.pixels) if layer.pixels is not None else None
            mask = add_bitmap(lid, layer.mask) if layer.mask is not None else None
            if layer.effect is not None:
                effects.append((layer.effect, layer.effect_range, lid))
            vis = (1 if layer.visible else 0) | (2 if layer.mask is not None else 0)
            fill = layer.fill or (0, 0, 0)
            db.execute("insert into Layer values (" + ",".join("?" * 25) + ", 0, 0, 0)", (
                lid, layer.name, 0 if layer.children is not None else 1, 1 if layer.children is not None else 0,
                vis, layer.opacity, layer.blend, int(layer.clip), first,
                ids[i + 1] if i + 1 < len(ids) else 0, layer.offset[0], layer.offset[1], 0, 0, 0, 0, 0, 0,
                render, mask, layer.filter_info, 1 if layer.fill else 0,
                *[int(c / 255 * 4294967295) for c in fill]))
        return ids[0] if ids else 0

    root = next_id()
    first = add(layers)
    if effects:  # like real files, the columns exist only once an effect was used
        db.execute("alter table Layer add column LayerEffectInfo blob")
        db.execute("alter table Layer add column EffectRangeType integer")
    db.execute("insert into Layer (MainId, LayerName, LayerFolder, LayerVisibility, LayerOpacity, LayerComposite, "
               "LayerClip, LayerFirstChildIndex, LayerNextIndex) values (?, 'root', 1, 1, 256, 0, 0, ?, 0)", (root, first))
    db.executemany("update Layer set LayerEffectInfo = ?, EffectRangeType = ? where MainId = ?", effects) if effects else None
    values = [1, 0, width, height, dpi, root, 0] + ([icc] if icc else [])
    db.execute(f"insert into Canvas values ({','.join('?' * len(values))})", values)
    if preview is not None:  # Clip Studio's stored preview image (PNG bytes)
        db.execute("create table CanvasPreview (MainId integer, ImageData blob)")
        db.execute("insert into CanvasPreview values (1, ?)", (preview,))
    db.commit()
    db.close()
    sqlite_bytes = db_path.read_bytes()

    def chunk(name: bytes, body: bytes) -> bytes:
        return b"CHNK" + name + b"\0\0\0\0" + struct.pack(">Q", len(body))[4:] + body

    out = b"CSFCHUNK" + b"\0" * 16 + chunk(b"Head", b"\0" * 8)
    for chunk_id, data in chunks:
        body = struct.pack(">Q", len(chunk_id)) + chunk_id + struct.pack(">Q", len(data)) + data
        out += chunk(b"Exta", body)
    out += chunk(b"SQLi", sqlite_bytes) + chunk(b"Foot", b"")
    path.write_bytes(out)
    return path


def solid(width: int, height: int, rgba) -> np.ndarray:
    arr = np.zeros((height, width, 4), np.uint8)
    arr[...] = rgba
    return arr


def border_effect(thickness=3.0, color=(233, 129, 18), antialias=True, enabled=True, watercolor=False) -> bytes:
    """LayerEffectInfo as Clip Studio Paint writes it for "Border effect: Edge"."""
    edge = _str("EffectEdge") + struct.pack(">Id3I", int(enabled), thickness, *(c * 0x1010101 for c in color))
    water = _str("EffectWaterEdge") + _u32(0) + _u32(int(watercolor))
    line = _str("EffectLine") + _u32(8) + _u32(0)
    return _u32(2) + edge + water + line + _u32(1) + _u32(int(antialias)) + _u32(200)


def tone_curve_info(master_points) -> bytes:
    arrays = [master_points] + [[(0, 0), (65535, 65535)]] * 31
    payload = b""
    for pts in arrays:
        seg = struct.pack(">H", len(pts)) + b"".join(struct.pack(">HH", x, y) for x, y in pts)
        payload += seg.ljust(130, b"\0")
    return struct.pack(">II", 3, len(payload)) + payload


def color_balance_info(preserve=1, shadows=(0, 0, 0), midtones=(0, 0, 0), highlights=(0, 0, 0)) -> bytes:
    payload = b"".join(struct.pack(">i", v) for v in (preserve, *shadows, *midtones, *highlights))
    return struct.pack(">II", 5, len(payload)) + payload


def gradient_map_info(stops) -> bytes:
    """stops: [(position 0..32768, (r, g, b), [(x, y), ...] segment curve)] in CSP's layout."""
    records = b""
    curves = b""
    for position, (r, g, b), curve in stops:
        records += struct.pack(">7I", r * 0x1010101, g * 0x1010101, b * 0x1010101, 0xFFFFFFFF, 0x10, position, len(curve))
        curves += b"".join(struct.pack(">dd", x, y) for x, y in curve)
    header = struct.pack(">6I", 0x18, 28, len(stops), 0x10, 0, 3)
    body = header + records + curves
    payload = struct.pack(">I", 4 + len(body)) + body
    return struct.pack(">II", 9, len(payload)) + payload
