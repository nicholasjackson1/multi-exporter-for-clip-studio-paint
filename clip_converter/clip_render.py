"""Direct Clip Studio Paint (.clip) compositor.

Flattened exports used to be produced by converting a .clip to a layered PSD and
asking psd-tools to composite it. psd-tools follows Photoshop's rules, does not
implement every adjustment (Color Balance was silently dropped) and Photoshop's
own interpretation of CSP adjustment layers differs from CSP. That produced the
systematic color shifts seen in flattened JPEG/PNG/TIFF outputs.

This module reads layer pixels directly from the .clip container and composites
them with Clip Studio semantics, tile by tile, so memory stays bounded:

* straight-alpha 8-bit layer pixels, CSP opacity (0..256), layer masks
* CSP blend modes, pass-through and isolated folders, clipping groups
* adjustment ("correction") layers: Tone Curve, Color Balance, Levels,
  Brightness/Contrast, Hue/Saturation/Luminosity, Reverse gradient (invert),
  Posterize, Binarization, Gradient Map
* paper / solid fill layers
* the layer border effect (edge) on layers and folders

Unsupported content never fails silently: every unknown filter or blend mode is
reported in ``RenderResult.warnings``.
"""
from __future__ import annotations

import io
import json
import math
import os
import sqlite3
import struct
import threading
import zlib
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

BLOCK = 256
TILE = 1024
# Tiles are independent and NumPy/zlib release the GIL, so tiles render on a few
# threads (measured: 93 s -> 34 s on a 65M-pixel painting; little gain past 8).
RENDER_THREADS = max(1, min(8, os.cpu_count() or 1))

_BLOCK_STATUS = "BlockStatus".encode("UTF-16BE")
_BLOCK_CHECKSUM = "BlockCheckSum".encode("UTF-16BE")
_BLOCK_BEGIN = "BlockDataBeginChunk".encode("UTF-16BE")
_BLOCK_END = "BlockDataEndChunk".encode("UTF-16BE")


class ClipRenderError(RuntimeError):
    pass


class RenderCanceled(RuntimeError):
    pass


# --------------------------------------------------------------------------- container


def _parse_blocks(data: memoryview) -> List[Optional[memoryview]]:
    """Split an external bitmap chunk into its per-256x256 compressed blocks."""
    blocks: List[Optional[memoryview]] = []
    i = 0
    n = len(data)
    while i < n:
        if bytes(data[i:i + 4 + len(_BLOCK_STATUS)]) == b"\0\0\0\x0b" + _BLOCK_STATUS:
            count = int.from_bytes(data[i + 30:i + 34], "big")
            size = count * 4 + 12 + len(_BLOCK_STATUS) + 4
        elif bytes(data[i:i + 4 + len(_BLOCK_CHECKSUM)]) == b"\0\0\0\x0d" + _BLOCK_CHECKSUM:
            size = 4 + len(_BLOCK_CHECKSUM) + 12 + len(blocks) * 4
        elif bytes(data[i + 8:i + 8 + len(_BLOCK_BEGIN)]) == _BLOCK_BEGIN:
            size = int.from_bytes(data[i:i + 4], "big")
            block = data[i + 8 + len(_BLOCK_BEGIN):i + size - (4 + len(_BLOCK_END))]
            has_data = int.from_bytes(block[16:20], "big")
            if has_data not in (0, 1):
                raise ClipRenderError("Unrecognized bitmap block header.")
            if has_data:
                sub_len = int.from_bytes(block[20:24], "big")
                if len(block) != sub_len + 24:
                    raise ClipRenderError("Bitmap block length mismatch.")
                blocks.append(block[28:])
            else:
                blocks.append(None)
        else:
            raise ClipRenderError(f"Unrecognized bitmap chunk structure at byte {i}.")
        if size <= 0:
            raise ClipRenderError("Invalid bitmap block size.")
        i += size
    return blocks


@dataclass
class Offscreen:
    width: int
    height: int
    grid_w: int
    grid_h: int
    channels: int  # 5 = alpha + BGRx, 1 = mask/gray
    default_white: bool
    blocks: List[Optional[memoryview]]


def _parse_offscreen_attribute(attr: bytes) -> Tuple[int, int, int, int, int, bool, bool]:
    f = io.BytesIO(attr)

    def u32():
        raw = f.read(4)
        if len(raw) != 4:
            raise ClipRenderError("Truncated offscreen attribute.")
        return int.from_bytes(raw, "big")

    def string():
        n = u32()
        return f.read(2 * n).decode("UTF-16BE")

    if u32() != 16:
        raise ClipRenderError("Unexpected offscreen attribute header.")
    u32()
    u32()
    u32()
    if string() != "Parameter":
        raise ClipRenderError("Unexpected offscreen attribute layout.")
    width, height, grid_w, grid_h = u32(), u32(), u32(), u32()
    packing = [u32() for _ in range(16)]
    if string() != "InitColor":
        raise ClipRenderError("Unexpected offscreen attribute layout.")
    u32()
    default_white = bool(u32())
    channels = packing[1] + packing[2]
    one_bit = packing[8] == 32
    return width, height, grid_w, grid_h, channels, default_white, one_bit


class ClipFile:
    """Read-only access to a .clip container.

    The file is read into memory once (as the vendored converter also does);
    no file handle stays open, so Windows never sees the source as locked.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.db = None
        data = memoryview(self.path.read_bytes())
        self._external: Dict[bytes, memoryview] = {}
        self._offscreen_cache: Dict[int, Optional[Offscreen]] = {}
        self._lock = threading.Lock()  # tiles render on several threads
        if bytes(data[:8]) != b"CSFCHUNK":
            raise ClipRenderError("Not a Clip Studio file (missing CSFCHUNK header).")
        sqlite_bytes = None
        off = 24
        total = len(data)
        while off < total:
            if bytes(data[off:off + 4]) != b"CHNK":
                raise ClipRenderError("Corrupt Clip Studio chunk table.")
            name = bytes(data[off + 4:off + 8])
            size = int.from_bytes(data[off + 12:off + 16], "big")
            body = data[off + 16:off + 16 + size]
            if len(body) != size:
                raise ClipRenderError("Truncated Clip Studio chunk.")
            if name == b"SQLi":
                sqlite_bytes = bytes(body)
            elif name == b"Exta":
                name_len = int.from_bytes(body[:8], "big")
                self._external[bytes(body[8:8 + name_len])] = body[name_len + 16:]
            off += 16 + size
        if sqlite_bytes is None or not sqlite_bytes.startswith(b"SQLite format 3\0"):
            raise ClipRenderError("Clip Studio file has no readable embedded database.")
        db = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            db.deserialize(sqlite_bytes)
            db.row_factory = sqlite3.Row
            db.execute("select count(*) from Layer").fetchone()
        except (sqlite3.Error, MemoryError) as exc:  # deserialize reports bad images as MemoryError
            db.close()
            raise ClipRenderError(f"Unreadable Clip Studio database ({exc}).") from exc
        self.db = db

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        self._external = {}
        self._offscreen_cache = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def table_columns(self, table: str) -> List[str]:
        return [r[1] for r in self.db.execute(f"pragma table_info({table})")]

    def offscreen_for_mipmap(self, mipmap_id: Optional[int]) -> Optional[Offscreen]:
        if not mipmap_id:
            return None
        with self._lock:
            return self._offscreen_for_mipmap(mipmap_id)

    def _offscreen_for_mipmap(self, mipmap_id: int) -> Optional[Offscreen]:
        if mipmap_id in self._offscreen_cache:
            return self._offscreen_cache[mipmap_id]
        row = self.db.execute(
            "select o.BlockData, o.Attribute from Mipmap m "
            "join MipmapInfo i on i.MainId = m.BaseMipmapInfo "
            "join Offscreen o on o.MainId = i.Offscreen where m.MainId = ?", (mipmap_id,)).fetchone()
        result = None
        if row is not None:
            chunk = self._external.get(bytes(row["BlockData"]))
            if chunk is not None:
                w, h, gw, gh, channels, default_white, one_bit = _parse_offscreen_attribute(bytes(row["Attribute"]))
                if one_bit:
                    raise ClipRenderError("1-bit layer pixel storage is not supported.")
                if channels not in (1, 5):
                    raise ClipRenderError(f"Unsupported layer pixel layout ({channels} channels).")
                blocks = _parse_blocks(chunk) if bytes(chunk[8:8 + len(_BLOCK_BEGIN)]) == _BLOCK_BEGIN else []
                if len(blocks) != gw * gh:
                    raise ClipRenderError("Layer bitmap block count does not match its grid.")
                result = Offscreen(w, h, gw, gh, channels, default_white, blocks)
        self._offscreen_cache[mipmap_id] = result
        return result


def read_offscreen_region(off: Offscreen, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Return offscreen pixels for a region in offscreen coordinates.

    RGBA layers give (h, w, 4) uint8 straight alpha; masks give (h, w) uint8.
    Areas outside the offscreen or in absent blocks get the default fill.
    """
    rgba = off.channels == 5
    fill = 255 if off.default_white else 0
    out = np.full((h, w, 4) if rgba else (h, w), fill, dtype=np.uint8)
    if rgba and not off.default_white:
        out[...] = 0
    bx0 = max(0, x0 // BLOCK)
    by0 = max(0, y0 // BLOCK)
    bx1 = min(off.grid_w, -(-(x0 + w) // BLOCK))
    by1 = min(off.grid_h, -(-(y0 + h) // BLOCK))
    k = BLOCK * BLOCK
    for by in range(by0, by1):
        for bx in range(bx0, bx1):
            data = off.blocks[by * off.grid_w + bx]
            if data is None:
                continue
            raw = zlib.decompress(data)
            if rgba:
                if len(raw) != 5 * k:
                    raise ClipRenderError("Invalid RGBA block size.")
                arr = np.frombuffer(raw, dtype=np.uint8)
                alpha = arr[:k].reshape(BLOCK, BLOCK)
                bgrx = arr[k:].reshape(BLOCK, BLOCK, 4)
                block = np.empty((BLOCK, BLOCK, 4), dtype=np.uint8)
                block[..., 0] = bgrx[..., 2]
                block[..., 1] = bgrx[..., 1]
                block[..., 2] = bgrx[..., 0]
                block[..., 3] = alpha
            else:
                if len(raw) != k:
                    raise ClipRenderError("Invalid mask block size.")
                block = np.frombuffer(raw, dtype=np.uint8).reshape(BLOCK, BLOCK)
            # Intersect block with the requested region (and offscreen bounds).
            gx0, gy0 = bx * BLOCK, by * BLOCK
            sx0 = max(gx0, x0)
            sy0 = max(gy0, y0)
            sx1 = min(gx0 + BLOCK, x0 + w, off.width)
            sy1 = min(gy0 + BLOCK, y0 + h, off.height)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = block[sy0 - gy0:sy1 - gy0, sx0 - gx0:sx1 - gx0]
    # Pixels outside the offscreen extent are transparent (layers) or default (masks).
    if rgba:
        if x0 < 0:
            out[:, :min(w, -x0)] = 0
        if y0 < 0:
            out[:min(h, -y0)] = 0
        if x0 + w > off.width:
            out[:, max(0, off.width - x0):] = 0
        if y0 + h > off.height:
            out[max(0, off.height - y0):] = 0
    return out


# --------------------------------------------------------------------------- layer effects


@dataclass(frozen=True)
class Border:
    """Clip Studio's "Border effect: Edge" on a layer or folder.

    Matched to native Clip Studio Paint exports (2026-12-24). A pixel of opacity ``a``
    at distance ``d`` gives ``a * k(d) + (1 - a) * k(d + 1)`` with
    ``k(d) = clip(thickness + 1.5 - d, 0, 1)``, and the strongest pixel wins. The border
    lies under the layer's own pixels, so it also shows through semi-transparent paint.
    """
    thickness: float
    color: Tuple[float, float, float]
    antialias: bool
    on_mask: bool  # "Effect range: Mask image" outlines the masked result

    @property
    def reach(self) -> int:
        return int(math.ceil(self.thickness + 1.5))

    def _strength(self, opacity: np.ndarray, distance: np.ndarray) -> np.ndarray:
        near = np.clip(self.thickness + 1.5 - distance, 0, 1)
        return opacity * near + (1 - opacity) * np.clip(self.thickness + 0.5 - distance, 0, 1)

    def coverage(self, alpha: np.ndarray) -> np.ndarray:
        from scipy.ndimage import distance_transform_edt

        distance = distance_transform_edt(alpha <= 0)
        result = (distance <= self.thickness - 0.5).astype(np.float64)
        ys, xs = np.nonzero((distance > self.thickness - 0.5) & (distance < self.thickness + 1.5))
        if ys.size:
            # Only this thin band depends on the opacity of the edge. The strongest pixel is
            # looked for next to the nearest pixel of several opacity levels, which avoids
            # comparing every pixel with every other one.
            h, w = alpha.shape
            best = np.zeros(ys.size)
            partial = bool(((alpha > 0) & (alpha < 1)).any())
            for level in ((1 / 510, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0) if partial else (1.0,)):
                seeds = alpha >= level
                if not seeds.any():
                    break
                row, col = distance_transform_edt(~seeds, return_distances=False, return_indices=True)
                row, col = row[ys, xs], col[ys, xs]
                for dy in (range(-1, 2) if partial else (0,)):
                    for dx in (range(-1, 2) if partial else (0,)):
                        y, x = np.clip(row + dy, 0, h - 1), np.clip(col + dx, 0, w - 1)
                        opacity = alpha[y, x]
                        found = self._strength(opacity, np.hypot(y - ys, x - xs)) * (opacity > 0)
                        np.maximum(best, found, out=best)
            result[ys, xs] = best
        if not self.antialias:
            return (result >= 0.5).astype(np.float32)
        return (np.floor(result * 255 + 1e-6) / 255).astype(np.float32)


def _effect_payload(info: bytes, name: str) -> Optional[bytes]:
    key = struct.pack(">I", len(name)) + name.encode("UTF-16BE")
    start = info.find(key)
    return None if start < 0 else info[start + len(key):]


def parse_border(info: Optional[bytes], on_mask: bool = False) -> Optional[Border]:
    """The enabled edge border in a LayerEffectInfo value, or None."""
    edge = _effect_payload(info or b"", "EffectEdge")
    if edge is None or len(edge) < 24:
        return None
    enabled, thickness, *color = struct.unpack(">Id3I", edge[:24])
    if not enabled or not math.isfinite(thickness) or thickness <= 0:
        return None
    # Anti-aliasing is stored after the last named block; files without it use the default (on).
    antialias = True
    line = _effect_payload(info, "EffectLine")
    if line is not None and len(line) >= 4:
        rest = line[struct.unpack(">I", line[:4])[0]:]  # the size counts itself
        if len(rest) >= 8:
            antialias = struct.unpack(">I", rest[4:8])[0] != 0
    return Border(thickness, tuple(c / 4294967295.0 for c in color), antialias, on_mask)


def unsupported_effects(info: Optional[bytes]) -> List[str]:
    """Names of enabled layer effects that are not rendered."""
    found = []
    water = _effect_payload(info or b"", "EffectWaterEdge")
    if water is not None and len(water) >= 8 and struct.unpack(">I", water[4:8])[0]:
        found.append("watercolor edge")
    tone = _effect_payload(info or b"", "EffectTone")
    if tone is not None and len(tone) >= 4 and struct.unpack(">I", tone[:4])[0]:
        found.append("tone")
    return found


# --------------------------------------------------------------------------- layer model


@dataclass
class Layer:
    id: int
    name: str
    is_folder: bool
    visible: bool
    opacity: float
    blend: int
    clip: bool
    mask_enabled: bool
    row: sqlite3.Row
    children: List["Layer"] = field(default_factory=list)

    def get(self, key, default=None):
        try:
            value = self.row[key]
        except (IndexError, KeyError):
            return default
        return default if value is None else value


def load_layer_tree(clip: ClipFile) -> Tuple[Layer, int, int, int]:
    canvas = clip.db.execute("select * from Canvas").fetchone()
    width, height, dpi = _canvas_pixels(canvas)
    rows = {r["MainId"]: r for r in clip.db.execute("select * from Layer")}

    def make(row) -> Layer:
        vis = row["LayerVisibility"] or 0
        layer = Layer(
            id=row["MainId"], name=row["LayerName"] or "", is_folder=bool(row["LayerFolder"]),
            visible=bool(vis & 1), opacity=(row["LayerOpacity"] if row["LayerOpacity"] is not None else 256) / 256.0,
            blend=row["LayerComposite"] or 0, clip=bool(row["LayerClip"]), mask_enabled=bool(vis & 2), row=row)
        if layer.is_folder:
            seen = set()
            cur = row["LayerFirstChildIndex"]
            while cur:
                if cur in seen or cur not in rows:
                    raise ClipRenderError("Corrupt layer tree.")
                seen.add(cur)
                layer.children.append(make(rows[cur]))
                cur = rows[cur]["LayerNextIndex"]
        return layer

    root = make(rows[canvas["CanvasRootFolder"]])
    return root, width, height, dpi


def _canvas_pixels(canvas) -> Tuple[int, int, int]:
    unit = canvas["CanvasUnit"]
    w = float(canvas["CanvasWidth"])
    h = float(canvas["CanvasHeight"])
    dpi = float(canvas["CanvasResolution"])
    if unit == 1:  # cm
        w, h = w * dpi / 2.54, h * dpi / 2.54
    elif unit == 2:  # mm
        w, h = w * dpi / 25.4, h * dpi / 25.4
    elif unit == 3:  # inch
        w, h = w * dpi, h * dpi
    elif unit == 4:  # points
        w, h = w * dpi / 72.0, h * dpi / 72.0
    return max(1, int(round(w))), max(1, int(round(h))), int(round(dpi))


# --------------------------------------------------------------------------- blend modes
# All color math below works on float32 RGB in [0, 1] with straight alpha.


def _lum(c):
    return c[..., 0:1] * 0.3 + c[..., 1:2] * 0.59 + c[..., 2:3] * 0.11


def _clip_color(c):
    l = _lum(c)
    n = c.min(axis=-1, keepdims=True)
    x = c.max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(n < 0, l + (c - l) * l / np.maximum(l - n, 1e-12), c)
        c = np.where(x > 1, l + (c - l) * (1 - l) / np.maximum(x - l, 1e-12), c)
    return c


def _set_lum(c, l):
    return _clip_color(c + (l - _lum(c)))


def _sat(c):
    return c.max(axis=-1, keepdims=True) - c.min(axis=-1, keepdims=True)


def _set_sat(c, s):
    mx = c.max(axis=-1, keepdims=True)
    mn = c.min(axis=-1, keepdims=True)
    rng = mx - mn
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rng > 0, (c - mn) * s / np.where(rng > 0, rng, 1), 0.0)
    return out.astype(np.float32)


def _soft_light(b, s):
    d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
    return np.where(s <= 0.5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def _color_dodge(b, s):
    return np.where(b <= 0, 0.0, np.where(s >= 1, 1.0, np.minimum(1.0, _safe_div(b, 1 - s))))


def _color_burn(b, s):
    return np.where(b >= 1, 1.0, np.where(s <= 0, 0.0, 1 - np.minimum(1.0, _safe_div(1 - b, s))))


def _vivid_light(b, s):
    return np.where(s <= 0.5, _color_burn(b, 2 * s), _color_dodge(b, 2 * s - 1))


BLEND_FUNCS: Dict[int, Callable] = {
    0: lambda b, s: s,                                             # normal
    1: np.minimum,                                                  # darken
    2: lambda b, s: b * s,                                          # multiply
    3: _color_burn,                                                 # color burn
    4: lambda b, s: np.clip(b + s - 1, 0, 1),                       # linear burn
    5: lambda b, s: np.clip(b - s, 0, 1),                           # subtract
    7: np.maximum,                                                  # lighten
    8: lambda b, s: b + s - b * s,                                  # screen
    9: _color_dodge,                                                # color dodge
    10: _color_dodge,                                               # glow dodge
    11: lambda b, s: np.minimum(b + s, 1),                          # add (linear dodge)
    12: lambda b, s: np.minimum(b + s, 1),                          # add (glow)
    14: lambda b, s: np.where(b <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s)),   # overlay
    15: _soft_light,                                                # soft light
    16: lambda b, s: np.where(s <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s)),   # hard light
    17: _vivid_light,                                               # vivid light
    18: lambda b, s: np.clip(b + 2 * s - 1, 0, 1),                  # linear light
    19: lambda b, s: np.where(s <= 0.5, np.minimum(b, 2 * s), np.maximum(b, 2 * s - 1)),  # pin light
    20: lambda b, s: (_vivid_light(b, s) >= 0.5).astype(np.float32),  # hard mix
    21: lambda b, s: np.abs(b - s),                                 # difference
    22: lambda b, s: b + s - 2 * b * s,                             # exclusion
    36: lambda b, s: np.where(s <= 0, np.where(b > 0, 1.0, 0.0), np.minimum(1.0, _safe_div(b, s))),  # divide
}


def _blend_nonseparable(mode, b, s):
    if mode == 6:  # darker color
        return np.where(_lum(s) < _lum(b), s, b)
    if mode == 13:  # lighter color
        return np.where(_lum(s) > _lum(b), s, b)
    if mode == 23:  # hue
        return _set_lum(_set_sat(s, _sat(b)), _lum(b))
    if mode == 24:  # saturation
        return _set_lum(_set_sat(b, _sat(s)), _lum(b))
    if mode == 25:  # color
        return _set_lum(s, _lum(b))
    if mode == 26:  # luminosity
        return _set_lum(b, _lum(s))
    return None


SUPPORTED_BLEND_MODES = set(BLEND_FUNCS) | {6, 13, 23, 24, 25, 26}


def quantize8(values: np.ndarray) -> None:
    """Round in place to 8-bit code values, as Clip Studio stores each step."""
    np.multiply(values, 255.0, out=values)
    np.rint(values, out=values)
    np.clip(values, 0, 255, out=values)
    np.multiply(values, 1 / 255.0, out=values)


def composite_over(dst_rgb, dst_a, src_rgb, src_a, mode: int):
    """Composite straight-alpha src over dst in place (W3C compositing model)."""
    mixed = _blended(mode, dst_rgb, dst_a, src_rgb)
    out_a = src_a + dst_a * (1 - src_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = mixed * src_a[..., None] + dst_rgb * (dst_a * (1 - src_a))[..., None]
        out_rgb = np.where(out_a[..., None] > 0, num / np.maximum(out_a, 1e-12)[..., None], 0.0)
    dst_rgb[...] = out_rgb
    dst_a[...] = out_a
    quantize8(dst_rgb)
    quantize8(dst_a)


def _blended(mode, dst_rgb, dst_a, src_rgb):
    if mode == 0:
        return src_rgb
    fn = BLEND_FUNCS.get(mode)
    blended = fn(dst_rgb, src_rgb) if fn is not None else _blend_nonseparable(mode, dst_rgb, src_rgb)
    if blended is None:
        return src_rgb
    return src_rgb + dst_a[..., None] * (np.asarray(blended, dtype=np.float32) - src_rgb)


def composite_atop(dst_rgb, dst_a, src_rgb, src_a, mode: int):
    """Clipping: composite src onto dst keeping dst's alpha (source-atop)."""
    mixed = _blended(mode, dst_rgb, dst_a, src_rgb)
    dst_rgb += (mixed - dst_rgb) * src_a[..., None]
    quantize8(dst_rgb)


# --------------------------------------------------------------------------- adjustments
# Clip Studio processes 8-bit documents with 8-bit lookup tables. Adjustments are
# therefore built as 256-entry tables and applied to 8-bit-rounded input.
# Tone Curve and Color Balance (midtones, preserve luminosity) were calibrated
# against a native CSP 5.0.4 export (57M pixels, RMS error ~0.6 code values).
# The other filters use standard formulas and are reported as approximations.

_LEVELS = np.arange(256, dtype=np.float64)


def _bezier_3point(p0, p1, p2, x):
    a = p0[0] - 2 * p1[0] + p2[0]
    b = p1[0] - p0[0]
    c = p0[0]
    disc = max(0.0, b * b - a * (c - x))
    t = (c - x) / (-b - disc ** 0.5)
    return (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]


def curve_table(points: Sequence[Tuple[int, int]]) -> np.ndarray:
    """8-bit table for CSP tone-curve control points in 16-bit coordinates.

    CSP draws the curve as quadratic Bezier segments joined at the midpoints of
    neighbouring control points; 16-bit results are truncated to 8 bits.
    """
    pts = sorted(points)
    if not pts:
        pts = [(0, 0), (65535, 65535)]
    if pts[0][0] != 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] != 65535:
        pts.append((65535, pts[-1][1]))
    out = np.empty(256, dtype=np.float64)
    if len(pts) == 2:
        (_, y0), (_, y1) = pts
        for i in range(256):
            out[i] = int(y0 + 257 * i * (y1 - y0) / 65535 + 0.5) // 256
        return np.clip(out, 0, 255)
    ends = [pts[0]] + [((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
                       for i in range(1, len(pts) - 2)] + [pts[-1]]
    seg = 0
    for i in range(256):
        x = 257 * i
        while seg < len(ends) - 2 and not (ends[seg][0] <= x < ends[seg + 1][0]):
            seg += 1
        start, mid, end = ends[seg], pts[seg + 1], ends[seg + 1]
        if x == start[0]:
            y = start[1]
        elif x == end[0]:
            y = end[1]
        else:
            y = _bezier_3point(start, mid, end, x)
        out[i] = min(255, max(0, int(y + 0.5) // 256))
    return out


class Adjustment:
    name = "adjustment"
    approximate = False

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LutAdjustment(Adjustment):
    """Per-channel 8-bit table adjustment; ``tables`` is (3, 256) in code values."""

    tables: np.ndarray

    def apply(self, rgb):
        idx = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.intp)
        out = np.empty_like(rgb)
        tables = (self.tables / 255.0).astype(np.float32)
        for c in range(3):
            out[..., c] = tables[c][idx[..., c]]
        return out


class ToneCurve(LutAdjustment):
    name = "Tone Curve"

    def __init__(self, data: bytes):
        arrays = []
        for i in range(len(data) // 130):
            seg = data[i * 130:(i + 1) * 130]
            n = min(int.from_bytes(seg[:2], "big"), 32)
            arrays.append([(int.from_bytes(seg[2 + 4 * k:4 + 4 * k], "big"),
                            int.from_bytes(seg[4 + 4 * k:6 + 4 * k], "big")) for k in range(n)])
        identity = _LEVELS.copy()
        master = curve_table(arrays[0]) if arrays and arrays[0] else identity
        tables = []
        # Array 0 is the RGB master curve; arrays 1..3 are red, green and blue.
        for c in (1, 2, 3):
            chan = curve_table(arrays[c]) if len(arrays) > c and arrays[c] else identity
            tables.append(master[chan.astype(np.intp)])
        self.tables = np.array(tables)


def color_balance_levels(preserve: bool, shadows, midtones, highlights, c: int):
    """Input black point, white point (code values) and gamma of channel ``c``.

    Fitted to native CSP 5.0.4 output (65 calibration tiles, every table within
    1 code value): each channel is y = 255 * clip((x - lo) / (hi - lo)) ** gamma.
    """
    s, k, h = float(shadows[c]), float(midtones[c]), float(highlights[c])
    lo, hi, log_gamma = 0.0, 255.0, 0.0
    if preserve:
        # Shadows/highlights become pure black/white points relative to the
        # strongest slider; midtones are taken relative to their plain mean.
        lo = max(shadows) - s
        hi = 255.0 - (h - min(highlights))
        mid = 0.5 - 0.00225 * (k - sum(midtones) / 3.0)
    else:
        # Each channel depends only on its own sliders.
        if s > 0:
            log_gamma -= 0.00225 * s
        elif s < 0:
            a = -s
            lo = 0.9985 * a - 0.000374 * a * a
            log_gamma += 0.003136 * a + 0.000005 * a * a
        if h > 0:
            hi = 255.0 - (0.9777 * h - 0.0002016 * h * h)
            log_gamma -= 0.0032666 * h + 0.0000003 * h * h
        elif h < 0:
            a = -h
            log_gamma += 0.002308 * a + 0.0000012 * a * a
        mid = 0.5 - k / 500.0
    # Midtones: the input ``mid`` maps to 0.5.
    gamma = math.exp(log_gamma) * math.log(0.5) / math.log(mid)
    return lo, max(hi, lo + 1.0), gamma


class ColorBalance(LutAdjustment):
    """CSP Color Balance: shadows / midtones / highlights, -100..100 per axis."""
    name = "Color Balance"

    def __init__(self, data: bytes):
        vals = [int.from_bytes(data[i:i + 4], "big", signed=True) for i in range(0, min(len(data), 40), 4)]
        vals += [0] * (10 - len(vals))
        self.preserve_luminosity = bool(vals[0])
        shadows, midtones, highlights = vals[1:4], vals[4:7], vals[7:10]
        tables = []
        for c in range(3):
            lo, hi, gamma = color_balance_levels(self.preserve_luminosity, shadows, midtones, highlights, c)
            y = np.clip((_LEVELS - lo) / (hi - lo), 0, 1) ** gamma
            tables.append(np.rint(y * 255))
        self.tables = np.array(tables)


class Levels(LutAdjustment):
    name = "Levels"
    approximate = True

    def __init__(self, data: bytes):
        tables = []
        for i in range(min(4, len(data) // 10)):
            lo, mid, hi, out_lo, out_hi = [int.from_bytes(data[i * 10 + 2 * k:i * 10 + 2 * k + 2], "big") / 65535.0
                                           for k in range(5)]
            t = np.clip((_LEVELS / 255.0 - lo) / max(hi - lo, 1e-6), 0, 1)
            m = (mid - lo) / max(hi - lo, 1e-6)
            gamma = np.log(0.5) / np.log(m) if 0 < m < 1 else 1.0
            tables.append(np.rint(np.clip(out_lo + (out_hi - out_lo) * t ** gamma, 0, 1) * 255))
        while len(tables) < 4:
            tables.append(_LEVELS.copy())
        master = tables[0].astype(np.intp)
        self.tables = np.array([master[tables[c].astype(np.intp)] for c in (1, 2, 3)], dtype=np.float64)


class BrightnessContrast(LutAdjustment):
    """CSP Brightness/Contrast, -100..100 each; exact against a native CSP calibration export.

    Computed in 16 bits and truncated to 8: brightness adds 258 * b, contrast scales
    around 32767.5 by Photoshop's legacy slope (100 / (100 - c), or (100 + c) / 100).
    Brightness is applied before a contrast increase and after a contrast decrease.
    """
    name = "Brightness/Contrast"

    def __init__(self, data: bytes):
        brightness = int.from_bytes(data[0:4], "big", signed=True)
        contrast = int.from_bytes(data[4:8], "big", signed=True)
        x = _LEVELS * 257.0
        offset = 258.0 * brightness
        center = 32767.5
        if contrast > 0:
            y = (x + offset - center) * (100.0 / max(100.0 - contrast, 1e-6)) + center
        else:
            y = (x - center) * ((100.0 + contrast) / 100.0) + center + offset
        table = np.clip(np.floor(y / 256.0), 0, 255)
        self.tables = np.array([table, table, table])


class Invert(LutAdjustment):
    name = "Reverse gradient"

    def __init__(self, data: bytes):
        self.tables = np.array([255 - _LEVELS] * 3)


class HueSaturation(Adjustment):
    """CSP Hue/Saturation/Luminosity, calibrated against a native CSP export (max error 2).

    Works on HSV value V (max channel) and saturation S = (max - min) / max; hue rotation
    keeps both. Luminosity is applied first: l < 0 scales V, l > 0 moves V toward white
    and scales S by (1 - l). Then saturation: s < 0 scales S by (1 + s) and moves V
    toward the HSL lightness (max + min) / 2 by |s|; s > 0 moves S toward 1 and adds
    min * s to V, with s capped where V reaches 1. Neutral grays are left unchanged.
    """
    name = "Hue/Saturation/Luminosity"

    def __init__(self, data: bytes):
        self.hue, self.sat, self.light = [int.from_bytes(data[i:i + 4], "big", signed=True) for i in (0, 4, 8)]

    def apply(self, rgb):
        rgb = np.rint(np.clip(rgb, 0, 1) * 255) / 255.0
        if self.hue:
            rgb = self._rotate_hue(rgb)
        v = rgb.max(axis=-1)
        mn = rgb.min(axis=-1)
        chroma = v - mn
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(v > 0, chroma / v, 0.0)
            weight = np.where(chroma[..., None] > 0, (v[..., None] - rgb) / chroma[..., None], 0.0)
        light = self.light / 100.0
        if light < 0:
            v = v * (1 + light)
        elif light > 0:
            v = v + (1 - v) * light
            s = s * (1 - light)
        mn = v * (1 - s)
        sat = self.sat / 100.0
        if sat < 0:
            v = v + ((v + mn) / 2 - v) * -sat
            s = s * (1 + sat)
        elif sat > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                cap = np.where(mn > 0, (1 - v) / mn, np.inf)
            amount = np.where(s > 0, np.minimum(sat, cap), 0.0)
            v = v + mn * amount
            s = s + (1 - s) * amount
        out = np.clip(v[..., None] * (1 - s[..., None] * weight), 0, 1)
        if (sat > 0 or light > 0) and not (sat < 0 or light < 0):
            # CSP truncates in the brightening branches (measured: rounding left +0.6..0.8).
            out = np.floor(out * 255 + 1e-6) / 255
        return out.astype(np.float32)

    def _rotate_hue(self, rgb):
        mx = rgb.max(axis=-1)
        mn = rgb.min(axis=-1)
        l = (mx + mn) / 2
        d = mx - mn
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(d > 0, d / np.where(l < 0.5, mx + mn, 2 - mx - mn), 0)
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            h = np.where(mx == r, (g - b) / d % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
        h = (np.nan_to_num(h) / 6.0 + self.hue / 360.0) % 1.0
        s = np.nan_to_num(s)
        q = np.where(l < 0.5, l * (1 + s), l + s - l * s)
        p = 2 * l - q

        def channel(t):
            t = t % 1.0
            return np.where(t < 1 / 6, p + (q - p) * 6 * t,
                            np.where(t < 0.5, q, np.where(t < 2 / 3, p + (q - p) * (2 / 3 - t) * 6, p)))
        return np.stack([channel(h + 1 / 3), channel(h), channel(h - 1 / 3)], axis=-1).astype(np.float32)


_GRADIENT_POSITION_SCALE = 32768.0
_GRADIENT_LUMA = np.array([0.299, 0.587, 0.114])
# Easing CSP applies to a gradient segment whose stop stores no curve points.
_GRADIENT_DEFAULT_CURVE = [(0.0, 0.0), (0.25, 0.1), (0.75, 0.9), (1.0, 1.0)]


def curve_eval(points: Sequence[Tuple[float, float]], x: np.ndarray) -> np.ndarray:
    """Evaluate a CSP curve (control points in 0..1) at x, in floating point.

    Same construction as ``curve_table``: quadratic Bezier segments joined at the
    midpoints of neighbouring interior control points; two points give a line.
    """
    pts = sorted((float(px), float(py)) for px, py in points)
    x = np.clip(np.asarray(x, dtype=np.float64), pts[0][0], pts[-1][0])
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1e-12)
    ends = [pts[0]] + [((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)
                       for i in range(1, len(pts) - 2)] + [pts[-1]]
    seg = np.clip(np.searchsorted([e[0] for e in ends], x, side="right") - 1, 0, len(ends) - 2)
    out = np.empty_like(x)
    for i in range(len(ends) - 1):
        sel = seg == i
        if not sel.any():
            continue
        (sx, sy), (cx, cy), (ex, ey) = ends[i], pts[i + 1], ends[i + 1]
        a = sx - 2 * cx + ex
        b = cx - sx
        c = sx - x[sel]
        if abs(a) < 1e-12:
            t = -c / (2 * b) if b else np.zeros_like(c)
        else:
            t = (-b + np.sqrt(np.maximum(b * b - a * c, 0))) / a
        t = np.clip(t, 0, 1)
        out[sel] = (1 - t) ** 2 * sy + 2 * (1 - t) * t * cy + t ** 2 * ey
    return out


class GradientMap(Adjustment):
    """CSP Gradient Map: each pixel's luminance picks a color from the gradient.

    Payload: a header (total size, header size, stop record size, stop count,
    ...), then per stop seven big-endian uint32s: r, g, b, opacity (8-bit value
    in the top byte), color source flag, position (0..32768) and the number of
    mixing-curve points; the curves follow as (x, y) float64 pairs. A stop's
    curve eases the segment from that stop to the next one. The points are
    control points of a CSP curve (as in Tone Curve); a stop without points uses
    CSP's default S curve. Calibrated against native CSP exports (Rec.601
    luminance; table error up to a few code values), so still reported as approximate.
    """
    name = "Gradient map"
    approximate = True

    def __init__(self, data: bytes):
        def u32(offset):
            if offset + 4 > len(data):
                raise ValueError("Truncated gradient map data.")
            return int.from_bytes(data[offset:offset + 4], "big")

        header, record, count = u32(4), u32(8), u32(12)
        if record < 28 or not 0 < count <= 256:
            raise ValueError("Unsupported gradient map layout.")
        offset = 4 + header
        stops = []
        for _ in range(count):
            r, g, b, _opacity, _flag, position, points = [u32(offset + 4 * k) for k in range(7)]
            stops.append([position / _GRADIENT_POSITION_SCALE, (r >> 24, g >> 24, b >> 24), points])
            offset += record
        for stop in stops:
            curve = []
            for _ in range(stop[2]):
                if offset + 16 > len(data):
                    raise ValueError("Truncated gradient map curve.")
                curve.append(struct.unpack(">dd", data[offset:offset + 16]))
                offset += 16
            stop[2] = curve
        stops.sort(key=lambda s: s[0])
        positions = np.array([s[0] for s in stops])
        colors = np.array([s[1] for s in stops], dtype=np.float64)
        t = _LEVELS / 255.0
        k = np.clip(np.searchsorted(positions, t, side="right") - 1, 0, len(stops) - 1)
        nxt = np.minimum(k + 1, len(stops) - 1)
        span = positions[nxt] - positions[k]
        f = np.where(span > 0, (t - positions[k]) / np.where(span > 0, span, 1), 0.0)
        for i, (_, _, curve) in enumerate(stops):
            sel = k == i
            if sel.any():
                f[sel] = curve_eval(curve if len(curve) >= 2 else _GRADIENT_DEFAULT_CURVE, f[sel])
        table = colors[k] + (colors[nxt] - colors[k]) * f[:, None]
        table[t <= positions[0]] = colors[0]
        table[t >= positions[-1]] = colors[-1]
        self.table = (np.rint(np.clip(table, 0, 255)) / 255.0).astype(np.float32)

    def apply(self, rgb):
        q = np.rint(np.clip(rgb, 0, 1) * 255)
        y = np.clip(np.rint(q @ _GRADIENT_LUMA.astype(np.float32)), 0, 255).astype(np.intp)
        return self.table[y]


FILTERS = {1: BrightnessContrast, 2: Levels, 3: ToneCurve, 4: HueSaturation, 5: ColorBalance, 6: Invert,
           9: GradientMap}
FILTER_NAMES = {1: "Brightness/Contrast", 2: "Levels", 3: "Tone Curve", 4: "Hue/Saturation/Luminosity",
                5: "Color Balance", 6: "Reverse gradient", 7: "Posterization", 8: "Binarization", 9: "Gradient map"}
# Photoshop redraws these adjustment layers with its own formulas (up to 67 code values
# apart from Clip Studio), so the layered PSD stores their rendered result as pixels.
BAKED_FILTERS = (4, 9)
BAKED_ADJUSTMENTS = tuple(FILTERS[index] for index in BAKED_FILTERS)


def parse_filter(info: bytes) -> Tuple[int, Optional[Adjustment]]:
    index = int.from_bytes(info[0:4], "big")
    size = int.from_bytes(info[4:8], "big")
    payload = info[8:8 + size]
    cls = FILTERS.get(index)
    if cls is None:
        return index, None
    try:
        return index, cls(payload)
    except ValueError:
        # Malformed or unknown variant: skipped with the usual warning.
        return index, None


# --------------------------------------------------------------------------- renderer


@dataclass
class RenderResult:
    image: np.ndarray  # (h, w, 4) uint8 straight-alpha RGBA
    width: int
    height: int
    dpi: int
    warnings: List[str]
    baked: List[dict] = field(default_factory=list)  # BakeCapture.finish() records


class BakeCapture:
    """Rendered result of baked adjustment layers, for the layered PSD.

    For each visible baked layer, ``<id>.raw`` holds canvas-sized planar A, R, G, B
    planes: the adjustment applied to everything below it (the layer's own opacity
    and mask are left to the PSD layer). Alpha is the backdrop's (255 inside the
    base for a clipped layer), so the pixel layer covers what it adjusted.
    ``<id>.json`` gives the covered box. Tiles write disjoint regions, so the
    memory-mapped planes need no lock once created.
    """

    def __init__(self, directory: Path, width: int, height: int):
        self.directory = Path(directory)
        self.width, self.height = width, height
        self._planes: Dict[int, np.memmap] = {}
        self._names: Dict[int, str] = {}
        self._lock = threading.Lock()

    def store(self, layer: Layer, x0, y0, adjusted, alpha, clipped: bool) -> None:
        with self._lock:
            planes = self._planes.get(layer.id)
            if planes is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                planes = np.memmap(self.directory / f"{layer.id}.raw", dtype=np.uint8, mode="w+",
                                   shape=(4, self.height, self.width))
                self._planes[layer.id] = planes
                self._names[layer.id] = layer.name
        # Layers inside a bordered folder also render the area around each tile.
        left, top = max(0, -x0), max(0, -y0)
        adjusted, alpha = adjusted[top:self.height - y0, left:self.width - x0], alpha[top:self.height - y0, left:self.width - x0]
        x0, y0 = x0 + left, y0 + top
        h, w = alpha.shape
        planes[0, y0:y0 + h, x0:x0 + w] = np.where(alpha > 0, 255, 0) if clipped else to_uint8(alpha)
        planes[1:, y0:y0 + h, x0:x0 + w] = np.moveaxis(to_uint8(adjusted), -1, 0)

    def finish(self) -> List[dict]:
        records = []
        try:
            for layer_id, planes in self._planes.items():
                planes.flush()
                rows = np.flatnonzero(planes[0].any(axis=1))
                cols = np.flatnonzero(planes[0].any(axis=0))
                box = ([int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1]
                       if rows.size else [0, 0, 0, 0])
                record = {"id": layer_id, "name": self._names[layer_id], "width": self.width,
                          "height": self.height, "box": box, "file": f"{layer_id}.raw"}
                (self.directory / f"{layer_id}.json").write_text(json.dumps(record), encoding="utf-8")
                records.append(record)
        finally:
            self.close()
        return records

    def close(self) -> None:
        # Unmap so Windows can delete the files with the job's temporary folder.
        for planes in self._planes.values():
            planes._mmap.close()
        self._planes = {}


class Renderer:
    def __init__(self, clip: ClipFile, adjustment_overrides: Optional[Dict[int, Adjustment]] = None,
                 bake_dir: Optional[Path] = None):
        self.clip = clip
        try:
            self.root, self.width, self.height, self.dpi = load_layer_tree(clip)
        except (sqlite3.Error, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ClipRenderError(f"Unsupported Clip Studio layer structure ({exc}).") from exc
        # key -> ((tile, order within tile), message). Tiles render on several threads;
        # keeping each warning's serial position makes the list order deterministic.
        self._warned: Dict[object, Tuple[Tuple[int, int], str]] = {}
        self._tile = threading.local()
        self._lock = threading.RLock()  # guards warnings and the adjustment cache across tile threads
        self._adjustments: Dict[int, Optional[Adjustment]] = dict(adjustment_overrides or {})
        self._bake = BakeCapture(bake_dir, self.width, self.height) if bake_dir is not None else None
        canvas = clip.db.execute("select * from Canvas").fetchone()
        if "CanvasUseColorAdjustment" in canvas.keys() and canvas["CanvasUseColorAdjustment"]:
            self.warn("canvas-adjustment", "The canvas has Clip Studio's document color adjustment enabled; "
                      "it is not applied to exports.")

    @property
    def warnings(self) -> List[str]:
        with self._lock:
            return [message for _position, message in sorted(self._warned.values(), key=lambda item: item[0])]

    def warn(self, key, message):
        local = self._tile
        order = getattr(local, "order", 0)
        local.order = order + 1
        position = (getattr(local, "index", -1), order)
        with self._lock:
            if key not in self._warned or position < self._warned[key][0]:
                self._warned[key] = (position, message)

    # -- per layer sources -------------------------------------------------

    def _mask(self, layer: Layer, x0, y0, w, h) -> Optional[np.ndarray]:
        if not layer.mask_enabled:
            return None
        off = self.clip.offscreen_for_mipmap(layer.get("LayerLayerMaskMipmap"))
        if off is None:
            return None
        ox = layer.get("LayerOffsetX", 0) + layer.get("LayerMaskOffsetX", 0) + layer.get("LayerMaskOffscrOffsetX", 0)
        oy = layer.get("LayerOffsetY", 0) + layer.get("LayerMaskOffsetY", 0) + layer.get("LayerMaskOffscrOffsetY", 0)
        return read_offscreen_region(off, x0 - ox, y0 - oy, w, h).astype(np.float32) / 255.0

    def _pixels(self, layer: Layer, x0, y0, w, h):
        """Return (rgb, alpha) float32 for a raster/fill layer, or None if empty."""
        if layer.get("DrawColorEnable"):
            color = [layer.get("DrawColorMain" + c, 0) / 4294967295.0 for c in ("Red", "Green", "Blue")]
            rgb = np.empty((h, w, 3), dtype=np.float32)
            rgb[...] = color
            return rgb, np.ones((h, w), dtype=np.float32)
        off = self.clip.offscreen_for_mipmap(layer.get("LayerRenderMipmap"))
        if off is None:
            return None
        if off.channels != 5:
            self.warn(("layout", layer.id), f"Layer '{layer.name}' uses an unsupported pixel layout and was skipped.")
            return None
        ox = layer.get("LayerOffsetX", 0) + layer.get("LayerRenderOffscrOffsetX", 0)
        oy = layer.get("LayerOffsetY", 0) + layer.get("LayerRenderOffscrOffsetY", 0)
        px = read_offscreen_region(off, x0 - ox, y0 - oy, w, h)
        if not px[..., 3].any():
            return None
        return px[..., :3].astype(np.float32) / 255.0, px[..., 3].astype(np.float32) / 255.0

    def _adjustment(self, layer: Layer) -> Optional[Adjustment]:
        with self._lock:
            return self._cached_adjustment(layer)

    def _cached_adjustment(self, layer: Layer) -> Optional[Adjustment]:
        if layer.id not in self._adjustments:
            index, adj = parse_filter(bytes(layer.get("FilterLayerInfo")))
            if adj is None:
                self.warn(("filter", layer.id),
                          f"Adjustment layer '{layer.name}' ({FILTER_NAMES.get(index, f'type {index}')}) is not supported "
                          "and was skipped; colors may differ from Clip Studio.")
            elif adj.approximate and layer.visible:
                self.warn(("approx", layer.id),
                          f"Adjustment layer '{layer.name}' ({adj.name}) is approximated; "
                          "colors may differ slightly from Clip Studio.")
            self._adjustments[layer.id] = adj
        return self._adjustments[layer.id]

    # -- compositing -------------------------------------------------------

    def _apply_adjustment(self, layer, rgb, a, x0, y0, w, h, extra_alpha=None, clipped=False):
        adj = self._adjustment(layer)
        if adj is None:
            return
        amount = np.full((h, w), layer.opacity, dtype=np.float32)
        mask = self._mask(layer, x0, y0, w, h)
        if mask is not None:
            amount *= mask
        if extra_alpha is not None:
            amount *= extra_alpha
        if not amount.any():
            return
        adjusted = adj.apply(rgb)
        if self._bake is not None and isinstance(adj, BAKED_ADJUSTMENTS):
            self._bake.store(layer, x0, y0, adjusted, a, clipped)
        rgb += (adjusted - rgb) * amount[..., None]
        quantize8(rgb)

    def _border(self, layer: Layer) -> Optional[Border]:
        info = layer.get("LayerEffectInfo")
        if not info:
            return None
        info = bytes(info)
        for effect in unsupported_effects(info):
            self.warn(("effect", effect, layer.id),
                      f"The {effect} effect on layer '{layer.name}' is not supported and was left out.")
        return parse_border(info, on_mask=layer.get("EffectRangeType", 0) == 1)

    def _group_opacity(self, layer: Layer) -> float:
        """Opacity still to apply to _render_isolated's result; a bordered layer already has it."""
        return layer.opacity if self._border(layer) is None else 1.0

    def _render_isolated(self, layer, x0, y0, w, h, cancel):
        """Render a layer (or folder) on its own transparent buffer (see _group_opacity)."""
        border = self._border(layer)
        if border is None:
            return self._render_content(layer, x0, y0, w, h, cancel)
        # The border depends on pixels around the region, so render a margin and crop it.
        pad = border.reach
        src = self._render_content(layer, x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad, cancel, masked=border.on_mask)
        if src is None or not src[1].any():
            return None
        inner = (slice(pad, pad + h), slice(pad, pad + w))
        coverage = border.coverage(src[1])[inner]
        alpha = src[1][inner]
        mask = None if border.on_mask else self._mask(layer, x0, y0, w, h)
        # The paint and its border are masked and faded separately (see _group_opacity).
        amount = layer.opacity if mask is None else layer.opacity * mask
        coverage, alpha = coverage * amount, alpha * amount
        rgb = np.empty((h, w, 3), dtype=np.float32)
        rgb[...] = border.color
        composite_over(rgb, coverage, src[0][inner], alpha, 0)
        return rgb, coverage

    def _render_content(self, layer, x0, y0, w, h, cancel, masked=True):
        if layer.is_folder:
            rgb = np.zeros((h, w, 3), dtype=np.float32)
            a = np.zeros((h, w), dtype=np.float32)
            self._composite_stack(layer.children, rgb, a, x0, y0, w, h, cancel)
        else:
            src = self._pixels(layer, x0, y0, w, h)
            if src is None:
                return None
            rgb, a = src
        mask = self._mask(layer, x0, y0, w, h) if masked else None
        if mask is not None:
            a = a * mask
        return rgb, a

    def _composite_stack(self, children, rgb, a, x0, y0, w, h, cancel):
        i = 0
        n = len(children)
        while i < n:
            if cancel is not None and cancel.is_set():
                raise RenderCanceled()
            base = children[i]
            j = i + 1
            while j < n and children[j].clip:
                j += 1
            clipped = children[i + 1:j]
            i = j
            if not base.visible:
                continue
            visible_clipped = [c for c in clipped if c.visible]
            is_adjustment = bool(base.get("FilterLayerInfo")) and not base.is_folder
            if is_adjustment:
                self._apply_adjustment(base, rgb, a, x0, y0, w, h)
                if visible_clipped:
                    self.warn(("clip-on-adjustment", base.id),
                              f"Layers clipped to adjustment layer '{base.name}' were skipped.")
                continue
            if base.is_folder and base.blend == 30 and not visible_clipped and self._border(base) is None:
                # Pass-through folder: children act directly on the backdrop.
                before_rgb, before_a = rgb.copy(), a.copy()
                self._composite_stack(base.children, rgb, a, x0, y0, w, h, cancel)
                amount = np.full((h, w), base.opacity, dtype=np.float32)
                mask = self._mask(base, x0, y0, w, h)
                if mask is not None:
                    amount *= mask
                if not np.all(amount >= 1.0):
                    rgb[...] = before_rgb + (rgb - before_rgb) * amount[..., None]
                    a[...] = before_a + (a - before_a) * amount
                    quantize8(rgb)
                    quantize8(a)
                continue
            src = self._render_isolated(base, x0, y0, w, h, cancel)
            if src is None:
                continue
            src_rgb, src_a = src
            if visible_clipped:
                src_rgb = src_rgb.copy()
                base_alpha = src_a
                for c in visible_clipped:
                    if c.get("FilterLayerInfo") and not c.is_folder:
                        self._apply_adjustment(c, src_rgb, base_alpha, x0, y0, w, h, clipped=True)
                        continue
                    csrc = self._render_isolated(c, x0, y0, w, h, cancel)
                    if csrc is None:
                        continue
                    c_rgb, c_a = csrc
                    cmode = c.blend
                    if cmode == 30:
                        cmode = 0
                    if cmode not in SUPPORTED_BLEND_MODES:
                        self.warn(("blend", cmode), f"Blend mode {cmode} (layer '{c.name}') is not supported; Normal was used.")
                        cmode = 0
                    composite_atop(src_rgb, base_alpha, c_rgb, c_a * self._group_opacity(c), cmode)
            mode = base.blend
            if mode == 30:
                mode = 0
            if mode not in SUPPORTED_BLEND_MODES:
                self.warn(("blend", mode), f"Blend mode {mode} (layer '{base.name}') is not supported; Normal was used.")
                mode = 0
            composite_over(rgb, a, src_rgb, src_a * self._group_opacity(base), mode)

    def render_region(self, x0, y0, w, h, cancel=None, children=None):
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        a = np.zeros((h, w), dtype=np.float32)
        self._composite_stack(self.root.children if children is None else children, rgb, a, x0, y0, w, h, cancel)
        return rgb, a

    def render(self, cancel: Optional[threading.Event] = None,
               progress: Optional[Callable[[float], None]] = None,
               threads: Optional[int] = None) -> RenderResult:
        out = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        tiles = [(x, y) for y in range(0, self.height, TILE) for x in range(0, self.width, TILE)]
        workers = min(RENDER_THREADS if threads is None else max(1, int(threads)), len(tiles))
        stop = _StopSignal(cancel)

        def draw(numbered):
            self._tile.index, (x, y) = numbered
            self._tile.order = 0
            w = min(TILE, self.width - x)
            h = min(TILE, self.height - y)
            rgb, a = self.render_region(x, y, w, h, stop)
            out[y:y + h, x:x + w, :3] = to_uint8(rgb)
            out[y:y + h, x:x + w, 3] = to_uint8(a)

        try:
            self._draw_tiles(draw, tiles, workers, stop, progress)
        except BaseException:
            if self._bake is not None:
                self._bake.close()
            raise
        baked = self._bake.finish() if self._bake is not None else []
        return RenderResult(out, self.width, self.height, self.dpi, list(self.warnings), baked)

    @staticmethod
    def _draw_tiles(draw, tiles, workers, stop, progress) -> None:
        if workers <= 1:
            for n, tile in enumerate(enumerate(tiles)):
                draw(tile)
                if progress is not None:
                    progress((n + 1) / len(tiles))
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip-render") as pool:
                pending = {pool.submit(draw, tile) for tile in enumerate(tiles)}
                done_count = 0
                while pending:
                    done, pending = wait(pending, return_when=FIRST_EXCEPTION)
                    failed = [f for f in done if f.exception() is not None]
                    if failed:
                        # Stop the other tiles; report a real error before a cancellation.
                        stop.set()
                        for future in pending:
                            future.cancel()
                        wait(pending)
                        errors = [f.exception() for f in failed]
                        raise next((e for e in errors if not isinstance(e, RenderCanceled)), errors[0])
                    done_count += len(done)
                    if progress is not None:
                        progress(done_count / len(tiles))

    def bakeable_layers(self) -> List[Layer]:
        """Visible adjustment layers the layered PSD stores as pixels (see BAKED_FILTERS)."""
        found = []

        def walk(children):
            for layer in children:
                if not layer.visible:
                    continue
                if layer.is_folder:
                    walk(layer.children)
                elif layer.get("FilterLayerInfo") and isinstance(self._adjustment(layer), BAKED_ADJUSTMENTS):
                    found.append(layer)
        walk(self.root.children)
        return found


class _StopSignal:
    """Set when the caller cancels or another render thread failed."""

    def __init__(self, cancel: Optional[threading.Event]):
        self._cancel = cancel
        self._stop = threading.Event()

    def set(self) -> None:
        self._stop.set()

    def is_set(self) -> bool:
        return self._stop.is_set() or (self._cancel is not None and self._cancel.is_set())


def to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)


def render_clip(path: Path, cancel: Optional[threading.Event] = None,
                progress: Optional[Callable[[float], None]] = None) -> RenderResult:
    with ClipFile(path) as clip:
        return Renderer(clip).render(cancel=cancel, progress=progress)


def _canvas_profile_from_db(db: sqlite3.Connection) -> Optional[bytes]:
    columns = {r[1] for r in db.execute("pragma table_info(Canvas)")}
    for col in ("CanvasSrcProfile", "CanvasDstProfile"):
        if col not in columns:
            continue
        row = db.execute(f"select {col} from Canvas").fetchone()
        value = row[0] if row else None
        if (isinstance(value, (bytes, bytearray)) and len(value) > 128
                and value[36:40] == b"acsp" and value[16:20] == b"RGB "):
            return bytes(value)
    return None


def canvas_icc_profile(clip: ClipFile) -> Optional[bytes]:
    """Return the document's RGB ICC profile as stored in the canvas."""
    return _canvas_profile_from_db(clip.db)


# Standard RGB working spaces are kept as the canvas declares them. Anything else
# is a device profile: desktop CSP defaults new canvases to the monitor profile
# (e.g. "Monitor 1-low"), and CSP's own exports of such canvases are tagged
# sRGB with unchanged pixel values. Embedding the monitor profile instead made
# color-managed viewers shift the colors (up to 65 code values in blue).
_WORKING_SPACE_NAMES = ("srgb", "adobe rgb", "adobergb", "display p3", "dci-p3", "prophoto", "romm",
                        "rec. 2020", "rec.2020", "bt.2020", "bt2020", "rec. 709", "rec.709",
                        "apple rgb", "colormatch", "wide gamut", "ecirgb", "eci-rgb")
_SRGB_PROFILE: Optional[bytes] = None


def srgb_profile() -> bytes:
    global _SRGB_PROFILE
    if _SRGB_PROFILE is None:
        from PIL import ImageCms
        _SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    return _SRGB_PROFILE


def icc_profile_description(icc: bytes) -> str:
    from PIL import ImageCms
    try:
        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    except Exception:
        return ""


def choose_export_profile(canvas_icc: Optional[bytes]) -> Tuple[Optional[bytes], Optional[str]]:
    """Return (profile to embed in every output, warning or None)."""
    if not canvas_icc:
        return None, None
    name = icc_profile_description(canvas_icc)
    if name and any(key in name.lower() for key in _WORKING_SPACE_NAMES):
        return canvas_icc, None
    label = f"'{name}'" if name else "an unreadable profile"
    return srgb_profile(), (
        f"The canvas color profile is {label}, a display/device profile rather than a working space. "
        "Exports are tagged sRGB, as Clip Studio's own exports of such canvases are; pixel values are unchanged.")


def export_icc_profile(clip: ClipFile) -> Tuple[Optional[bytes], Optional[str]]:
    return choose_export_profile(canvas_icc_profile(clip))


def read_export_icc_profile(path: Path) -> Tuple[Optional[bytes], Optional[str]]:
    """Like export_icc_profile, but reads only the embedded database (no layer data)."""
    with open(path, "rb") as handle:
        if handle.read(8) != b"CSFCHUNK":
            raise ClipRenderError("Not a Clip Studio file (missing CSFCHUNK header).")
        handle.seek(24)
        while True:
            header = handle.read(16)
            if len(header) < 16:
                raise ClipRenderError("Clip Studio file has no readable embedded database.")
            if header[:4] != b"CHNK":
                raise ClipRenderError("Corrupt Clip Studio chunk table.")
            size = int.from_bytes(header[12:16], "big")
            if header[4:8] == b"SQLi":
                sqlite_bytes = handle.read(size)
                break
            handle.seek(size, 1)
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(sqlite_bytes)
        return choose_export_profile(_canvas_profile_from_db(db))
    except (sqlite3.Error, MemoryError) as exc:
        raise ClipRenderError(f"Unreadable Clip Studio database ({exc}).") from exc
    finally:
        db.close()
