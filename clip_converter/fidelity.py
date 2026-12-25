"""Automatic fidelity check against Clip Studio's own render.

Every .clip saved by Clip Studio embeds a small ``CanvasPreview`` image that
Clip Studio rendered itself. After a flattened export we shrink our render to
that size and compare the two per luminance band. Calibrated on real
paintings: matching renders stay within about ±1.5 code values in the darkest
band and ~0.3 overall, so a band drifting past ``BAND_LIMIT`` means the export
probably looks different from the file in Clip Studio.
"""
from __future__ import annotations

import io
import sqlite3
from typing import Any, Dict, Optional

import numpy as np

BAND_LIMIT = 3.0          # mean code-value difference allowed in any band (2x noise floor)
MIN_BAND_PIXELS = 500     # ignore bands with too few pixels to be meaningful
MIN_PREVIEW_PIXELS = 64 * 64
BANDS = [(0, 32, "deep shadows"), (32, 64, "shadows"), (64, 96, "dark tones"), (96, 128, "lower midtones"),
         (128, 160, "midtones"), (160, 192, "upper midtones"), (192, 224, "light tones"), (224, 256, "highlights")]


def read_canvas_preview(clip) -> Optional[bytes]:
    """The PNG/JPEG blob Clip Studio stored on save, or None if absent."""
    try:
        row = clip.db.execute("select ImageData from CanvasPreview").fetchone()
    except sqlite3.Error:
        return None
    value = row[0] if row else None
    return bytes(value) if isinstance(value, (bytes, bytearray)) and value else None


def _on_white(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    return rgb * alpha + 255.0 * (1.0 - alpha)


def compare_with_preview(image, preview_blob: bytes) -> Optional[Dict[str, Any]]:
    """Compare a full-size PIL render with the embedded preview.

    Returns None when the preview cannot be used (unreadable, tiny, or a
    different aspect ratio); otherwise a dict of statistics with ``ok``.
    """
    from PIL import Image

    try:
        preview = Image.open(io.BytesIO(preview_blob))
        preview.load()
    except Exception:
        return None
    pw, ph = preview.size
    w, h = image.size
    if pw * ph < MIN_PREVIEW_PIXELS or not w or not h:
        return None
    if abs((pw / ph) / (w / h) - 1.0) > 0.02:
        return None
    # Pillow resamples RGBA premultiplied, so shrinking first and matting on
    # white afterwards equals matting the full image first (both are linear).
    small = image.convert("RGBA").resize((pw, ph), Image.BOX)
    ours = _on_white(np.asarray(small))
    theirs = _on_white(np.asarray(preview.convert("RGBA")))
    diff = ours - theirs
    lum = theirs.mean(axis=-1)
    bands = []
    worst = None
    for low, high, name in BANDS:
        mask = (lum >= low) & (lum < high)
        count = int(mask.sum())
        if count < MIN_BAND_PIXELS:
            continue
        mean = diff[mask].mean(axis=0)
        band = {"low": low, "high": high - 1, "name": name, "pixels": count,
                "mean_diff": [round(float(v), 2) for v in mean]}
        bands.append(band)
        size = float(np.abs(mean).max())
        if worst is None or size > worst[0]:
            worst = (size, band)
    if not bands:
        return None
    worst_size, worst_band = worst
    return {
        "preview_size": [pw, ph],
        "mean_abs_diff": round(float(np.abs(diff).mean()), 2),
        "bands": bands,
        "worst_band": worst_band["name"],
        "worst_band_diff": round(worst_size, 2),
        "limit": BAND_LIMIT,
        "ok": worst_size <= BAND_LIMIT,
    }


def fidelity_warning(stats: Optional[Dict[str, Any]]) -> Optional[str]:
    if not stats or stats["ok"]:
        return None
    band = next(item for item in stats["bands"] if item["name"] == stats["worst_band"])
    channel = max(range(3), key=lambda index: abs(band["mean_diff"][index]))
    direction = "lighter" if band["mean_diff"][channel] > 0 else "darker"
    return (
        f"Fidelity check: the export looks {direction} than Clip Studio's own preview in the {band['name']} "
        f"({abs(band['mean_diff'][channel]):.1f} code values, limit {stats['limit']:.0f}). "
        "Compare it with the file open in Clip Studio before delivering."
    )
