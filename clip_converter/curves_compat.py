"""Scoped psd-tools 1.19 Curves mapping support; no resource mutation.

Only 8-bit RGB mapping resources with explicit channel indices are supported.
Point curves retain the installed renderer. Mapping tables use byte indices,
individual channels first and the composite/master table last.
"""
from contextlib import contextmanager
from numbers import Integral
import threading


_CURVES_RENDER_LOCK = threading.RLock()


def _apply_mapping(img, colormode, layer):
    import numpy as np
    from psd_tools.constants import ColorMode
    from psd_tools.psd.adjustments import CurvesExtraMarker
    from psd_tools.composite.adjustments import _preserve_alpha

    if layer._psd.depth != 8 or colormode != ColorMode.RGB:
        raise ValueError("Curves mapping compatibility supports only 8-bit RGB documents.")
    data = layer.data
    extra = data.extra
    if data.version != 1 or not isinstance(extra, CurvesExtraMarker) or extra.version != 3:
        raise ValueError("Unsupported Curves mapping resource; expected version 1 with explicit version 3 channels.")

    luts = {}
    seen = set()
    identity = list(range(256))
    for item in extra:
        channel = item.channel_id
        if isinstance(channel, bool) or not isinstance(channel, Integral) or channel not in range(4) or channel in seen:
            raise ValueError("Invalid or unsupported Curves mapping channel; expected unique RGB indices 0..3.")
        seen.add(channel)
        table = item.points
        if len(table) != 256 or any(isinstance(v, bool) or not isinstance(v, Integral) or not 0 <= v <= 255 for v in table):
            raise ValueError("Invalid Curves mapping table; expected 256 integer output bytes.")
        # Identity must not quantize a previously composited fractional value.
        if table != identity:
            luts[channel] = np.asarray(table, dtype=np.float32) / np.float32(255)
    if data.count_map != sum(1 << c for c in seen) or len(data.data) != len(seen):
        raise ValueError("Inconsistent Curves mapping channel metadata.")

    def apply_tables(color, mode):
        def lookup(values, table):
            # Compositing produces floats, while these tables address bytes.
            # Round to the nearest input byte (half upward), then directly
            # index the table. No cubic interpolation of scalar outputs.
            indices = np.floor(np.clip(values, 0, 1) * np.float32(255) + np.float32(0.5)).astype(np.uint8)
            return table[indices]

        out = color.astype(np.float32, copy=True)
        for channel in (1, 2, 3):
            if channel in luts:
                out[..., channel - 1] = lookup(color[..., channel - 1], luts[channel])
        if 0 in luts:
            out = lookup(out, luts[0])
        return out

    # The upstream compositor passes color only. Retain its alpha convention
    # also when this function is called with RGBA by a test or integration.
    return _preserve_alpha(apply_tables)(img, colormode)


@contextmanager
def curves_mapping_compatibility(psd):
    """Temporarily dispatch mappings during this app's serialized render.

    Registry mutation is process-local and always restored, including failures.
    All application compositing must enter this scope; unrelated threads calling
    psd-tools directly would otherwise observe the temporary handler.
    """
    with _CURVES_RENDER_LOCK:
        mappings = [layer for layer in psd.descendants()
                    if getattr(layer, "kind", None) == "curves" and layer.data.is_map]
        if not mappings:
            yield
            return
        from psd_tools.constants import ColorMode
        from psd_tools.composite.adjustments import ADJUSTMENT_FUNC

        # Some upstream color modes skip adjustment dispatch altogether. Fail
        # explicitly for a visible mapping rather than silently omitting it.
        if (psd.depth != 8 or psd.color_mode != ColorMode.RGB) and any(layer.is_visible() for layer in mappings):
            raise ValueError("Curves mapping compatibility supports only 8-bit RGB documents.")
        original = ADJUSTMENT_FUNC["curves"]

        def dispatch(img, colormode, layer):
            if layer.data.is_map:
                return _apply_mapping(img, colormode, layer)
            return original(img, colormode, layer)

        ADJUSTMENT_FUNC["curves"] = dispatch
        try:
            yield
        finally:
            ADJUSTMENT_FUNC["curves"] = original
