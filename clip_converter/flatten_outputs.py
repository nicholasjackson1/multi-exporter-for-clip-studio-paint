from __future__ import annotations

import math
import os
import struct
import threading
import uuid
import os.path
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from .models import FormatResult
from . import performance as perf
from .engine_upstream import ConversionCanceledError
from .fs_commit import replace_when_unlocked, unlink_when_unlocked
from .output_validation import inspect_output
from .curves_compat import curves_mapping_compatibility


# Full-document compositing allocates several canvas-sized float32 arrays. Keep
# only one render/export pipeline active per process even when file conversion is
# otherwise parallel.
_FLATTEN_EXPORT_LOCK = threading.Lock()


class FlattenCanceledError(ConversionCanceledError):
    def __init__(self, results=(), warnings=()):
        super().__init__("Flattened export canceled at a safe boundary.")
        self.partial_results = list(results)
        self.warnings = list(warnings)


def _check_canceled(cancel_event, results=(), warnings=()) -> None:
    perf.cancellation(cancel_event, "cancel_observed_flatten_boundary")
    if cancel_event is not None and cancel_event.is_set():
        raise FlattenCanceledError(results, warnings)


class FlattenExportError(RuntimeError):
    def __init__(
        self,
        message: str,
        partial_results: List[FormatResult],
        warnings: List[str],
        failed_format: Optional[str] = None,
        failed_path: Optional[str] = None,
        cleanup_error: Optional[str] = None,
        failed_stage: Optional[str] = None,
    ):
        super().__init__(message)
        self.partial_results = list(partial_results)
        self.warnings = list(warnings)
        self.failed_format = failed_format
        self.failed_path = failed_path
        self.cleanup_error = cleanup_error
        self.failed_stage = failed_stage


@perf.timed("alpha_matting_and_rgb_conversion")
def _flatten_to_rgb(image):
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA"):
        from PIL import Image

        base = image.convert("RGBA")
        background = Image.new("RGBA", base.size, (255, 255, 255, 255))
        merged = Image.alpha_composite(background, base)
        return merged.convert("RGB")
    return image.convert("RGB")


def _coerce_positive_dpi(value: object) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return int(round(parsed))


def _extract_bbox(layer) -> Optional[Tuple[int, int, int, int]]:
    bbox = getattr(layer, "bbox", None)
    if bbox is None:
        return None

    if isinstance(bbox, tuple) and len(bbox) == 4:
        left, top, right, bottom = bbox
    elif all(hasattr(bbox, attr) for attr in ("x1", "y1", "x2", "y2")):
        left, top, right, bottom = bbox.x1, bbox.y1, bbox.x2, bbox.y2
    else:
        return None

    left = int(left)
    top = int(top)
    right = int(right)
    bottom = int(bottom)

    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _compute_visible_union_bbox(psd) -> Optional[Tuple[int, int, int, int]]:
    min_left = 10**9
    min_top = 10**9
    max_right = -10**9
    max_bottom = -10**9
    count = 0

    for layer in psd.descendants():
        try:
            if not layer.is_visible():
                continue
        except Exception:
            continue

        bbox = _extract_bbox(layer)
        if not bbox:
            continue

        left, top, right, bottom = bbox
        min_left = min(min_left, left)
        min_top = min(min_top, top)
        max_right = max(max_right, right)
        max_bottom = max(max_bottom, bottom)
        count += 1

    if count == 0:
        return None
    return min_left, min_top, max_right, max_bottom


def _parse_resolution_info_resource(data: object) -> Optional[int]:
    if data is None:
        return None

    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        if len(raw) >= 16:
            try:
                h_res_raw, _, _, v_res_raw, _, _ = struct.unpack(">IHHIHH", raw[:16])
                h_res = h_res_raw / 65536.0
                v_res = v_res_raw / 65536.0
                return _coerce_positive_dpi(h_res or v_res)
            except Exception:
                pass

    # psd-tools ResoulutionInfo stores unsigned 16.16 values, unlike the
    # legacy attributes below, which already contain DPI. Keep the existing
    # scalar, horizontal-first policy for non-square resolution metadata.
    for attr in ("horizontal", "vertical"):
        try:
            dpi = _coerce_positive_dpi(getattr(data, attr) / 65536.0)
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if dpi:
            return dpi

    for attr in ("h_res", "hres", "horizontal_resolution", "x_resolution", "resolution"):
        if hasattr(data, attr):
            dpi = _coerce_positive_dpi(getattr(data, attr))
            if dpi:
                return dpi

    if isinstance(data, (tuple, list)) and data:
        return _coerce_positive_dpi(data[0])

    return None


def _extract_dpi_from_psd_resources(psd) -> Optional[int]:
    image_resources = getattr(psd, "image_resources", None)
    if image_resources is None or not hasattr(image_resources, "get_data"):
        return None

    resource_ids = [1005]  # Photoshop "ResolutionInfo" resource.
    try:
        from psd_tools.constants import Resource

        resource_ids.insert(0, Resource.RESOLUTION_INFO)
    except Exception:
        pass

    for resource_id in resource_ids:
        try:
            resource_data = image_resources.get_data(resource_id)
        except Exception:
            continue
        dpi = _parse_resolution_info_resource(resource_data)
        if dpi:
            return dpi

    return None


def _extract_visible_hue_saturation_adjustments(psd) -> List[Tuple[int, int, int]]:
    try:
        from psd_tools.constants import Tag
    except Exception:
        return []

    adjustments: List[Tuple[int, int, int]] = []
    for layer in psd.descendants():
        if getattr(layer, "kind", None) != "huesaturation":
            continue

        try:
            if not layer.is_visible():
                continue
        except Exception:
            continue

        tagged_blocks = getattr(layer, "tagged_blocks", None)
        if tagged_blocks is None:
            continue

        block = tagged_blocks.get(Tag.HUE_SATURATION)
        if block is None:
            continue

        data = getattr(block, "data", None)
        master = getattr(data, "master", None)
        if not isinstance(master, (tuple, list)) or len(master) < 3:
            continue

        try:
            hue = int(master[0])
            saturation = int(master[1])
            lightness = int(master[2])
        except Exception:
            continue

        if hue or saturation or lightness:
            adjustments.append((hue, saturation, lightness))

    return adjustments


def _apply_hue_saturation_adjustment(image, hue: int, saturation: int, lightness: int, warnings: List[str]):
    from PIL import Image, ImageChops, ImageEnhance

    alpha = None
    if image.mode in ("RGBA", "LA"):
        rgba = image.convert("RGBA")
        alpha = rgba.getchannel("A")
        working = rgba.convert("RGB")
    else:
        working = image.convert("RGB")

    if saturation:
        if hue == 0 and saturation <= -100 and lightness == 0:
            # Photoshop Hue/Saturation at -100 behaves closer to HSL lightness than
            # Pillow's ColorEnhance grayscale conversion. This path improves tone match.
            r, g, b = working.split()
            max_rg = ImageChops.lighter(r, g)
            max_rgb = ImageChops.lighter(max_rg, b)
            min_rg = ImageChops.darker(r, g)
            min_rgb = ImageChops.darker(min_rg, b)
            gray = ImageChops.add(max_rgb, min_rgb, scale=2.0)
            working = Image.merge("RGB", (gray, gray, gray))
            warnings.append("Applied HSL-style full desaturation for Hue/Saturation -100.")
        else:
            saturation_factor = max(0.0, (saturation + 100) / 100.0)
            working = ImageEnhance.Color(working).enhance(saturation_factor)

    if lightness:
        brightness_factor = max(0.0, (lightness + 100) / 100.0)
        working = ImageEnhance.Brightness(working).enhance(brightness_factor)

    if hue:
        warnings.append("Hue shift in Hue/Saturation adjustment is not yet applied in flattened exports.")

    if alpha is not None:
        out = working.convert("RGBA")
        out.putalpha(alpha)
        return out
    return working


def _merged_image_is_only_a_preview(psd_path: Path, image) -> Optional[str]:
    """Why the stored merged image is not the real artwork, or None if it is.

    Layered PSDs written by this app's converter before 2026-10-17 store Clip
    Studio's small canvas preview, enlarged with nearest-neighbour scaling (or a
    blank one); newer ones store the full render, which their sidecar records.
    """
    import numpy as np
    from .provenance import merged_image_kind, metadata_path

    if merged_image_kind(Path(psd_path)) == "render":
        return None
    if metadata_path(Path(psd_path)).is_file():
        return ("This PSD was exported by Multi-Exporter for Clip Studio Paint, so its merged image is only a preview; "
                "the layers were recomposited. For exact colors, export from the original .clip instead.")
    extrema = image.getextrema()
    if all(low == high for low, high in (extrema if isinstance(extrema[0], tuple) else [extrema])):
        return "This PSD's merged image is blank, so the layers were recomposited."
    # Nearest-neighbour enlargement repeats whole rows and columns. Check a
    # central crop: real full-resolution artwork rarely repeats most of both.
    width, height = image.size
    size = min(1024, width, height)
    left, top = (width - size) // 2, (height - size) // 2
    crop = np.asarray(image.crop((left, top, left + size, top + size)))
    if size >= 64:
        same_rows = float(np.all(crop[1:] == crop[:-1], axis=tuple(range(1, crop.ndim))).mean())
        same_cols = float(np.all(crop[:, 1:] == crop[:, :-1], axis=(0,) + tuple(range(2, crop.ndim))).mean())
        if same_rows > 0.6 and same_cols > 0.6:
            return ("This PSD's merged image is a low-resolution preview, so the layers were recomposited; "
                    "colors and effects may differ from the original application.")
    return None


def _saved_psd_composite(psd, warnings: List[str], psd_path: Path):
    """The merged image stored in the PSD (what Photoshop or Clip Studio rendered).

    Returns (image, icc_profile), or (None, None) when the file has no usable
    merged image (e.g. saved with Maximize Compatibility off).
    """
    from psd_tools.constants import Resource

    if not psd.has_preview():
        return None, None
    image = psd.topil(apply_icc=False)
    if image is None:
        return None, None
    reason = _merged_image_is_only_a_preview(psd_path, image)
    if reason:
        warnings.append(reason)
        return None, None
    icc_profile = psd.image_resources.get_data(Resource.ICC_PROFILE)
    if image.mode in ("RGB", "RGBA"):
        return image, bytes(icc_profile) if icc_profile else None
    # CMYK, Lab, grayscale, 16-bit…: convert to sRGB so every format can be written.
    converted = psd.topil(apply_icc=True) or image
    converted = converted.convert("RGBA" if "A" in converted.mode else "RGB")
    warnings.append(f"Converted the {psd.color_mode.name.title()} PSD to RGB (sRGB) for flattened exports.")
    return converted, None


def _load_flattened_image(psd_path: Path, source_dpi_hint: Optional[int] = None, cancel_event=None,
                          use_saved_composite: bool = False):
    _check_canceled(cancel_event)
    try:
        from psd_tools import PSDImage
    except ImportError as exc:
        raise RuntimeError("psd-tools is required for non-PSD exports. Install from requirements.txt.") from exc

    try:
        with perf.stage("intermediate_loading_parsing"):
            psd = PSDImage.open(str(psd_path))
    except Exception as exc:
        _check_canceled(cancel_event)
        raise FlattenExportError(str(exc), [], [], failed_stage="psd_open") from exc
    _check_canceled(cancel_event)
    warnings: List[str] = []

    if use_saved_composite:
        try:
            with perf.stage("intermediate_loading_parsing"):
                saved, saved_icc = _saved_psd_composite(psd, warnings, psd_path)
        except Exception as exc:
            _check_canceled(cancel_event)
            raise FlattenExportError(str(exc), [], warnings, failed_stage="psd_composite_read") from exc
        if saved is not None:
            _check_canceled(cancel_event, warnings=warnings)
            source_dpi = _extract_dpi_from_psd_resources(psd) or _coerce_positive_dpi(source_dpi_hint)
            return saved, saved_icc, source_dpi, warnings
        if not warnings:
            warnings.append(
                "This PSD has no saved merged image (Maximize Compatibility was off), so its layers were "
                "recomposited; colors and effects may differ from Photoshop."
            )

    # Keep flattened exports clamped to the PSD canvas to avoid accidental margin growth
    # from out-of-canvas layer bounds reported by certain source files.
    canvas_width, canvas_height = psd.size
    union_bbox = _compute_visible_union_bbox(psd)
    if union_bbox:
        left, top, right, bottom = union_bbox
        union_width = right - left
        union_height = bottom - top
        if union_width > canvas_width or union_height > canvas_height:
            warnings.append(
                "Detected visible layer bounds outside canvas; flattening is clamped to canvas size "
                f"{canvas_width}x{canvas_height}."
            )

    _check_canceled(cancel_event, warnings=warnings)
    try:
        with perf.stage("layer_compositing"), curves_mapping_compatibility(psd):
            image = psd.composite(force=True, ignore_preview=True)
    except Exception as exc:
        _check_canceled(cancel_event, warnings=warnings)
        failure = FlattenExportError(str(exc), [], warnings, failed_stage="psd_render")
        failure.diagnostic_context = {"dimensions": list(psd.size),
                                      "depth": getattr(psd, "depth", None),
                                      "color_mode": str(getattr(psd, "color_mode", None))}
        raise failure from exc
    # psd-tools composite is synchronous and cannot safely be interrupted in
    # this process. Discard its result before encoding if canceled meanwhile.
    _check_canceled(cancel_event, warnings=warnings)
    if image is None:
        raise RuntimeError(f"Could not compose flattened image from PSD: {psd_path}")

    hue_saturation_adjustments = _extract_visible_hue_saturation_adjustments(psd)
    applied_adjustments = 0
    for hue, saturation, lightness in hue_saturation_adjustments:
        _check_canceled(cancel_event, warnings=warnings)
        with perf.stage("adjustment_processing"):
            image = _apply_hue_saturation_adjustment(image, hue, saturation, lightness, warnings)
        applied_adjustments += 1

    if applied_adjustments:
        warnings.append(
            f"Applied {applied_adjustments} visible Hue/Saturation adjustment layer(s) to flattened exports."
        )

    source_dpi = _extract_dpi_from_psd_resources(psd)
    if not source_dpi:
        dpi_raw = image.info.get("dpi")
        if isinstance(dpi_raw, tuple) and dpi_raw:
            source_dpi = _coerce_positive_dpi(dpi_raw[0])
        else:
            source_dpi = _coerce_positive_dpi(dpi_raw)

    if not source_dpi:
        source_dpi = _coerce_positive_dpi(source_dpi_hint)

    icc_profile = image.info.get("icc_profile")
    return image, icc_profile, source_dpi, warnings


def _render_clip_image(source_clip: Path, cancel_event=None, progress=None, bake_dir: Optional[Path] = None,
                       baked: Optional[list] = None):
    """Composite the .clip directly with Clip Studio semantics (see clip_render).

    With ``bake_dir`` the baked adjustment layers' results are written there for the
    layered PSD, and their records are appended to ``baked``.
    """
    from PIL import Image
    from . import clip_render
    from .fidelity import read_canvas_preview

    _check_canceled(cancel_event)
    try:
        with perf.stage("layer_compositing"), clip_render.ClipFile(source_clip) as clip:
            result = clip_render.Renderer(clip, bake_dir=bake_dir).render(cancel=cancel_event, progress=progress)
            icc_profile, profile_warning = clip_render.export_icc_profile(clip)
            preview_blob = read_canvas_preview(clip)
            if baked is not None:
                baked.extend(result.baked)
    except clip_render.RenderCanceled as exc:
        raise FlattenCanceledError() from exc
    except clip_render.ClipRenderError:
        raise
    except Exception as exc:
        _check_canceled(cancel_event)
        raise FlattenExportError(str(exc), [], [], failed_stage="clip_render") from exc
    _check_canceled(cancel_event, warnings=result.warnings)
    image = Image.fromarray(result.image, "RGBA")
    result.image = None
    if icc_profile:
        image.info["icc_profile"] = icc_profile
    warnings = list(result.warnings) + ([profile_warning] if profile_warning else [])
    return image, icc_profile, _coerce_positive_dpi(result.dpi), warnings, preview_blob


class RenderedClip:
    """One direct render shared by the layered PSD and the flattened formats."""

    def __init__(self, image, icc_profile, dpi, warnings, preview_blob, baked):
        self.image = image
        self.icc_profile = icc_profile
        self.dpi = dpi
        self.warnings = warnings
        self.preview_blob = preview_blob
        self.baked = baked  # BakeCapture records


def write_planar_rgb(image, path: Path) -> None:
    """The render on white as planar R, G, B planes: the layered PSD's merged image."""
    import numpy as np

    rgb = np.asarray(_flatten_to_rgb(image))
    with open(path, "wb") as handle:
        for channel in range(3):
            handle.write(np.ascontiguousarray(rgb[..., channel]).tobytes())


def render_clip_for_layered(source_clip: Path, work_dir: Path, cancel_event=None, progress=None) -> RenderedClip:
    """Render the .clip for its layered PSD (merged image and baked layers in ``work_dir``).

    Takes the same one-render-per-process lock as the flattened exports.
    """
    _check_canceled(cancel_event)
    with perf.stage("flatten_lock_wait", "waiting"):
        while not _FLATTEN_EXPORT_LOCK.acquire(timeout=0.1):
            _check_canceled(cancel_event)
    try:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        baked: list = []
        image, icc_profile, dpi, warnings, preview_blob = _render_clip_image(
            source_clip, cancel_event, progress, bake_dir=Path(work_dir) / "baked", baked=baked)
        with perf.stage("merged_image_write"):
            write_planar_rgb(image, Path(work_dir) / "merged.rgb")
        return RenderedClip(image, icc_profile, dpi, warnings, preview_blob, baked)
    finally:
        _FLATTEN_EXPORT_LOCK.release()


def _fidelity_warnings(image, preview_blob: Optional[bytes]) -> List[str]:
    """Compare the render with Clip Studio's embedded preview (never fails an export)."""
    if not preview_blob:
        return []
    from .fidelity import compare_with_preview, fidelity_warning
    try:
        with perf.stage("fidelity_check"):
            message = fidelity_warning(compare_with_preview(image, preview_blob))
    except Exception:
        return []
    return [message] if message else []


def _fit_long_edge(image, max_edge: Optional[int]):
    """Downscale (never enlarge) so the long edge is at most max_edge."""
    if not max_edge or max(image.size) <= max_edge:
        return image
    from PIL import Image

    scale = max_edge / max(image.size)
    size = (max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
    with perf.stage("jpeg_resize"):
        return image.resize(size, Image.LANCZOS)


JPEG_MIN_TARGET_QUALITY = 30


def _encode_jpeg_for_target(image, max_quality: int, target_kb: int, jpeg_kwargs: dict):
    """Highest quality <= max_quality whose file fits target_kb.

    Returns (bytes, quality, fits). When even the lowest quality is too big,
    returns that smallest encoding with fits=False.
    """
    import io

    def encode(quality: int) -> bytes:
        options = {**jpeg_kwargs, "quality": quality}
        buffer = io.BytesIO()
        try:
            image.save(buffer, optimize=True, **options)
        except OSError as exc:
            # Same Pillow limit as the full-size path: retry without optimization.
            if "broken data stream" not in str(exc):
                raise
            buffer = io.BytesIO()
            image.save(buffer, optimize=False, **options)
        return buffer.getvalue()

    limit = target_kb * 1024
    best = encode(max_quality)
    if len(best) <= limit:
        return best, max_quality, True
    low, high, best_quality, best = JPEG_MIN_TARGET_QUALITY, max_quality - 1, None, None
    while low <= high:
        middle = (low + high) // 2
        data = encode(middle)
        if len(data) <= limit:
            best, best_quality, low = data, middle, middle + 1
        else:
            high = middle - 1
    if best is not None:
        return best, best_quality, True
    smallest = encode(JPEG_MIN_TARGET_QUALITY)
    return smallest, JPEG_MIN_TARGET_QUALITY, False


def _flat_psd_output_path(output_base: Path) -> Path:
    return output_base.with_name(f"{output_base.name}_flat.psd")


@perf.timed("encoder_flat_psd")
def _save_flat_psd(image, output_path: Path, icc_profile: Optional[bytes] = None, dpi: Optional[int] = None) -> None:
    try:
        from psd_tools import PSDImage
    except ImportError as exc:
        raise RuntimeError("psd-tools is required for flat_psd exports. Install from requirements.txt.") from exc

    with perf.stage("color_conversion"):
        if image.mode in ("RGBA", "LA"):
            flattened = image.convert("RGBA")
            # Fully opaque artwork is written as plain RGB so Photoshop does not
            # show a spurious "Alpha 1" channel.
            if flattened.getchannel("A").getextrema() == (255, 255):
                flattened = flattened.convert("RGB")
        else:
            flattened = image.convert("RGB")

    with perf.stage("flat_psd_construction_and_write"):
        document = PSDImage.frompil(flattened)
        if icc_profile or dpi:
            from psd_tools.constants import Resource
            from psd_tools.psd.image_resources import ImageResource
            resources = document._record.image_resources
        if icc_profile:
            resources[Resource.ICC_PROFILE] = ImageResource(key=Resource.ICC_PROFILE, data=bytes(icc_profile))
        if dpi:
            fixed = int(round(dpi * 65536))
            resources[Resource.RESOLUTION_INFO] = ImageResource(
                key=Resource.RESOLUTION_INFO, data=struct.pack(">IHHIHH", fixed, 1, 1, fixed, 1, 1))
        if perf.current() is None:
            document.save(str(output_path))
        else:
            with open(output_path, "wb") as handle:
                document.save(perf.TimedWriter(handle))

def _export_flattened_formats(
    psd_path: Optional[Path],
    output_base: Path,
    formats: Iterable[str],
    jpeg_quality: int,
    dpi: int,
    use_source_dpi: bool,
    overwrite: bool,
    source_dpi_hint: Optional[int] = None,
    output_actions: Optional[dict[str, str]] = None,
    cancel_event: Optional[threading.Event] = None,
    source_clip: Optional[Path] = None,
    progress=None,
    use_saved_composite: bool = False,
    jpeg_max_edge: Optional[int] = None,
    jpeg_target_kb: Optional[int] = None,
    rendered: Optional[RenderedClip] = None,
) -> Tuple[List[FormatResult], List[str]]:
    requested = [fmt for fmt in formats if fmt not in {"psd", "psb"}]
    if not requested:
        return [], []

    warnings: List[str] = []
    image = None
    matted_rgb = None
    remaining_matted_formats = sum(fmt in {"jpeg", "pdf"} for fmt in requested)

    def should_skip_existing(output_path, fmt, action):
        if not output_path.exists():
            return False
        if action == "skip":
            return True
        if action == "replace" or overwrite:
            return False
        healthy, reason = inspect_output(output_path, fmt)
        if not healthy:
            message = f"Invalid existing {fmt} output will be regenerated: {reason}"
            if message not in warnings:
                warnings.append(message)
        return healthy

    results: List[FormatResult] = []
    for fmt in requested:
        _check_canceled(cancel_event, results, warnings)
        if fmt in {"jpeg", "pdf"}:
            remaining_matted_formats -= 1
        if fmt == "flat_psd":
            output_path = _flat_psd_output_path(output_base)
        else:
            extension = "jpeg" if fmt == "jpeg" else fmt
            output_path = output_base.with_name(f"{output_base.name}.{extension}")
        action = next((
            selected for selected_path, selected in (output_actions or {}).items()
            if os.path.normcase(os.path.abspath(selected_path)) == os.path.normcase(os.path.abspath(str(output_path)))
        ), None)
        if should_skip_existing(output_path, fmt, action):
            results.append(FormatResult(format=fmt, path=str(output_path), status="skipped"))
            if not remaining_matted_formats:
                matted_rgb = None
            continue

        # Inspect each destination at its existing safe boundary, before rendering.
        # No source/intermediate or validation result is cached across invocations.
        if image is None:
            try:
                if rendered is not None:
                    image, icc_profile, source_dpi = rendered.image, rendered.icc_profile, rendered.dpi
                    viewport_warnings, preview_blob = list(rendered.warnings), rendered.preview_blob
                    viewport_warnings = viewport_warnings + _fidelity_warnings(image, preview_blob)
                elif source_clip is not None:
                    image, icc_profile, source_dpi, viewport_warnings, preview_blob = _render_clip_image(
                        source_clip, cancel_event, progress)
                    viewport_warnings = viewport_warnings + _fidelity_warnings(image, preview_blob)
                else:
                    image, icc_profile, source_dpi, viewport_warnings = _load_flattened_image(
                        psd_path, source_dpi_hint=source_dpi_hint, cancel_event=cancel_event,
                        use_saved_composite=use_saved_composite,
                    )
            except (FlattenExportError, FlattenCanceledError) as exc:
                exc.partial_results = results + exc.partial_results
                exc.warnings = warnings + exc.warnings
                raise
            warnings.extend(viewport_warnings)
            effective_dpi = source_dpi if use_source_dpi and source_dpi else dpi
            if use_source_dpi and not source_dpi:
                warnings.append("Source DPI was not available in the source metadata; falling back to configured DPI.")
            if icc_profile is None and image.mode not in ("RGB", "RGBA"):
                with perf.stage("color_conversion"):
                    image = image.convert("RGB")
            _check_canceled(cancel_event, results, warnings)
            # Rendering can take minutes. Honor a file created or replaced while
            # it ran, just as the original post-render destination check did.
            if should_skip_existing(output_path, fmt, action):
                results.append(FormatResult(format=fmt, path=str(output_path), status="skipped"))
                continue

        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {}
        if icc_profile:
            save_kwargs["icc_profile"] = icc_profile

        temporary_path = output_path.with_name(
            f".{output_path.stem}.{uuid.uuid4().hex}.tmp{output_path.suffix}"
        )
        try:
            if fmt == "png":
                with perf.stage("encoder_png"):
                    perf.save_image(image, temporary_path, format="PNG", dpi=(effective_dpi, effective_dpi), **save_kwargs)
            elif fmt == "tiff":
                perf.call("encoder_tiff", perf.save_image, image,
                    temporary_path,
                    format="TIFF",
                    compression="tiff_deflate",
                    dpi=(effective_dpi, effective_dpi),
                    **save_kwargs,
                )
            elif fmt == "jpeg":
                if matted_rgb is None:
                    matted_rgb = _flatten_to_rgb(image)
                jpeg_kwargs = dict(
                    format="JPEG",
                    quality=jpeg_quality,
                    # Full-resolution color (4:4:4): avoids color bleeding on sharp
                    # colored edges at ~25% larger files.
                    subsampling=0,
                    dpi=(effective_dpi, effective_dpi),
                    **save_kwargs,
                )
                # Email-size options: shrink to a maximum long edge, then fit a file size.
                jpeg_image = _fit_long_edge(matted_rgb, jpeg_max_edge)
                if jpeg_target_kb:
                    with perf.stage("encoder_jpeg"):
                        data, used_quality, fits = _encode_jpeg_for_target(
                            jpeg_image, jpeg_quality, jpeg_target_kb, jpeg_kwargs)
                        temporary_path.write_bytes(data)
                    if not fits:
                        warnings.append(
                            f"JPEG could not reach {jpeg_target_kb} KB; the smallest version "
                            f"(quality {used_quality}) is {len(data) // 1024} KB. Set a smaller maximum long edge.")
                    elif used_quality < jpeg_quality:
                        warnings.append(
                            f"JPEG quality lowered from {jpeg_quality} to {used_quality} to fit {jpeg_target_kb} KB.")
                else:
                    try:
                        perf.call("encoder_jpeg", perf.save_image, jpeg_image, temporary_path,
                                  optimize=True, **jpeg_kwargs)
                    except OSError as jpeg_exc:
                        # Pillow's optimized encoder buffers the whole file in one
                        # pixel-sized block; extremely detailed artwork can exceed it.
                        # Re-encode without Huffman optimization (same pixels/quality).
                        if "broken data stream" not in str(jpeg_exc):
                            raise
                        temporary_path.unlink(missing_ok=True)
                        perf.call("encoder_jpeg", perf.save_image, jpeg_image, temporary_path,
                                  optimize=False, **jpeg_kwargs)
                jpeg_image = None
            elif fmt == "pdf":
                if matted_rgb is None:
                    matted_rgb = _flatten_to_rgb(image)
                with perf.stage("encoder_pdf"):
                    perf.save_image(matted_rgb, temporary_path, format="PDF", resolution=effective_dpi)
            elif fmt == "flat_psd":
                _save_flat_psd(image, temporary_path, icc_profile=icc_profile, dpi=effective_dpi)
            else:
                raise ValueError(f"Unsupported flattened format '{fmt}'")
            _check_canceled(cancel_event, results, warnings)
            # Encoding can also take time; protect a destination that appeared
            # after the post-render check, unless replacement was authorized.
            if should_skip_existing(output_path, fmt, action):
                with perf.stage("temporary_output_cleanup", "cleanup"):
                    unlink_when_unlocked(temporary_path, cancel_event=cancel_event)
                results.append(FormatResult(format=fmt, path=str(output_path), status="skipped"))
                continue
            _check_canceled(cancel_event, results, warnings)
            with perf.stage("atomic_commit"):
                replace_when_unlocked(temporary_path, output_path, cancel_event=cancel_event)
            if perf.current() is not None:
                perf.current().committed()
        except Exception as exc:
            cleanup_error = None
            try:
                with perf.stage("temporary_output_cleanup", "cleanup"):
                    unlink_when_unlocked(temporary_path, cancel_event=cancel_event)
                if temporary_path.exists():
                    cleanup_error = f"Temporary {fmt} file remains after cleanup: {temporary_path}"
                    warnings.append(cleanup_error)
            except (OSError, ConversionCanceledError) as cleanup_exc:
                cleanup_error = f"Temporary {fmt} file could not be removed: {temporary_path} ({cleanup_exc})"
                warnings.append(cleanup_error)
            if isinstance(exc, ConversionCanceledError) or (cancel_event is not None and cancel_event.is_set()):
                raise FlattenCanceledError(results, warnings) from exc
            failure = FlattenExportError(
                str(exc), results, warnings, failed_format=fmt, failed_path=str(output_path),
                cleanup_error=cleanup_error, failed_stage="image_encode_or_output_write",
            )
            failure.diagnostic_context = {"dimensions": list(getattr(image, "size", ())),
                                          "mode": getattr(image, "mode", None)}
            raise failure from exc

        results.append(FormatResult(format=fmt, path=str(output_path), status="written"))
        # Retain one matte only until the last compatible encoder has finished.
        if not remaining_matted_formats:
            matted_rgb = None

    return results, warnings


def export_flattened_formats(
    psd_path: Optional[Path],
    output_base: Path,
    formats: Iterable[str],
    jpeg_quality: int,
    dpi: int,
    use_source_dpi: bool,
    overwrite: bool,
    source_dpi_hint: Optional[int] = None,
    output_actions: Optional[dict[str, str]] = None,
    cancel_event: Optional[threading.Event] = None,
    source_clip: Optional[Path] = None,
    progress=None,
    use_saved_composite: bool = False,
    jpeg_max_edge: Optional[int] = None,
    jpeg_target_kb: Optional[int] = None,
    rendered: Optional[RenderedClip] = None,
) -> Tuple[List[FormatResult], List[str]]:
    """Render and export flattened formats with process-wide memory protection.

    With ``source_clip`` the image is composited directly from the .clip file;
    otherwise ``psd_path`` is read with psd-tools: its saved merged image when
    ``use_saved_composite`` (PSD inputs), else recomposited (legacy path).
    ``rendered`` reuses a render already made for the layered PSD.
    """
    _check_canceled(cancel_event)
    with perf.stage("flatten_lock_wait", "waiting"):
        while not _FLATTEN_EXPORT_LOCK.acquire(timeout=0.1):
            _check_canceled(cancel_event)
    try:
        _check_canceled(cancel_event)
        return _export_flattened_formats(
            psd_path=psd_path,
            output_base=output_base,
            formats=formats,
            jpeg_quality=jpeg_quality,
            dpi=dpi,
            use_source_dpi=use_source_dpi,
            overwrite=overwrite,
            source_dpi_hint=source_dpi_hint,
            output_actions=output_actions,
            cancel_event=cancel_event,
            source_clip=source_clip,
            progress=progress,
            use_saved_composite=use_saved_composite,
            jpeg_max_edge=jpeg_max_edge,
            jpeg_target_kb=jpeg_target_kb,
            rendered=rendered,
        )
    finally:
        _FLATTEN_EXPORT_LOCK.release()
