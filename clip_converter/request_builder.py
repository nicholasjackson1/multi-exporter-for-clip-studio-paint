from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .discovery import output_roots
from .models import ConversionPreset, ConversionRequest, normalize_formats
from .preset_store import PresetStore


# Set once at web-server startup from Settings ("Default workers").
DEFAULT_WORKERS_OVERRIDE: Optional[int] = None


def automatic_worker_count() -> int:
    cpu = os.cpu_count() or 1
    return max(1, min(cpu, 8))


def default_worker_count() -> int:
    if DEFAULT_WORKERS_OVERRIDE is not None:
        return DEFAULT_WORKERS_OVERRIDE
    return automatic_worker_count()


def parse_formats_value(value: Optional[object]) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, list):
        formats = [str(item).strip().lower() for item in value if str(item).strip()]
    else:
        formats = [part.strip().lower() for part in str(value).split(",") if part.strip()]
    if not formats:
        return None
    return normalize_formats(formats)


def _overlay_preset(base: ConversionPreset, overrides: Dict[str, object]) -> ConversionPreset:
    data = asdict(base)
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in data:
            continue
        data[key] = value
    return ConversionPreset(**data).normalized()


def build_request(
    *,
    input_path: str,
    input_paths: Optional[List[str]] = None,
    output_path: str,
    preset_name: Optional[str],
    preset_store: PresetStore,
    overrides: Dict[str, object],
    default_log_dir: Path,
    exports_in_source: bool = False,
) -> ConversionRequest:
    preset = preset_store.get_preset(preset_name)
    effective = _overlay_preset(preset, overrides)
    workers = effective.workers if effective.workers is not None else default_worker_count()

    log_dir = overrides.get("log_dir")
    if isinstance(log_dir, str) and log_dir.strip():
        final_log_dir = log_dir.strip()
    else:
        final_log_dir = str(default_log_dir)

    request = ConversionRequest(
        input_path=str(input_path),
        input_paths=[str(path) for path in input_paths] if input_paths else None,
        output_path=str(output_path),
        formats=effective.formats,
        workers=int(workers),
        jpeg_quality=int(effective.jpeg_quality),
        dpi=int(effective.dpi),
        use_source_dpi=bool(effective.use_source_dpi),
        overwrite=bool(effective.overwrite),
        blank_psd_preview=bool(effective.blank_psd_preview),
        layered_psd=bool(effective.layered_psd),
        continue_on_error=bool(effective.continue_on_error),
        allow_large_file_parallelism=bool(effective.allow_large_file_parallelism),
        recursive=bool(effective.recursive),
        mirror_tree=bool(effective.mirror_tree),
        log_dir=final_log_dir,
        preset_name=preset_name,
        jpeg_max_edge=effective.jpeg_max_edge,
        jpeg_target_kb=effective.jpeg_target_kb,
        exports_in_source=exports_in_source,
    )
    if exports_in_source:
        request.output_path = str(output_roots(request)[0])
    return request.validated()
