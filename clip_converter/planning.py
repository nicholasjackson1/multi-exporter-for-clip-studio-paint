from __future__ import annotations

import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .diagnostics import _memory_info
from .discovery import is_photoshop_input, output_roots, tasks_for_request


def planned_formats(task, formats: List[str]) -> List[str]:
    """Formats that will actually be written for this input (no layered PSD/PSB from a PSD)."""
    if is_photoshop_input(task.input_file):
        return [fmt for fmt in formats if fmt not in {"psd", "psb"}]
    return list(formats)
from .models import ConversionRequest
from .output_validation import inspect_output

LARGE_CLIP_THRESHOLD_BYTES = 160 * 1024 * 1024

# Measured 2026-10-17 on a 200 MB .clip: the layered PSD subprocess peaked near 1.7 GB
# of private memory and the 8-thread render near 2.2 GB, plus the JPEG matte (about
# 9x and 11x the file size). The estimates add about 40% on top, and only three
# quarters of the free memory is budgeted, so expected use is about half of it.
# Each layered conversion also keeps its file's rendered RGBA image (merged image and
# baked layers; about 1.3x the file size) until its flattened formats are written.
LAYERED_PEAK_PER_INPUT_BYTE = 14
RENDER_PEAK_PER_INPUT_BYTE = 18
MEMORY_BUDGET_FRACTION = 0.75


def available_memory_bytes() -> Optional[int]:
    return _memory_info().get("available_bytes")


def memory_limited_workers(requested_workers: int, largest_input_bytes: int,
                           available_bytes: Optional[int]) -> int:
    """Workers whose layered conversions fit in free memory beside one render.

    Flattened rendering runs one file at a time per process (flatten lock), so the
    budget holds one render plus one layered conversion per worker. Unknown free
    memory keeps the earlier one-worker behavior.
    """
    if requested_workers <= 1:
        return max(1, requested_workers)
    if not available_bytes or largest_input_bytes <= 0:
        return 1
    budget = available_bytes * MEMORY_BUDGET_FRACTION - largest_input_bytes * RENDER_PEAK_PER_INPUT_BYTE
    per_worker = largest_input_bytes * LAYERED_PEAK_PER_INPUT_BYTE
    return max(1, min(requested_workers, int(budget // per_worker)))


def _nearest_existing_directory(path: Path) -> Path:
    candidate = path if path.is_dir() else path.parent
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def build_preflight(request: ConversionRequest, active_output_roots: Optional[List[str]] = None) -> Dict[str, Any]:
    req = request.validated()
    tasks, source_root = tasks_for_request(req)
    planned_paths: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    files: List[Dict[str, Any]] = []
    total_input_bytes = 0
    largest_input_bytes = 0
    for task in tasks:
        source = Path(task.input_path)
        try:
            size = source.stat().st_size
        except OSError:
            size = 0
        total_input_bytes += size
        largest_input_bytes = max(largest_input_bytes, size)
        outputs = []
        writable = planned_formats(task, req.formats)
        for fmt in req.formats:
            if fmt not in writable:
                outputs.append({"format": fmt, "path": "", "exists": False, "healthy": None,
                                "health_reason": None, "action": "not_applicable"})
                continue
            target = task.output_path_for(fmt)
            key = os.path.normcase(os.path.abspath(str(target)))
            planned_paths[key].append({"input_path": str(source), "format": fmt, "path": str(target)})
            exists = target.exists()
            healthy, health_reason = inspect_output(target, fmt) if exists else (False, None)
            state = "will_overwrite" if exists and req.overwrite else (
                "will_skip" if exists and healthy and not req.overwrite else "will_write"
            )
            outputs.append({
                "format": fmt,
                "path": str(target),
                "exists": exists,
                "healthy": healthy if exists else None,
                "health_reason": health_reason,
                "action": state,
            })
        files.append({
            "input_path": str(source),
            "input_bytes": size,
            "output_base_path": task.output_base_path,
            "outputs": outputs,
        })

    collisions = [paths for paths in planned_paths.values() if len(paths) > 1]
    roots = [root.resolve() for root in output_roots(req)]
    output_root = roots[0]
    free_bytes = None
    disk_error = None
    # One check per drive; the one with the least free space is reported.
    for root in {os.path.normcase(root.anchor): root for root in reversed(roots)}.values():
        folder = _nearest_existing_directory(root)
        try:
            free = shutil.disk_usage(folder).free
        except OSError as exc:
            disk_error = str(exc)
            if free_bytes is None:
                disk_root = folder
            continue
        if free_bytes is None or free < free_bytes:
            free_bytes, disk_root = free, folder
    # .clip sizes do not predict compression or artwork expansion; this is a visible, conservative planning signal only.
    estimated_bytes = sum(
        entry["input_bytes"] * (1 + 0.5 * max(0, len(req.formats) - 1))
        for entry in files
    )
    requested_workers = min(max(1, req.workers), max(1, len(tasks)))
    effective_workers = requested_workers
    if (largest_input_bytes >= LARGE_CLIP_THRESHOLD_BYTES and requested_workers > 1
            and not req.allow_large_file_parallelism):
        effective_workers = memory_limited_workers(requested_workers, largest_input_bytes, available_memory_bytes())
    large_file_safeguard = effective_workers < requested_workers
    return {
        "files": files,
        "file_count": len(files),
        "formats": list(req.formats),
        "output_path": str(output_root),
        "output_roots": [str(root) for root in roots],
        "source_root": str(source_root),
        "total_input_bytes": total_input_bytes,
        "largest_input_bytes": largest_input_bytes,
        "large_clip_threshold_bytes": LARGE_CLIP_THRESHOLD_BYTES,
        "estimated_output_bytes": int(estimated_bytes),
        "estimate_note": "Rough estimate based on source sizes; actual export size varies with artwork and compression.",
        "requested_workers": requested_workers,
        "effective_workers": effective_workers,
        "large_file_safeguard_enabled": large_file_safeguard,
        "allow_large_file_parallelism": bool(req.allow_large_file_parallelism),
        "memory_note": ("With large files, workers are limited so their estimated peak memory fits in three quarters "
                        "of the free memory. .clip file size only roughly predicts conversion peak memory."),
        "free_bytes": free_bytes,
        "disk_check_path": str(disk_root),
        "disk_error": disk_error,
        "collisions": collisions,
        "has_collisions": bool(collisions),
        "overwrite": req.overwrite,
        "output_root_busy": any(_paths_overlap(str(root), active) for root in roots for active in (active_output_roots or [])),
    }


def _format_bytes(value: Optional[int]) -> str:
    amount = float(value or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if amount < 1024:
            return f"{amount:.0f} {unit}" if unit == "B" else f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TB"


def preflight_readiness(result: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize what preflight already found as status + issues (no new rules).

    error   -> the job cannot start (status "blocked")
    warning -> it can start, but something deserves a look ("warnings")
    info    -> context only; does not change the status
    """
    issues: List[Dict[str, str]] = []
    if result.get("output_root_busy"):
        issues.append({"level": "error", "message": "Another job is using this output folder or an overlapping folder."})
    if result.get("has_collisions"):
        issues.append({"level": "error", "message": (
            f"{len(result.get('collisions') or [])} output path collision(s). "
            "Change the input selection or enable Mirror tree before starting.")})
    if result.get("estimated_space_sufficient") is False:
        issues.append({"level": "warning", "message": (
            "Available free space is below the rough estimate. Output size varies with artwork and compression.")})
    if result.get("disk_error"):
        issues.append({"level": "warning", "message": f"Free space could not be checked: {result['disk_error']}"})
    if result.get("large_file_safeguard_enabled"):
        issues.append({"level": "info", "message": (
            f"Large-file safeguard reduced workers to {result.get('effective_workers')} because the largest input is "
            f"{_format_bytes(result.get('largest_input_bytes'))} and free memory is limited.")})
    elif (result.get("allow_large_file_parallelism")
          and int(result.get("largest_input_bytes") or 0) >= int(result.get("large_clip_threshold_bytes") or 0)
          and int(result.get("requested_workers") or 0) > 1):
        issues.append({"level": "warning", "message": (
            f"Large-file parallelism is enabled for a {_format_bytes(result.get('largest_input_bytes'))} input. "
            "Available RAM is informational; peak conversion use depends on artwork structure.")})
    outputs = [output for entry in result.get("files") or [] for output in entry.get("outputs") or []]
    replacing = sum(1 for output in outputs if output.get("action") == "will_overwrite")
    existing = sum(1 for output in outputs if output.get("exists") and output.get("action") != "will_overwrite")
    unreadable = sum(1 for output in outputs if output.get("exists") and output.get("healthy") is False)
    if replacing:
        issues.append({"level": "warning", "message": f"Overwrite is on: {replacing} existing output(s) will be replaced."})
    if existing:
        issues.append({"level": "warning", "message": (
            f"{existing} output(s) already exist. Choose Keep or Replace for each one below.")})
    if unreadable:
        issues.append({"level": "warning", "message": (
            f"{unreadable} existing output(s) look unreadable and will be regenerated unless kept.")})
    if any(issue["level"] == "error" for issue in issues):
        status = "blocked"
    elif any(issue["level"] == "warning" for issue in issues):
        status = "warnings"
    else:
        status = "ready"
    return {"status": status, "issues": issues}


def find_output_collisions(request: ConversionRequest) -> List[List[Dict[str, str]]]:
    req = request.validated()
    tasks, _ = tasks_for_request(req)
    owners: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for task in tasks:
        for fmt in planned_formats(task, req.formats):
            target = task.output_path_for(fmt)
            owners[os.path.normcase(os.path.abspath(str(target)))].append({
                "input_path": task.input_path, "format": fmt, "path": str(target),
            })
    return [group for group in owners.values() if len(group) > 1]


def validate_output_actions(request: ConversionRequest) -> None:
    """Reject per-output choices that do not match a destination in this request."""
    req = request.validated()
    if not req.output_actions:
        return
    tasks, _ = tasks_for_request(req)
    planned = {
        os.path.normcase(os.path.abspath(str(task.output_path_for(fmt))))
        for task in tasks for fmt in planned_formats(task, req.formats)
    }
    for selected_path in req.output_actions:
        key = os.path.normcase(os.path.abspath(selected_path))
        if key not in planned:
            raise ValueError(f"Output decision refers to a path not planned by this job: {selected_path}")


def _paths_overlap(left: str, right: str) -> bool:
    try:
        common = os.path.commonpath([os.path.normcase(os.path.abspath(left)), os.path.normcase(os.path.abspath(right))])
    except ValueError:
        return False
    return common in {
        os.path.normcase(os.path.abspath(left)),
        os.path.normcase(os.path.abspath(right)),
    }
