"""Lightweight look at the selected source paths for the Source chip.

Only stats paths and lists folders (no file contents are read), stops at a
count cap and a time budget so slow network drives never hold a request.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List

from .discovery import INPUT_FILE_EXTENSIONS, PHOTOSHOP_INPUT_EXTENSIONS, _export_stem

INSPECT_COUNT_CAP = 1000
INSPECT_TIME_BUDGET_SEC = 2.5
MAX_INSPECT_PATHS = 1000


def _scan_folder(root: Path, recursive: bool, cap: int, deadline: float) -> Dict[str, Any]:
    count = 0
    total_bytes = 0
    by_type: Dict[str, int] = {}
    capped = False
    timed_out = False
    clip_stems = set()
    photoshop: Dict[str, list] = {}  # export stem -> [(suffix, size)], matched against .clip names below
    stack = [root]
    while stack and not capped and not timed_out:
        folder = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if recursive:
                                stack.append(Path(entry.path))
                            continue
                        suffix = os.path.splitext(entry.name)[1].lower()
                        if suffix not in INPUT_FILE_EXTENSIONS or not entry.is_file():
                            continue
                        size = entry.stat().st_size
                    except OSError:
                        continue
                    count += 1
                    total_bytes += size
                    by_type[suffix] = by_type.get(suffix, 0) + 1
                    if suffix == ".clip":
                        clip_stems.add(os.path.splitext(entry.name)[0].casefold())
                    elif suffix in PHOTOSHOP_INPUT_EXTENSIONS:
                        photoshop.setdefault(_export_stem(Path(entry.name)), []).append((suffix, size))
                    if count >= cap:
                        capped = True
                        break
        except OSError:
            continue
    # Same rule as discovery: a PSD named like a .clip is an export, not an input.
    for stem in clip_stems & set(photoshop):
        for suffix, size in photoshop[stem]:
            count -= 1
            total_bytes -= size
            by_type[suffix] -= 1
    by_type = {key: value for key, value in by_type.items() if value}
    return {"count": count, "total_bytes": total_bytes, "by_type": by_type, "capped": capped, "timed_out": timed_out}


def inspect_input(paths: List[str], recursive: bool, cap: int = INSPECT_COUNT_CAP,
                  time_budget_sec: float = INSPECT_TIME_BUDGET_SEC) -> Dict[str, Any]:
    """Describe the selection: kind file / files / folder / none, counts and sizes."""
    cleaned = [str(item).strip() for item in paths if str(item).strip()]
    deadline = time.monotonic() + time_budget_sec
    missing: List[str] = []
    unsupported: List[str] = []
    if not cleaned:
        return {"kind": "none", "count": 0, "total_bytes": 0, "by_type": {}, "capped": False,
                "timed_out": False, "missing": [], "unsupported": []}

    if len(cleaned) == 1:
        target = Path(cleaned[0]).expanduser()
        try:
            if target.is_dir():
                result = _scan_folder(target, recursive, cap, deadline)
                return {"kind": "folder", **result, "missing": [], "unsupported": []}
            if target.is_file():
                suffix = target.suffix.lower()
                supported = suffix in INPUT_FILE_EXTENSIONS
                return {
                    "kind": "file", "count": 1 if supported else 0, "total_bytes": target.stat().st_size,
                    "by_type": {suffix: 1} if supported else {}, "capped": False, "timed_out": False,
                    "missing": [], "unsupported": [] if supported else [str(target)],
                }
        except OSError:
            pass
        return {"kind": "file", "count": 0, "total_bytes": 0, "by_type": {}, "capped": False,
                "timed_out": False, "missing": [str(target)], "unsupported": []}

    count = 0
    total_bytes = 0
    by_type: Dict[str, int] = {}
    timed_out = False
    capped = False
    for raw in cleaned:
        if time.monotonic() > deadline:
            timed_out = True
            break
        target = Path(raw).expanduser()
        try:
            if target.is_dir():
                scan = _scan_folder(target, recursive, max(1, cap - count), deadline)
                count += scan["count"]
                total_bytes += scan["total_bytes"]
                for suffix, number in scan["by_type"].items():
                    by_type[suffix] = by_type.get(suffix, 0) + number
                capped = capped or scan["capped"]
                timed_out = timed_out or scan["timed_out"]
                continue
            if not target.is_file():
                (missing if not target.exists() else unsupported).append(str(target))
                continue
            suffix = target.suffix.lower()
            if suffix not in INPUT_FILE_EXTENSIONS:
                unsupported.append(str(target))
                continue
            total_bytes += target.stat().st_size
        except OSError:
            missing.append(str(target))
            continue
        count += 1
        by_type[suffix] = by_type.get(suffix, 0) + 1
    return {"kind": "files", "count": count, "total_bytes": total_bytes, "by_type": by_type, "capped": capped,
            "timed_out": timed_out, "missing": missing, "unsupported": unsupported}
