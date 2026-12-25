from __future__ import annotations

import importlib.metadata
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _path_check(path_value: str, kind: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if kind == "input":
        exists = path.exists()
        readable = exists and os.access(path, os.R_OK)
        return {"path": str(path), "exists": exists, "readable": readable, "ok": exists and readable}
    probe = path if path.is_dir() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    writable = probe.is_dir() and os.access(probe, os.W_OK)
    return {"path": str(path), "nearest_existing_directory": str(probe), "exists": path.exists(), "writable": writable, "ok": writable}


def _input_path_checks(path_value: str) -> list[Dict[str, Any]]:
    paths = [item.strip() for item in str(path_value).splitlines() if item.strip()]
    return [_path_check(item, "input") for item in paths]


def _memory_info() -> Dict[str, Any]:
    """Report OS-provided memory totals when available, without adding dependencies."""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return {
                    "total_bytes": int(status.ullTotalPhys),
                    "available_bytes": int(status.ullAvailPhys),
                    "source": "Windows GlobalMemoryStatusEx",
                }
        else:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            total_pages = int(os.sysconf("SC_PHYS_PAGES"))
            available_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            return {
                "total_bytes": page_size * total_pages,
                "available_bytes": page_size * available_pages,
                "source": "OS sysconf",
            }
    except (AttributeError, OSError, ValueError, TypeError):
        pass
    return {"total_bytes": None, "available_bytes": None, "source": None}


def collect_diagnostics(input_path: Optional[str] = None, output_path: Optional[str] = None, vendor_script: Optional[Path] = None) -> Dict[str, Any]:
    packages = {}
    for distribution in ("Flask", "Pillow", "psd-tools", "scipy"):
        try:
            packages[distribution] = {"available": True, "version": importlib.metadata.version(distribution)}
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = {"available": False, "version": None}
    vendor = Path(vendor_script) if vendor_script else Path(__file__).resolve().parents[1] / "vendor" / "clip_to_psd" / "clip_to_psd.py"
    checks = {}
    if input_path:
        input_checks = _input_path_checks(input_path)
        checks["input"] = input_checks[0] if len(input_checks) == 1 else {
            "paths": input_checks,
            "ok": bool(input_checks) and all(item["ok"] for item in input_checks),
            "readable": bool(input_checks) and all(item["readable"] for item in input_checks),
        }
    if output_path:
        checks["output"] = _path_check(output_path, "output")
    disk_path = Path(output_path).expanduser() if output_path else Path.home()
    while not disk_path.exists() and disk_path != disk_path.parent:
        disk_path = disk_path.parent
    try:
        disk = shutil.disk_usage(disk_path)
        disk_info = {"path": str(disk_path), "free_bytes": disk.free, "total_bytes": disk.total}
    except OSError as exc:
        disk_info = {"path": str(disk_path), "error": str(exc)}
    converter = {"path": str(vendor), "available": vendor.is_file()}
    return {
        "python_version": os.sys.version.split()[0],
        "packages": packages,
        "converter": converter,
        "paths": checks,
        "disk": disk_info,
        "memory": _memory_info(),
        "checks": _summary_checks(packages, converter, checks, disk_info),
    }


def _summary_checks(packages: Dict[str, Any], converter: Dict[str, Any], paths: Dict[str, Any],
                    disk: Dict[str, Any]) -> list[Dict[str, str]]:
    """One pass/warn/fail line per area, derived from the detailed results above."""
    missing = [name for name, pkg in packages.items() if not pkg["available"]]
    package_check = {
        "id": "packages", "label": "Required packages",
        "status": "fail" if missing else "pass",
        "detail": f"Missing: {', '.join(missing)}" if missing else ", ".join(
            f"{name} {pkg['version']}" for name, pkg in packages.items()),
    }
    converter_check = {
        "id": "converter", "label": "Converter files",
        "status": "pass" if converter["available"] else "fail",
        "detail": converter["path"] if converter["available"] else f"Not found: {converter['path']}",
    }
    if not paths:
        path_check = {"id": "paths", "label": "Selected paths", "status": "warn",
                      "detail": "No input or output path selected yet."}
    else:
        problems = []
        input_info = paths.get("input")
        if input_info:
            for item in input_info.get("paths", [input_info]):
                if not item.get("ok"):
                    problems.append(f"Input not readable: {item.get('path')}")
        output_info = paths.get("output")
        if output_info and not output_info.get("ok"):
            problems.append(f"Output not writable: {output_info.get('path')}")
        missing_side = [side for side in ("input", "output") if side not in paths]
        if problems:
            path_check = {"id": "paths", "label": "Selected paths", "status": "fail", "detail": "; ".join(problems)}
        elif missing_side:
            path_check = {"id": "paths", "label": "Selected paths", "status": "warn",
                          "detail": f"No {' or '.join(missing_side)} path selected yet."}
        else:
            path_check = {"id": "paths", "label": "Selected paths", "status": "pass",
                          "detail": "Input readable; output writable."}
    if disk.get("error"):
        space_check = {"id": "space", "label": "Available space", "status": "warn",
                       "detail": f"Could not check {disk.get('path')}: {disk['error']}"}
    else:
        free_gb = (disk.get("free_bytes") or 0) / 1024 ** 3
        space_check = {"id": "space", "label": "Available space", "status": "pass",
                       "detail": f"{free_gb:.1f} GB free at {disk.get('path')}"}
    return [package_check, converter_check, path_check, space_check]
