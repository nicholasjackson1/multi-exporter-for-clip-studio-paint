from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, render_template_string, request

from clip_converter import job_manager as job_manager_module
from clip_converter import planning as planning_module
from clip_converter import request_builder as request_builder_module
from clip_converter.app_settings import RESTART_FIELDS, AppSettingsStore
from clip_converter.browse_state import BrowseLocationStore, default_browse_state_path
from clip_converter.diagnostics import collect_diagnostics
from clip_converter.discovery import common_source_folder, output_roots
from clip_converter.job_manager import ConversionJobManager, OutputPathCollisionError, OutputRootConflictError, active_output_roots
from clip_converter.models import ConversionRequest
from clip_converter.input_inspect import MAX_INSPECT_PATHS, inspect_input
from clip_converter.planning import build_preflight, preflight_readiness, validate_output_actions
from clip_converter.preset_store import BUILTIN_PRESET_DESCRIPTIONS, BUILTIN_PRESET_NAMES, PresetStore, default_presets
from clip_converter.request_builder import build_request, parse_formats_value
from clip_converter.runtime import data_dir, helper_command
from clip_converter.thumbnails import THUMBNAIL_EXTENSIONS, ThumbnailUnavailable, thumbnail_png

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = data_dir(APP_DIR)
PRESETS_PATH = DATA_DIR / "presets.json"
DEFAULT_LOG_DIR = DATA_DIR / "logs" / "jobs"
BROWSE_STATE_PATH = default_browse_state_path()
RETENTION_SETTINGS_PATH = BROWSE_STATE_PATH.parent / "retention.json"
APP_SETTINGS_PATH = BROWSE_STATE_PATH.parent / "settings.json"
BUILTIN_LOG_DIR = DEFAULT_LOG_DIR
MIB = 1024 * 1024

preset_store = PresetStore(PRESETS_PATH)
manager = ConversionJobManager()
browse_locations = BrowseLocationStore(BROWSE_STATE_PATH)
app_settings = AppSettingsStore(APP_SETTINGS_PATH)
startup_settings_error: Optional[str] = None


def apply_startup_settings() -> None:
    """Apply the Settings that only take effect when the server starts."""
    global DEFAULT_LOG_DIR, startup_settings_error
    settings = app_settings.load()
    threshold = int(settings["large_file_threshold_mb"]) * MIB
    planning_module.LARGE_CLIP_THRESHOLD_BYTES = threshold
    job_manager_module.LARGE_CLIP_THRESHOLD_BYTES = threshold
    request_builder_module.DEFAULT_WORKERS_OVERRIDE = settings["default_workers"]
    startup_settings_error = None
    if settings["log_dir"]:
        try:
            log_dir = Path(settings["log_dir"]).expanduser()
            log_dir.mkdir(parents=True, exist_ok=True)
            DEFAULT_LOG_DIR = log_dir.resolve()
        except OSError as exc:
            startup_settings_error = f"Log folder {settings['log_dir']} could not be used ({exc}); using {DEFAULT_LOG_DIR}."


def _effective_startup_settings() -> Dict[str, Any]:
    return {
        "large_file_threshold_mb": planning_module.LARGE_CLIP_THRESHOLD_BYTES // MIB,
        "default_workers": request_builder_module.DEFAULT_WORKERS_OVERRIDE,
        "log_dir": str(DEFAULT_LOG_DIR),
        "automatic_workers": request_builder_module.automatic_worker_count(),
        "builtin_log_dir": str(BUILTIN_LOG_DIR),
    }


def _app_settings_response(settings: Dict[str, Any]) -> Dict[str, Any]:
    effective = _effective_startup_settings()
    saved_log_dir = settings["log_dir"] or str(BUILTIN_LOG_DIR)
    pending = []
    for name in RESTART_FIELDS:
        if name == "log_dir":
            differs = os.path.normcase(str(Path(saved_log_dir).resolve())) != os.path.normcase(str(Path(effective["log_dir"]).resolve()))
        else:
            differs = settings[name] != effective[name]
        if differs:
            pending.append(name)
    return {"settings": settings, "effective": effective, "restart_pending": pending,
            "startup_error": startup_settings_error, "path": str(APP_SETTINGS_PATH)}


def _to_optional_bool(payload: Dict[str, Any], key: str) -> Optional[bool]:
    if key not in payload:
        return None
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Field '{key}' must be a boolean.")


def _to_optional_int(payload: Dict[str, Any], key: str) -> Optional[int]:
    if key not in payload:
        return None
    value = payload.get(key)
    if value is None or value == "":
        return None
    return int(value)


def _build_request_from_payload(payload: Dict[str, Any]):
    input_path = str(payload.get("input_path", "")).strip()
    input_paths_value = payload.get("input_paths")
    input_paths: Optional[list[str]] = None

    if isinstance(input_paths_value, list):
        cleaned = [str(item).strip() for item in input_paths_value if str(item).strip()]
        if cleaned:
            input_paths = cleaned

    if not input_paths and input_path:
        multiline_paths = [line.strip() for line in input_path.splitlines() if line.strip()]
        if len(multiline_paths) > 1:
            input_paths = multiline_paths
            input_path = multiline_paths[0]

    output_path = str(payload.get("output_path", "")).strip()
    if not input_path:
        raise ValueError("input_path is required.")
    exports_in_source = _to_optional_bool(payload, "exports_in_source") or False
    if not output_path and not exports_in_source:
        raise ValueError("output_path is required.")

    overrides: Dict[str, Any] = {
        "workers": _to_optional_int(payload, "workers"),
        "jpeg_quality": _to_optional_int(payload, "jpeg_quality"),
        "dpi": _to_optional_int(payload, "dpi"),
        "jpeg_max_edge": _to_optional_int(payload, "jpeg_max_edge"),
        "jpeg_target_kb": _to_optional_int(payload, "jpeg_target_kb"),
        "use_source_dpi": _to_optional_bool(payload, "use_source_dpi"),
        "overwrite": _to_optional_bool(payload, "overwrite"),
        "blank_psd_preview": _to_optional_bool(payload, "blank_psd_preview"),
        "layered_psd": _to_optional_bool(payload, "layered_psd"),
        "continue_on_error": _to_optional_bool(payload, "continue_on_error"),
        "allow_large_file_parallelism": _to_optional_bool(payload, "allow_large_file_parallelism"),
        "recursive": _to_optional_bool(payload, "recursive"),
        "mirror_tree": _to_optional_bool(payload, "mirror_tree"),
        "log_dir": payload.get("log_dir"),
    }

    formats = parse_formats_value(payload.get("formats"))
    if formats is not None:
        overrides["formats"] = formats

    preset_name = payload.get("preset")
    if preset_name is not None:
        preset_name = str(preset_name).strip() or None

    built_request = build_request(
        input_path=input_path,
        input_paths=input_paths,
        output_path=output_path,
        preset_name=preset_name,
        preset_store=preset_store,
        overrides=overrides,
        default_log_dir=DEFAULT_LOG_DIR,
        exports_in_source=exports_in_source,
    )
    built_request.output_actions = payload.get("output_actions")
    return built_request.validated()


def _validate_browse_target_kind(target: str, kind: str) -> tuple[str, str]:
    target_value = target.strip().lower()
    kind_value = kind.strip().lower()

    if target_value not in {"input", "output"}:
        raise ValueError("target must be 'input' or 'output'.")
    if target_value == "input" and kind_value not in {"file", "folder"}:
        raise ValueError("input kind must be 'file' or 'folder'.")
    if target_value == "output" and kind_value != "folder":
        raise ValueError("output kind must be 'folder'.")

    return target_value, kind_value


def _browse_path_tk(target_value: str, kind_value: str, initial_dir: Optional[str] = None) -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()

    try:
        initial_option = {"initialdir": initial_dir} if initial_dir else {}
        if target_value == "input" and kind_value == "file":
            path = filedialog.askopenfilename(
                title="Select input file",
                filetypes=[("Clip Studio or Photoshop file", "*.clip *.psd *.psb"), ("All files", "*.*")],
                **initial_option,
            )
        elif target_value == "input" and kind_value == "folder":
            path = filedialog.askdirectory(title="Select input folder", mustexist=True, **initial_option)
        else:
            path = filedialog.askdirectory(title="Select output folder", mustexist=False, **initial_option)
    finally:
        root.destroy()

    return str(path or "")


def _browse_paths_tk_input_files(initial_dir: Optional[str] = None) -> list[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()

    try:
        paths = filedialog.askopenfilenames(
            title="Select input file(s)",
            filetypes=[("Clip Studio or Photoshop file", "*.clip *.psd *.psb"), ("All files", "*.*")],
            **({"initialdir": initial_dir} if initial_dir else {}),
        )
    finally:
        root.destroy()

    return [str(path).strip() for path in paths if str(path).strip()]


def _powershell_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _run_windows_picker(script: str) -> str:
    # Native dialogs need an interactive STA thread. A separate process also
    # avoids creating Tk interpreters on Flask's changing request threads.
    executable = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = script.replace("$result = $dialog.ShowDialog()", "\n".join([
        "$owner = New-Object System.Windows.Forms.Form", "$owner.TopMost = $true",
        "$result = $dialog.ShowDialog($owner)",
    ]))
    script = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n$ErrorActionPreference = 'Stop'\n" + script
    startupinfo = None
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        # The web server is intentionally launched hidden. Its interactive
        # child must explicitly request a visible native dialog.
        startupinfo.wShowWindow = 1  # SW_SHOWNORMAL
    completed = subprocess.run(
        [str(executable), "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", check=False, timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        startupinfo=startupinfo,
    )
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or "").strip() or "Windows dialog command failed.")
    return (completed.stdout or "").strip()


def _browse_path_windows_dialog(
    target_value: str,
    kind_value: str,
    initial_dir: Optional[str] = None,
) -> str:
    if target_value == "input" and kind_value == "file":
        script = "\n".join(
            [
                "Add-Type -AssemblyName System.Windows.Forms",
                "$dialog = New-Object System.Windows.Forms.OpenFileDialog",
                "$dialog.Title = 'Select input file'",
                "$dialog.Filter = 'Clip Studio or Photoshop file (*.clip;*.psd;*.psb)|*.clip;*.psd;*.psb|All files (*.*)|*.*'",
                "$dialog.Multiselect = $false",
                *([f"$dialog.InitialDirectory = {_powershell_literal(initial_dir)}"] if initial_dir else []),
                "$result = $dialog.ShowDialog()",
                "if ($result -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dialog.FileName }",
            ]
        )
    else:
        title = "Select input folder" if target_value == "input" else "Select output folder"
        show_new_folder = "$false" if target_value == "input" else "$true"
        script = "\n".join(
            [
                "Add-Type -AssemblyName System.Windows.Forms",
                "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog",
                f"$dialog.Description = '{title}'",
                f"$dialog.ShowNewFolderButton = {show_new_folder}",
                *([f"$dialog.SelectedPath = {_powershell_literal(initial_dir)}"] if initial_dir else []),
                "$result = $dialog.ShowDialog()",
                "if ($result -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dialog.SelectedPath }",
            ]
        )

    return _run_windows_picker(script)


def _browse_paths_windows_dialog_input_files(initial_dir: Optional[str] = None) -> list[str]:
    script = "\n".join(
        [
            "Add-Type -AssemblyName System.Windows.Forms",
            "$dialog = New-Object System.Windows.Forms.OpenFileDialog",
            "$dialog.Title = 'Select input file(s)'",
            "$dialog.Filter = 'Clip Studio or Photoshop file (*.clip;*.psd;*.psb)|*.clip;*.psd;*.psb|All files (*.*)|*.*'",
            "$dialog.Multiselect = $true",
            *([f"$dialog.InitialDirectory = {_powershell_literal(initial_dir)}"] if initial_dir else []),
            "$result = $dialog.ShowDialog()",
            "if ($result -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileNames | ForEach-Object { Write-Output $_ } }",
        ]
    )
    return [line.strip() for line in _run_windows_picker(script).splitlines() if line.strip()]


def _browse_paths_input_files(initial_dir: Optional[str] = None) -> list[str]:
    if os.name == "nt":
        paths = _browse_in_worker("input", "file", initial_dir, multiple=True)
        return paths if paths is not None else _browse_paths_windows_dialog_input_files(initial_dir=initial_dir)
    try:
        return _browse_paths_tk_input_files(initial_dir=initial_dir)
    except Exception as tk_exc:
        raise RuntimeError(f"Tkinter file dialogs are unavailable: {tk_exc}") from tk_exc


def _browse_path(target: str, kind: str, initial_dir: Optional[str] = None) -> str:
    target_value, kind_value = _validate_browse_target_kind(target, kind)

    if os.name == "nt":
        paths = _browse_in_worker(target_value, kind_value, initial_dir)
        if paths is not None:
            return paths[0] if paths else ""
        return _browse_path_windows_dialog(target_value, kind_value, initial_dir=initial_dir)

    try:
        return _browse_path_tk(target_value, kind_value, initial_dir=initial_dir)
    except Exception as tk_exc:
        raise RuntimeError(f"Tkinter file dialogs are unavailable: {tk_exc}") from tk_exc


def _browse_in_worker(target: str, kind: str, initial_dir: Optional[str], multiple: bool = False) -> Optional[list[str]]:
    options = {"target": target, "kind": kind, "initial_dir": initial_dir, "multiple": multiple}
    try:
        completed = subprocess.run(
            # Bypass Windows venv launchers: timeout must kill the actual GUI
            # process, rather than leave its interpreter child/dialog orphaned.
            helper_command("native_picker", getattr(sys, "_base_executable", sys.executable)) + [json.dumps(options)],
            cwd=str(APP_DIR), capture_output=True, text=True, encoding="utf-8",
            check=False, timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Native picker timed out after five minutes. Existing paths were kept.") from exc
    if completed.returncode:
        raise RuntimeError((completed.stderr or "Native picker process failed.").strip())
    data = json.loads(completed.stdout)
    if data.get("unavailable"):
        return None
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data["paths"]


def _read_events_from_disk(
    job_id: str, offset: int = 0, limit: int = 500, byte_offset: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    job_dir = _safe_job_dir(job_id)
    if job_dir is None:
        return None
    events_path = job_dir / "events.jsonl"
    if not events_path.exists():
        return None

    events = []
    if byte_offset is not None:
        start_byte = max(0, int(byte_offset))
        next_byte = start_byte
        with events_path.open("rb") as handle:
            handle.seek(start_byte)
            while len(events) < max(1, int(limit)):
                line_start = handle.tell()
                raw = handle.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    next_byte = line_start
                    break
                next_byte = handle.tell()
                try:
                    events.append(json.loads(raw.decode("utf-8")))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
        return {"events": events, "next_offset": max(0, int(offset)) + len(events), "next_byte_offset": next_byte}

    with events_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()

    start = max(0, int(offset))
    stop = start + max(1, int(limit))
    for line in lines[start:stop]:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            events.append(json.loads(stripped))
        except json.JSONDecodeError:
            continue

    return {"events": events, "next_offset": min(stop, len(lines)), "next_byte_offset": None, "total": len(lines)}


def _summary_from_events(job_id: str, events: list[Dict[str, Any]], infer_interrupted: bool = True) -> Dict[str, Any]:
    status = "unknown"
    started_at = None
    finished_at = None
    request_payload = None
    completed_files = 0
    failed_files = 0
    skipped_files = 0
    canceled_files = 0
    warning_count = 0
    error_count = 0
    file_started_count = 0
    hinted_total_files = 0

    for event in events:
        event_type = event.get("type")
        payload = event.get("payload", {}) or {}
        timestamp = event.get("timestamp")

        if event_type == "job_started":
            started_at = started_at or timestamp
            request_payload = payload.get("request") or request_payload
            status = "running"
        elif event_type == "heartbeat":
            heartbeat_status = payload.get("status")
            if isinstance(heartbeat_status, str) and heartbeat_status.strip():
                status = heartbeat_status.strip()
            try:
                hinted_total_files = max(hinted_total_files, int(payload.get("total_files", 0)))
            except (TypeError, ValueError):
                pass
            if payload.get("final"):
                finished_at = finished_at or timestamp
        elif event_type == "file_started":
            file_started_count += 1
        elif event_type == "file_completed":
            completed_files += 1
        elif event_type == "file_failed":
            failed_files += 1
            error_count += 1
        elif event_type == "file_skipped":
            skipped_files += 1
        elif event_type == "file_canceled":
            canceled_files += 1
        elif event_type == "warning":
            warning_count += 1
        elif event_type == "job_failed":
            status = "failed"
            finished_at = timestamp
        elif event_type == "job_canceled":
            status = "canceled"
            finished_at = timestamp
        elif event_type == "job_completed":
            status = payload.get("status") or "completed"
            finished_at = timestamp

    done_total = completed_files + failed_files + skipped_files + canceled_files
    total_files = max(done_total, file_started_count, hinted_total_files)

    if infer_interrupted and status == "running" and finished_at is None:
        status = "interrupted"

    return {
        "job_id": job_id,
        "status": status,
        "created_at": started_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_files": total_files,
        "completed_files": completed_files,
        "failed_files": failed_files,
        "skipped_files": skipped_files,
        "canceled_files": canceled_files,
        "warning_count": warning_count,
        "error_count": error_count,
        "request": request_payload,
        "summary_path": str(DEFAULT_LOG_DIR / job_id / "summary.json"),
        "events_path": str(DEFAULT_LOG_DIR / job_id / "events.jsonl"),
    }


def _read_summary_from_disk(job_id: str) -> Optional[Dict[str, Any]]:
    job_dir = _safe_job_dir(job_id)
    if job_dir is None:
        return None
    summary_path = job_dir / "summary.json"
    if summary_path.exists():
        try:
            raw = json.loads(summary_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            raw = None
        if isinstance(raw, dict):
            if raw.get("status") in {"queued", "running", "canceling"}:
                raw["status"] = "interrupted"
                recovered = _read_terminal_file_events(job_id)
                if recovered:
                    raw["completed_files"] = sum(item.get("status") == "completed" for item in recovered)
                    raw["failed_files"] = sum(item.get("status") == "failed" for item in recovered)
                    raw["skipped_files"] = sum(item.get("status") == "skipped" for item in recovered)
                    raw["canceled_files"] = sum(item.get("status") == "canceled" for item in recovered)
            return raw

    events = _read_events_from_disk(job_id, offset=0, limit=1_000_000)
    if not events:
        return None
    return _summary_from_events(job_id, events.get("events", []))


def _safe_job_dir(job_id: str) -> Optional[Path]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(job_id or "")):
        return None
    root = Path(DEFAULT_LOG_DIR).resolve()
    candidate = (root / job_id).resolve()
    return candidate if candidate.parent == root else None


def _read_terminal_file_events(job_id: str) -> list[Dict[str, Any]]:
    terminal = {"file_completed", "file_failed", "file_skipped", "file_canceled"}
    results = []
    job_dir = _safe_job_dir(job_id)
    events_path = job_dir / "events.jsonl" if job_dir else None
    if events_path and events_path.is_file():
        with events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") in terminal and isinstance(event.get("payload"), dict):
                    results.append(event["payload"])
    return results


def _terminal_file_results(job_id: str) -> list[Dict[str, Any]]:
    results = _read_terminal_file_events(job_id)
    if not results:
        summary = _read_summary_from_disk(job_id)
        checkpoint_results = summary.get("results") if isinstance(summary, dict) else None
        if isinstance(checkpoint_results, list):
            results = [item for item in checkpoint_results if isinstance(item, dict)]
    return results


def _history_rows() -> list[Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for summary in manager.list_jobs():
        payload = summary.to_dict()
        results = _terminal_file_results(summary.job_id)
        payload["failed_inputs"] = [item.get("input_path") for item in results if item.get("status") == "failed"]
        rows[summary.job_id] = payload
    root = Path(DEFAULT_LOG_DIR)
    if root.is_dir():
        for child in root.iterdir():
            if not child.is_dir() or child.name in rows:
                continue
            summary = _read_summary_from_disk(child.name)
            if not summary:
                continue
            results = _terminal_file_results(child.name)
            summary["failed_inputs"] = [item.get("input_path") for item in results if item.get("status") == "failed"]
            rows[child.name] = summary
    return sorted(rows.values(), key=lambda item: str(item.get("created_at") or ""), reverse=True)


def _retention_days() -> int:
    try:
        data = json.loads(RETENTION_SETTINGS_PATH.read_text(encoding="utf-8"))
        days = int(data.get("retention_days", 180))
        return min(3650, max(1, days))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return 180


def _save_retention_days(days: int) -> None:
    RETENTION_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = RETENTION_SETTINGS_PATH.with_name(f".{RETENTION_SETTINGS_PATH.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    tmp.write_text(json.dumps({"retention_days": days}, indent=2), encoding="utf-8")
    os.replace(tmp, RETENTION_SETTINGS_PATH)


def _retention_preview(days: int) -> list[Dict[str, Any]]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    active = {summary.job_id for summary in manager.list_jobs() if summary.status in {"queued", "running", "canceling"}}
    eligible = []
    for summary in _history_rows():
        job_id = str(summary.get("job_id", ""))
        if job_id in active or summary.get("status") in {"queued", "running", "canceling"}:
            continue
        finished_raw = summary.get("finished_at") or summary.get("started_at") or summary.get("created_at")
        try:
            finished = datetime.fromisoformat(str(finished_raw).replace("Z", "+00:00"))
            if finished.tzinfo is None:
                finished = finished.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        if finished >= cutoff:
            continue
        job_dir = _safe_job_dir(job_id)
        if not job_dir or not job_dir.is_dir():
            continue
        size = sum(path.stat().st_size for path in job_dir.rglob("*") if path.is_file())
        eligible.append({"job_id": job_id, "status": summary.get("status"), "finished_at": finished.isoformat(), "bytes": size})
    return eligible


# Inputs listed by a recent preflight may be previewed without a job id.
_reviewed_inputs: "OrderedDict[str, None]" = OrderedDict()
_reviewed_inputs_lock = threading.Lock()
REVIEWED_INPUT_LIMIT = 5000


def _path_key(path: Path) -> str:
    return os.path.normcase(str(path))


def _remember_reviewed_inputs(paths) -> None:
    with _reviewed_inputs_lock:
        for value in paths:
            key = _path_key(Path(str(value)).resolve(strict=False))
            _reviewed_inputs[key] = None
            _reviewed_inputs.move_to_end(key)
        while len(_reviewed_inputs) > REVIEWED_INPUT_LIMIT:
            _reviewed_inputs.popitem(last=False)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _job_output_roots(original: Dict[str, Any]) -> list[Path]:
    """Folders a recorded job writes into."""
    if not original.get("output_path"):
        return []
    recorded = [Path(str(original["output_path"]))]
    if original.get("exports_in_source") is True:
        try:
            recorded += output_roots(ConversionRequest(**original))
        except (TypeError, OSError, ValueError):
            pass  # an unreadable old entry still allows its recorded folder
    return [root.expanduser().resolve(strict=False) for root in recorded]


def _retry_source_folders(original: Dict[str, Any]) -> Optional[list[str]]:
    """Folders that keep retried files on the output paths of the original job."""
    if original.get("source_folders"):
        return original["source_folders"]
    entries = original.get("input_paths")
    if not entries:
        return [original["input_path"]] if Path(original["input_path"]).is_dir() else None
    if original.get("exports_in_source"):
        return [entry for entry in entries if Path(entry).is_dir()] or None
    common = common_source_folder([Path(entry) for entry in entries])
    return [str(common)] if common else None


def _thumbnail_allowed(path: Path, job_id: Optional[str]) -> bool:
    """Only files this app was asked about: reviewed inputs, or a job's inputs/outputs."""
    with _reviewed_inputs_lock:
        if _path_key(path) in _reviewed_inputs:
            return True
    if not job_id:
        return False
    summary = _read_summary_from_disk(job_id)
    if summary is None:
        live = manager.get_job(job_id)
        summary = live.summary.to_dict() if live else None
    original = (summary or {}).get("request") or {}
    roots: list[Any] = _job_output_roots(original)
    if not original.get("input_paths"):
        roots.append(original.get("input_path"))
    for root in roots:
        if root and _within(path, Path(str(root)).expanduser().resolve(strict=False)):
            return True
    explicit = {_path_key(Path(str(item)).resolve(strict=False)) for item in original.get("input_paths") or []}
    return _path_key(path) in explicit


LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})


def create_app(allowed_hosts: Iterable[str] = ()) -> Flask:
    """The dashboard and its API. ``allowed_hosts`` adds names to the local ones."""
    app = Flask(__name__)
    hostnames = LOCAL_HOSTNAMES | {str(host).lower() for host in allowed_hosts}

    @app.before_request
    def reject_other_sites() -> Optional[tuple]:
        # Any website open in the browser can send requests to a local port. Only
        # serve this address (stops DNS rebinding) and this app's own pages.
        try:
            hostname = urlsplit(f"//{request.host}").hostname
        except ValueError:
            hostname = None
        if hostname not in hostnames:
            return jsonify({"error": "This app only answers on its local address."}), 403
        origin = request.headers.get("Origin")
        if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
            return jsonify({"error": "Requests from other sites are not allowed."}), 403
        return None

    @app.get("/")
    def index() -> str:
        return render_template_string(INDEX_HTML)

    @app.get("/api/health")
    def health() -> Response:
        return jsonify({"ok": True, "service": "clip-converter"})

    @app.get("/api/diagnostics")
    def diagnostics() -> Response:
        input_path = request.args.get("input_path")
        output_path = request.args.get("output_path")
        vendor = getattr(manager.runner, "vendor_script", None)
        return jsonify(collect_diagnostics(input_path, output_path, vendor))

    @app.get("/api/settings")
    def get_settings() -> Response:
        return jsonify({"retention_days": _retention_days()})

    @app.put("/api/settings")
    def put_settings() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            days = int(payload.get("retention_days", _retention_days()))
            if not 1 <= days <= 3650:
                raise ValueError("retention_days must be between 1 and 3650.")
            _save_retention_days(days)
        except (TypeError, ValueError, OSError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"retention_days": days})

    @app.get("/api/app-settings")
    def get_app_settings() -> Response:
        return jsonify(_app_settings_response(app_settings.load()))

    @app.put("/api/app-settings")
    def put_app_settings() -> Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Body must be a JSON object."}), 400
        preset = payload.get("default_preset")
        if isinstance(preset, str) and preset.strip() and preset.strip() not in preset_store.load_raw():
            return jsonify({"error": f"Preset '{preset.strip()}' does not exist."}), 400
        try:
            saved = app_settings.save({**app_settings.load(), **payload})
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except OSError as exc:
            return jsonify({"error": f"Settings could not be saved: {exc}"}), 500
        return jsonify(_app_settings_response(saved))

    @app.get("/api/presets")
    def get_presets() -> Response:
        return jsonify({"presets": preset_store.load_raw(), "built_in_names": sorted(BUILTIN_PRESET_NAMES)})

    @app.post("/api/presets")
    def create_preset() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            presets = preset_store.create_custom(
                payload.get("name"), payload.get("settings"), payload.get("description", "")
            )
        except ValueError as exc:
            message = str(exc)
            status = 409 if "already exists" in message else 400
            return jsonify({"error": message}), status
        return jsonify({"ok": True, "presets": presets, "built_in_names": sorted(BUILTIN_PRESET_NAMES)}), 201

    @app.put("/api/presets/<path:preset_name>")
    def update_preset(preset_name: str) -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            presets = preset_store.update_custom(
                preset_name,
                payload.get("name", preset_name),
                payload.get("settings"),
                payload.get("description", ""),
            )
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            message = str(exc)
            status = 409 if "already exists" in message else 400
            return jsonify({"error": message}), status
        return jsonify({"ok": True, "presets": presets, "built_in_names": sorted(BUILTIN_PRESET_NAMES)})

    @app.delete("/api/presets/<path:preset_name>")
    def delete_preset(preset_name: str) -> Response:
        try:
            presets = preset_store.delete_custom(preset_name)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "presets": presets, "built_in_names": sorted(BUILTIN_PRESET_NAMES)})

    @app.put("/api/presets")
    def put_presets() -> Response:
        payload = request.get_json(force=True, silent=False)
        if not isinstance(payload, dict):
            return jsonify({"error": "Body must be an object keyed by preset name."}), 400
        try:
            defaults = default_presets()
            for name in BUILTIN_PRESET_NAMES:
                if name not in payload:
                    continue
                incoming = payload[name]
                if not isinstance(incoming, dict):
                    raise ValueError(f"Built-in preset '{name}' cannot be changed.")
                current = preset_store.normalize_record(incoming)
                baseline = preset_store.normalize_record(defaults[name])
                current_settings = {key: value for key, value in current.items() if key != "description"}
                baseline_settings = {key: value for key, value in baseline.items() if key != "description"}
                description = incoming.get("description", BUILTIN_PRESET_DESCRIPTIONS[name])
                if current_settings != baseline_settings or description != BUILTIN_PRESET_DESCRIPTIONS[name]:
                    raise ValueError(f"Built-in preset '{name}' cannot be changed.")
            preset_store.save_raw(payload)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "presets": preset_store.load_raw(), "built_in_names": sorted(BUILTIN_PRESET_NAMES)})

    @app.post("/api/browse/<target>")
    def browse_path(target: str) -> Response:
        payload = request.get_json(silent=True) or {}
        kind = str(payload.get("kind", "")).strip().lower()
        multiple = bool(payload.get("multiple", False))
        if target not in {"input", "output"}:
            return jsonify({"error": "target must be 'input' or 'output'."}), 400

        if target == "input" and kind not in {"file", "folder"}:
            return jsonify({"error": "input kind must be 'file' or 'folder'."}), 400
        if target == "output" and kind != "folder":
            return jsonify({"error": "output kind must be 'folder'."}), 400

        browse_key = (
            "input_file" if target == "input" and kind == "file"
            else "input_folder" if target == "input"
            else "output_folder"
        )
        initial_dir = browse_locations.get(browse_key)

        try:
            if target == "input" and kind == "file" and multiple:
                paths = _browse_paths_input_files(initial_dir=initial_dir)
                path = paths[0] if paths else ""
            else:
                path = _browse_path(target=target, kind=kind, initial_dir=initial_dir)
                paths = [path] if path else []
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

        selected_paths = paths if target == "input" and kind == "file" and multiple else ([path] if path else [])
        if selected_paths:
            browse_locations.remember(browse_key, selected_paths[0])

        return jsonify({"path": path, "paths": paths, "canceled": path == ""})

    @app.post("/api/jobs")
    def create_job() -> Response:
        payload = request.get_json(force=True, silent=False)
        if not isinstance(payload, dict):
            return jsonify({"error": "Body must be a JSON object."}), 400
        try:
            req = _build_request_from_payload(payload)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            summary = manager.create_job(req)
        except (OutputRootConflictError, OutputPathCollisionError) as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"job": summary.to_dict()}), 201

    @app.post("/api/jobs/preflight")
    def preflight_job() -> Response:
        payload = request.get_json(force=True, silent=False)
        if not isinstance(payload, dict):
            return jsonify({"error": "Body must be a JSON object."}), 400
        try:
            req = _build_request_from_payload(payload)
            validate_output_actions(req)
            result = build_preflight(req, active_output_roots())
            result["output_root_busy"] = manager.output_conflict(req) is not None
            result["can_start"] = not result["has_collisions"] and not result["output_root_busy"]
            result["memory"] = collect_diagnostics().get("memory", {})
            if result["free_bytes"] is not None:
                result["estimated_space_sufficient"] = result["free_bytes"] >= result["estimated_output_bytes"]
            result.update(preflight_readiness(result))
            _remember_reviewed_inputs(entry["input_path"] for entry in result["files"])
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.get("/api/thumbnail")
    def get_thumbnail() -> Response:
        raw_path = request.args.get("path", "")
        job_id = request.args.get("job_id") or None
        try:
            size = int(request.args.get("size", "128"))
        except ValueError:
            return jsonify({"error": "size must be a whole number."}), 400
        if not raw_path or len(raw_path) > 4096:
            return jsonify({"error": "path is required."}), 400
        if job_id is not None and _safe_job_dir(job_id) is None:
            return jsonify({"error": "Invalid job id."}), 400
        path = Path(raw_path).expanduser().resolve(strict=False)
        if path.suffix.lower() not in THUMBNAIL_EXTENSIONS:
            return jsonify({"error": "No preview is available for this file type."}), 415
        if not _thumbnail_allowed(path, job_id):
            return jsonify({"error": "This file is not part of a reviewed job."}), 403
        if not path.is_file():
            return jsonify({"error": "File not found."}), 404
        try:
            data = thumbnail_png(path, size)
        except ThumbnailUnavailable as exc:
            return jsonify({"error": str(exc)}), 415
        except Exception as exc:
            return jsonify({"error": f"Preview failed: {exc}"}), 500
        response = Response(data, mimetype="image/png")
        response.headers["Cache-Control"] = "private, max-age=300"
        return response

    @app.post("/api/inspect-input")
    def inspect_input_paths() -> Response:
        payload = request.get_json(silent=True) or {}
        paths = payload.get("paths")
        if isinstance(paths, str):
            paths = [line for line in paths.splitlines()]
        if not isinstance(paths, list) or not all(isinstance(item, str) for item in paths):
            return jsonify({"error": "paths must be a list of strings."}), 400
        if len(paths) > MAX_INSPECT_PATHS or any(len(item) > 4096 for item in paths):
            return jsonify({"error": f"At most {MAX_INSPECT_PATHS} paths of up to 4096 characters can be inspected."}), 400
        recursive = payload.get("recursive", True)
        if not isinstance(recursive, bool):
            return jsonify({"error": "recursive must be a boolean."}), 400
        return jsonify(inspect_input(paths, recursive))

    @app.get("/api/jobs")
    def list_jobs() -> Response:
        query = request.args.get("search", "").strip().casefold()
        rows = _history_rows()
        if query:
            rows = [row for row in rows if query in json.dumps(row, ensure_ascii=False).casefold()]
        try:
            limit = min(1000, max(1, int(request.args.get("limit", "200"))))
        except ValueError:
            limit = 200
        return jsonify({"jobs": rows[:limit], "total": len(rows)})

    @app.get("/api/jobs/active")
    def list_active_jobs() -> Response:
        return jsonify({"jobs": [summary.to_dict() for summary in manager.list_active_jobs()]})

    @app.post("/api/jobs/retention/preview")
    def preview_retention() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            days = int(payload.get("retention_days", _retention_days()))
            if not 1 <= days <= 3650:
                raise ValueError("retention_days must be between 1 and 3650.")
            eligible = _retention_preview(days)
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"retention_days": days, "jobs": eligible, "count": len(eligible), "bytes": sum(x["bytes"] for x in eligible)})

    @app.post("/api/jobs/retention/delete")
    def delete_retained_logs() -> Response:
        payload = request.get_json(silent=True) or {}
        if payload.get("confirm") is not True:
            return jsonify({"error": "Explicit confirmation is required."}), 400
        try:
            days = int(payload.get("retention_days", _retention_days()))
            if not 1 <= days <= 3650:
                raise ValueError("retention_days must be between 1 and 3650.")
            _save_retention_days(days)
            selected = payload.get("job_ids")
            if not isinstance(selected, list) or not selected:
                raise ValueError("Select at least one eligible job log to delete.")
        except (TypeError, ValueError, OSError) as exc:
            return jsonify({"error": str(exc)}), 400
        eligible = {row["job_id"]: row for row in _retention_preview(days)}
        deleted, errors = [], []
        for job_id in dict.fromkeys(str(item) for item in selected):
            row = eligible.get(job_id)
            job_dir = _safe_job_dir(job_id)
            if not row or not job_dir or not job_dir.is_dir():
                errors.append({"job_id": job_id, "error": "This log is no longer eligible."})
                continue
            try:
                shutil.rmtree(job_dir)
                manager.forget_job(job_id)
                deleted.append(job_id)
            except OSError as exc:
                errors.append({"job_id": job_id, "error": str(exc)})
        return jsonify({"deleted": deleted, "errors": errors})

    @app.post("/api/jobs/<job_id>/retry-failed")
    def retry_failed_files(job_id: str) -> Response:
        source_summary = _read_summary_from_disk(job_id)
        if not source_summary:
            return jsonify({"error": "Job history was not found."}), 404
        original = source_summary.get("request")
        if not isinstance(original, dict):
            return jsonify({"error": "The original job settings are unavailable."}), 409
        failed_paths = list(dict.fromkeys(
            str(item.get("input_path")) for item in _terminal_file_results(job_id)
            if item.get("status") == "failed" and item.get("input_path")
        ))
        if not failed_paths:
            return jsonify({"error": "This job has no failed files to retry."}), 409
        try:
            retry_request = ConversionRequest(**original)
            retry_request.source_folders = _retry_source_folders(original)
            retry_request.input_path = str(Path(failed_paths[0]).parent)
            retry_request.input_paths = failed_paths
            retry_request.recursive = False
            retry_request.overwrite = False
            retry_request.output_actions = None
            retry_request = retry_request.validated()
            summary = manager.create_job(retry_request)
        except (OutputRootConflictError, OutputPathCollisionError) as exc:
            return jsonify({"error": str(exc)}), 409
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"job": summary.to_dict(), "retried_files": failed_paths}), 201

    @app.post("/api/jobs/<job_id>/open-location")
    def open_job_location(job_id: str) -> Response:
        summary = _read_summary_from_disk(job_id)
        if not summary:
            return jsonify({"error": "Job history was not found."}), 404
        payload = request.get_json(silent=True) or {}
        requested = Path(str(payload.get("path", ""))).expanduser().resolve(strict=False)
        action = str(payload.get("action", "folder")).strip().lower()
        if action not in {"folder", "file"}:
            return jsonify({"error": "Action must be 'file' or 'folder'."}), 400
        candidates = [Path(DEFAULT_LOG_DIR).resolve() / job_id]
        original = summary.get("request") or {}
        job_roots = _job_output_roots(original)
        candidates += job_roots
        if action == "file":
            if not any(_within(requested, root) for root in job_roots):
                return jsonify({"error": "Only exported files from this job can be opened as files."}), 400
            if not requested.is_file():
                return jsonify({"error": "The exported file does not exist."}), 400
            try:
                if hasattr(os, "startfile"):
                    os.startfile(str(requested))
                else:
                    return jsonify({"error": "Opening files is only available in the Windows desktop app."}), 501
            except OSError as exc:
                return jsonify({"error": str(exc)}), 500
            return jsonify({"ok": True, "path": str(requested), "action": "file"})
        allowed = False
        for root in candidates:
            try:
                requested.relative_to(root)
                allowed = True
                break
            except ValueError:
                if requested == root:
                    allowed = True
                    break
        if not allowed or not requested.exists():
            return jsonify({"error": "Location is missing or is outside this job's output/log folders."}), 400
        folder = requested if requested.is_dir() else requested.parent
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(folder))
            else:
                return jsonify({"error": "Opening folders is only available in the Windows desktop app."}), 501
        except OSError as exc:
            # ShellExecute (used by os.startfile) can return Access Denied for
            # Google Drive folders even when the directory is readable. Open
            # the validated folder directly in a new Explorer window instead.
            try:
                explorer = Path(os.environ.get("WINDIR", r"C:\Windows")) / "explorer.exe"
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 1  # SW_SHOWNORMAL
                subprocess.Popen(
                    [str(explorer), "/n,", "/e,", str(folder)],
                    startupinfo=startupinfo,
                )
            except OSError as fallback_exc:
                return jsonify({"error": f"{exc} Explorer fallback failed: {fallback_exc}"}), 500
        return jsonify({"ok": True, "path": str(folder), "action": "folder"})

    @app.get("/api/jobs/<job_id>")
    def get_job(job_id: str) -> Response:
        job = manager.get_job(job_id)
        if job:
            payload = job.to_dict()
            summary = payload.get("summary", {})
            status = str(summary.get("status", "")).strip().lower()
            total_files = int(summary.get("total_files", 0) or 0)

            if status in {"queued", "running", "canceling"} and total_files == 0:
                live_events = _read_events_from_disk(job_id, offset=0, limit=1_000_000)
                if live_events:
                    derived = _summary_from_events(job_id, live_events.get("events", []), infer_interrupted=False)
                    if status == "canceling" and derived["status"] in {"queued", "running"}:
                        derived["status"] = status  # the event log does not record the request
                    payload["summary"] = derived
            if not payload.get("results"):
                payload["results"] = _terminal_file_results(job_id)

            return jsonify(payload)

        archived_summary = _read_summary_from_disk(job_id)
        if archived_summary:
            return jsonify({"summary": archived_summary, "results": _terminal_file_results(job_id)})
        return jsonify({"error": "Job not found."}), 404

    @app.get("/api/jobs/<job_id>/events")
    def get_job_events(job_id: str) -> Response:
        try:
            offset = max(0, int(request.args.get("offset", "0")))
            limit = min(5000, max(1, int(request.args.get("limit", "500"))))
            byte_offset_value = request.args.get("byte_offset")
            byte_offset = max(0, int(byte_offset_value)) if byte_offset_value is not None else None
        except ValueError:
            return jsonify({"error": "Event offsets and limits must be integers."}), 400
        events = manager.get_job_events(job_id, offset=offset, limit=limit, byte_offset=byte_offset)
        if events is not None:
            return jsonify(events)

        archived_events = _read_events_from_disk(job_id, offset=offset, limit=limit, byte_offset=byte_offset)
        if archived_events:
            return jsonify(archived_events)
        return jsonify({"error": "Job not found."}), 404

    @app.post("/api/jobs/<job_id>/cancel")
    def cancel_job(job_id: str) -> Response:
        canceled = manager.cancel_job(job_id)
        if not canceled:
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"ok": True, "job_id": job_id, "status": "canceling"})

    return app


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Multi-Exporter for Clip Studio Paint</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="icon" type="image/svg+xml" href="/static/favicon.svg" />
  <link rel="stylesheet" href="/static/darkroom.css" />
</head>
<body>
<main class="shell" id="home">
  <header class="top-nav app-header">
    <div class="brand-wrap">
      <div class="logo-mark" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h10M4 12h16M4 17h7"></path><path d="M17 4l3 3-3 3"></path></svg>
      </div>
      <div class="brand-text">
        <div class="brand page-title">Multi-Exporter for Clip Studio Paint</div>
        <span class="subtitle">Batch .clip → PSD, PNG, TIFF, JPEG, PDF</span>
      </div>
    </div>
    <div class="header-right">
      <span class="run-pill" id="run_pill" hidden><span class="dot" aria-hidden="true"></span><span id="run_pill_text" aria-live="polite">Running</span><span id="run_pill_time" aria-hidden="true"></span></span>
      <button type="button" class="outline small" id="settings_btn" aria-haspopup="dialog" aria-controls="settings_drawer">Settings</button>
    </div>
  </header>

  <section class="hero-row row-split">
    <section class="panel card-form col-main" id="create-job">
      <div class="panel-head panel-head-bar">
        <h1 class="panel-title">New export job</h1>
        <p class="preset-feedback" id="preset_feedback" role="status" aria-live="polite" hidden></p>
      </div>

      <div class="form-section">
        <div class="section-label"><span class="step">01</span><span class="name">Source</span><span class="hint">.clip or .psd files, or a folder</span></div>
        <div class="path-row">
          <label class="path-field" for="input_path">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path></svg>
            <textarea id="input_path" rows="1" spellcheck="false" aria-label="Input path" aria-describedby="source_chip" placeholder="C:\path\to\file.clip or .psd, several files (one per line), or a folder"></textarea>
            <span class="chip source-chip" id="source_chip" aria-live="polite" hidden></span>
          </label>
          <button type="button" class="secondary" id="browse_input_file">Add files</button>
          <button type="button" class="secondary" id="browse_input_folder">Add folder</button>
        </div>
        <p id="browse_feedback" class="help" role="status" aria-live="polite" hidden></p>
      </div>

      <div class="form-section">
        <div class="section-label"><span class="step">02</span><span class="name">Output</span></div>
        <div class="path-row">
          <label class="path-field" for="output_path">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"></path><path d="M12 10v6M9 13l3 3 3-3"></path></svg>
            <input id="output_path" spellcheck="false" aria-label="Output folder" placeholder="C:\path\to\exports" />
          </label>
          <button type="button" class="secondary" id="browse_output_folder">Choose folder</button>
        </div>
        <label class="option-row"><input id="exports_in_source" type="checkbox" /><span class="label">Save in an Exports folder inside the source folder</span></label>
      </div>

      <div class="form-section" id="presets">
        <div class="section-label"><span class="step">03</span><span class="name">Preset</span></div>
        <div class="grid-3">
          <label class="field span-2" for="preset">Preset
            <select id="preset" class="text-input"></select>
          </label>
          <label class="field" for="workers">Workers
            <input id="workers" class="text-input mono" type="number" min="1" placeholder="auto" />
          </label>
        </div>
        <div class="preset-row">
          <p class="preset-summary" id="preset_summary"></p>
          <div class="actions preset-actions">
            <button class="ghost" type="button" id="preset_save_btn">Save as…</button>
            <button class="ghost" type="button" id="preset_edit_btn" disabled>Edit</button>
            <button class="ghost" type="button" id="preset_duplicate_btn">Duplicate</button>
            <button class="ghost danger" type="button" id="preset_delete_btn" hidden>Delete</button>
          </div>
        </div>
        <p class="preset-description" id="preset_description"></p>
        <div class="preset-warning" id="preset_warnings" role="status" aria-live="polite" hidden></div>
        <div class="preset-dirty" id="preset_dirty" hidden>
          <span>Settings differ from the selected preset.</span>
          <button class="ghost" type="button" id="preset_reset_btn">Reset</button>
        </div>
      </div>

      <div class="form-section" id="exports">
        <div class="section-label"><span class="step">04</span><span class="name">Formats</span><span class="hint" id="formats_count">1 selected</span></div>
        <div class="formats" id="formats" role="group" aria-label="Output formats"></div>
        <div class="grid-2">
          <label class="field" for="jpeg_quality">JPEG quality
            <input id="jpeg_quality" class="text-input mono" type="number" min="1" max="100" placeholder="90" />
          </label>
          <label class="field" for="dpi"><span>DPI <span class="field-note" id="dpi_note" hidden>(using source DPI)</span></span>
            <input id="dpi" class="text-input mono" type="number" min="1" placeholder="300" />
          </label>
          <label class="field" for="jpeg_max_edge">JPEG max long edge
            <span class="unit-field"><input id="jpeg_max_edge" type="number" min="64" max="30000" placeholder="full size" /><span class="unit">px</span></span>
          </label>
          <label class="field" for="jpeg_target_kb">JPEG target size
            <span class="unit-field"><input id="jpeg_target_kb" type="number" min="20" max="100000" placeholder="no limit" /><span class="unit">KB</span></span>
          </label>
        </div>
      </div>

      <div class="form-section">
        <div class="section-label"><span class="step">05</span><span class="name">Options</span></div>
        <div class="options-grid">
          <label class="option-row"><input id="use_source_dpi" type="checkbox" /><span class="label">Use source DPI</span></label>
          <label class="option-row"><input id="continue_on_error" type="checkbox" checked /><span class="label">Continue on error</span></label>
          <label class="option-row"><input id="recursive" type="checkbox" /><span class="label">Include subfolders</span></label>
          <label class="option-row"><input id="mirror_tree" type="checkbox" /><span class="label">Mirror folder tree</span></label>
          <label class="option-row"><input id="overwrite" type="checkbox" /><span class="label">Overwrite existing files</span></label>
          <label class="option-row"><input id="blank_psd_preview" type="checkbox" /><span class="label">Blank PSD preview</span></label>
          <label class="option-row full"><input id="allow_large_file_parallelism" type="checkbox" /><span class="label">Allow large-file parallelism</span><span class="chip warn">Higher crash risk</span></label>
        </div>
      </div>

      <div class="form-section" id="preflight_result" aria-live="polite" hidden>
        <div class="section-label spread">
          <span class="section-label"><span class="step">06</span><span class="name">Preflight review</span></span>
          <span class="readiness" id="preflight_badge" role="status" hidden><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path class="i-ok" d="M5 12l5 5L20 7"></path><path class="i-warn" d="M12 4l9 16H3zM12 10v4M12 17v.5"></path><path class="i-block" d="M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M6 6l12 12"></path></svg><span id="preflight_badge_text"></span></span>
        </div>
        <div class="stat-strip" id="preflight_stats" hidden>
          <div><span class="k">Files</span><span class="v" id="pf_files">–</span></div>
          <div><span class="k">Workers</span><span class="v" id="pf_workers">–</span></div>
          <div><span class="k">Est. output</span><span class="v" id="pf_estimate">–</span></div>
          <div><span class="k">Free disk</span><span class="v" id="pf_disk">–</span></div>
          <div><span class="k">Free RAM</span><span class="v" id="pf_ram">–</span></div>
        </div>
        <ul id="preflight_issues" class="preflight-issues"></ul>
        <ul id="preflight_files" class="preflight-files"></ul>
        <p id="preflight_summary" class="help"></p>
      </div>

      <div class="action-bar">
        <button class="outline" type="button" id="preview_btn">Review job</button>
        <span class="action-summary" id="action_summary" aria-live="polite">Start export reviews the job first.</span>
        <button class="warn" type="button" id="cancel_btn" disabled>Cancel job</button>
        <button class="primary" type="button" id="start_btn">Start export</button>
      </div>
    </section>

    <aside class="col-side">
      <section class="panel status-summary panel-pad" id="job-status">
        <div class="panel-head">
          <h2 class="panel-title">Job monitor</h2>
          <span class="head-mono" id="heartbeat_label">heartbeat: waiting</span>
        </div>
        <section class="recover-box" id="reconnect_panel" aria-live="polite" hidden>
          <strong>Recover a job</strong>
          <p class="muted-note" id="reconnect_message"></p>
          <div id="reconnect_actions" class="actions"></div>
        </section>
        <div class="progress-wrap" aria-label="Job progress">
          <div class="now-row">
            <div class="progress-ring" id="progress_track">
              <svg viewBox="0 0 100 100" aria-hidden="true">
                <circle class="progress-ring-track" cx="50" cy="50" r="44" pathLength="100"></circle>
                <circle class="progress-ring-fill" id="progress_fill" cx="50" cy="50" r="44" pathLength="100" style="stroke-dashoffset: 100;"></circle>
                <circle class="progress-ring-sweep" cx="50" cy="50" r="44" pathLength="100"></circle>
              </svg>
              <span class="big-pct"><span id="progress_label">0</span><span class="pct-sign">%</span></span>
            </div>
            <div class="now-label">
              <span class="eyebrow-label" id="now_label">Idle</span>
              <span class="now-file" id="now_file">No active job</span>
              <span class="progress-meta">
                <span id="progress_counts">0 / 0 files</span>
                <span id="progress_meta_right"></span>
              </span>
            </div>
          </div>
        </div>
        <div class="result-counts" id="result_counts" role="status" aria-label="File results" aria-live="polite" aria-atomic="true">
          <div class="result-count succeeded"><strong id="succeeded_count">0</strong><span>Succeeded</span></div>
          <div class="result-count failed"><strong id="failed_count">0</strong><span>Failed</span></div>
          <div class="result-count skipped"><strong id="skipped_count">0</strong><span>Skipped</span></div>
          <div class="result-count canceled"><strong id="canceled_count">0</strong><span>Canceled</span></div>
        </div>
        <div class="detail-grid" id="run_details">
          <div><span class="k">Mode</span><span class="v" id="rd_mode">–</span></div>
          <div><span class="k">Workers</span><span class="v" id="rd_workers">–</span></div>
          <div><span class="k">Largest file</span><span class="v" id="rd_largest">–</span></div>
          <div><span class="k">Safeguard</span><span class="v" id="rd_safeguard">–</span></div>
          <div><span class="k">Total</span><span class="v" id="rd_total">–</span></div>
          <div><span class="k">Status</span><span class="v" id="rd_status">idle</span></div>
        </div>
        <div class="status" id="status_line" role="status" aria-live="polite">No active job.</div>
      </section>

      <section class="panel finished-files panel-pad" aria-live="polite" aria-label="Finished files">
        <div class="panel-head">
          <h2 class="sub-title">Finished files <span class="faint" id="finished_file_count">0</span></h2>
          <button class="outline small" type="button" id="copy_failure_report_btn" disabled>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="2"></rect><path d="M5 15V5a2 2 0 0 1 2-2h10"></path></svg>Copy failure report</button>
        </div>
        <div class="segmented" role="group" aria-label="Filter by outcome" id="finished_segments">
          <button type="button" data-filter="all" aria-pressed="true">All</button>
          <button type="button" data-filter="completed" aria-pressed="false">Succeeded</button>
          <button type="button" data-filter="failed" aria-pressed="false">Failed</button>
          <button type="button" data-filter="skipped" aria-pressed="false">Skipped</button>
          <button type="button" data-filter="canceled" aria-pressed="false">Canceled</button>
        </div>
        <select id="finished_filter" aria-label="Filter finished files" hidden>
          <option value="all">All outcomes</option>
          <option value="completed">Succeeded</option>
          <option value="failed">Failed</option>
          <option value="skipped">Skipped</option>
          <option value="canceled">Canceled</option>
        </select>
        <div class="empty-state" id="finished_files_empty_box">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"></path><path d="M14 3v5h5"></path><path d="M9 14h6"></path></svg>
          <span id="finished_files_empty">Exported files appear here as the job runs.</span>
        </div>
        <ul class="finished-file-list" id="finished_file_list"></ul>
      </section>
    </aside>
  </section>

  <section class="panel failure-panel" id="failure_panel" role="alert" aria-live="assertive" hidden>
    <div class="panel-pad">
      <h2 class="failure-heading">Failed files <span class="failure-count" id="failure_count">0</span></h2>
      <ul class="failure-list" id="failure_list"></ul>
      <div class="btn-row">
        <button type="button" class="secondary" id="retry_failed_btn">Retry failed files</button>
        <button type="button" class="outline" id="open_failed_logs_btn">Open job logs</button>
      </div>
    </div>
  </section>

  <section class="panel" id="event-stream">
    <div class="panel-head stream-head">
      <div class="btn-row" style="align-items: baseline; gap: 12px">
        <h2 class="sub-title">Event stream</h2>
        <button type="button" class="job-id-btn" id="event_job_id" title="Copy job ID" hidden></button>
        <span class="stream-feedback" id="stream_feedback" role="status" aria-live="polite"></span>
      </div>
      <div class="stream-tools">
        <label class="toggle-label"><input type="checkbox" id="events_follow" checked />Follow</label>
        <label class="toggle-label"><input type="checkbox" id="events_raw_toggle" />Raw JSON</label>
        <button type="button" class="outline small" id="copy_log_btn" disabled title="No job loaded">Copy log</button>
        <button type="button" class="outline small" id="open_log_folder_btn" disabled title="No job loaded">Open log folder</button>
      </div>
    </div>
    <div class="events-wrap">
      <div class="events" id="events" role="log" aria-label="Job events"></div>
      <button type="button" class="new-events-pill" id="events_new_pill" hidden>0 new ↓</button>
    </div>
  </section>

  <section class="dashboard-extras row-split">
    <section class="panel feature-panel panel-pad col-main" id="job-history">
      <div>
        <h2 class="sub-title">Job history</h2>
        <p class="muted-note" style="margin-top:4px">Saved jobs on this computer — reopen results after restarting the app.</p>
      </div>
      <div class="btn-row">
        <label class="search-field" for="history_search">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"></circle><path d="M20 20l-4-4"></path></svg>
          <input id="history_search" type="search" placeholder="Search files, errors, folders, or job IDs" aria-label="Search job history" />
        </label>
        <button type="button" class="secondary" id="history_search_btn">Search</button>
        <button type="button" class="icon-only" id="history_refresh_btn" aria-label="Refresh history" title="Refresh history">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 11a8 8 0 1 0-2.3 5.7"></path><path d="M20 4v7h-7"></path></svg>
        </button>
      </div>
      <div id="history_list" class="feature-list" aria-live="polite"></div>
      <div id="job_detail" class="feature-list" hidden></div>
    </section>

    <aside class="col-side">
      <section class="panel feature-panel panel-pad" id="diagnostics">
        <div class="panel-head">
          <h2 class="sub-title">Diagnostics</h2>
          <span class="head-note" id="diagnostics_status">Not run yet</span>
        </div>
        <p class="muted-note">Check before a batch:</p>
        <div class="check-grid" id="diagnostics_checks">
          <div class="check-item" id="diag_check_packages" data-status="idle"><span class="check-dot" aria-hidden="true"></span><span class="check-text"><span class="check-label">Required packages</span><small class="check-detail"></small></span></div>
          <div class="check-item" id="diag_check_converter" data-status="idle"><span class="check-dot" aria-hidden="true"></span><span class="check-text"><span class="check-label">Converter files</span><small class="check-detail"></small></span></div>
          <div class="check-item" id="diag_check_paths" data-status="idle"><span class="check-dot" aria-hidden="true"></span><span class="check-text"><span class="check-label">Selected paths</span><small class="check-detail"></small></span></div>
          <div class="check-item" id="diag_check_space" data-status="idle"><span class="check-dot" aria-hidden="true"></span><span class="check-text"><span class="check-label">Available space</span><small class="check-detail"></small></span></div>
        </div>
        <button type="button" class="secondary" id="diagnostics_btn" style="align-self: flex-start">Run diagnostics</button>
        <details class="diag-details" id="diagnostics_details" hidden>
          <summary>Details</summary>
          <div id="diagnostics_result" class="feature-list" aria-live="polite"></div>
        </details>
      </section>

      <section class="panel feature-panel panel-pad" id="log-retention">
        <h2 class="sub-title">Log retention</h2>
        <p class="muted-note">Preview old job logs first. Cleanup never removes exported artwork and never runs automatically.</p>
        <div class="retention-row">
          <label class="field" for="retention_days">Keep logs newer than
            <span class="unit-field"><input id="retention_days" type="number" min="1" max="3650" value="180" /><span class="unit">days</span></span>
          </label>
          <button type="button" class="secondary" id="retention_preview_btn">Preview eligible logs</button>
        </div>
        <div id="retention_preview" class="feature-list" aria-live="polite"></div>
        <button type="button" class="warn" id="retention_delete_btn" style="align-self: flex-start" hidden>Delete selected logs</button>
      </section>
    </aside>
  </section>

  <footer class="app-footer" id="features">
    <p>Converts Clip Studio files to layered PSD and production-ready export bundles from one local dashboard. Long jobs are tracked with heartbeat status; full audit logs stay on your machine. Unofficial: not made or endorsed by Celsys.</p>
    <ul>
      <li>Layered PSD for editing workflows</li>
      <li>PNG, TIFF, JPEG and PDF bundles</li>
      <li>Folder mirroring with overwrite controls</li>
      <li>Watchdog + heartbeat monitoring</li>
    </ul>
  </footer>

  <dialog class="drawer" id="settings_drawer" aria-labelledby="settings_title">
    <form id="settings_form" class="drawer-form" novalidate>
      <div class="drawer-head">
        <h2 class="panel-title" id="settings_title">Settings</h2>
        <button type="button" class="icon-only" id="settings_close" aria-label="Close settings">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"></path></svg>
        </button>
      </div>
      <div class="drawer-body">
        <div class="form-section">
          <div class="section-label"><span class="step">01</span><span class="name">New job defaults</span></div>
          <p class="help">These fill a new form. The current form keeps its values unless you apply them.</p>
          <div class="field">
            <label for="set_default_output">Default output folder</label>
            <div class="path-row">
              <span class="path-field"><input id="set_default_output" spellcheck="false" placeholder="None" /></span>
              <button type="button" class="secondary" id="set_default_output_browse">Choose folder</button>
            </div>
          </div>
          <label class="field" for="set_default_preset">Default preset
            <select id="set_default_preset" class="text-input"></select>
          </label>
          <div class="grid-2">
            <label class="field" for="set_default_jpeg">JPEG quality
              <input id="set_default_jpeg" class="text-input mono" type="number" min="1" max="100" placeholder="from preset" />
            </label>
            <label class="field" for="set_default_dpi">DPI
              <input id="set_default_dpi" class="text-input mono" type="number" min="1" max="10000" placeholder="from preset" />
            </label>
          </div>
          <button type="button" class="ghost" id="settings_apply_form" style="align-self: flex-start">Apply to current form</button>
        </div>
        <div class="form-section">
          <div class="section-label"><span class="step">02</span><span class="name">Notifications</span></div>
          <label class="option-row"><input id="set_notify" type="checkbox" /><span class="label">Notify me when a job finishes</span></label>
          <p class="help" id="set_notify_note">Shows a Windows notification from this browser tab, even when it is in the background.</p>
        </div>
        <div class="form-section">
          <div class="section-label"><span class="step">03</span><span class="name">Advanced limits</span><span class="chip">Applies after restart</span></div>
          <label class="field" for="set_threshold">Large-file threshold
            <span class="unit-field"><input id="set_threshold" type="number" min="16" max="1048576" placeholder="160" /><span class="unit">MB</span></span>
            <span class="field-note">Files this large run one at a time unless large-file parallelism is on.</span>
          </label>
          <label class="field" for="set_workers">Default workers
            <input id="set_workers" class="text-input mono" type="number" min="1" max="64" placeholder="auto" />
          </label>
          <label class="field" for="set_log_dir">Log folder
            <span class="path-field"><input id="set_log_dir" spellcheck="false" /></span>
            <span class="field-note">Job history lists the logs in this folder. Logs already written stay where they are.</span>
          </label>
          <p class="preset-warning" id="settings_restart_note" hidden></p>
        </div>
      </div>
      <div class="drawer-foot">
        <span class="action-summary" id="settings_feedback" role="status" aria-live="polite"></span>
        <button type="button" class="outline" id="settings_cancel">Cancel</button>
        <button type="submit" class="primary" id="settings_save">Save</button>
      </div>
    </form>
  </dialog>

  <dialog class="preset-dialog" id="preset_dialog" aria-labelledby="preset_dialog_title">
    <form id="preset_dialog_form">
      <h3 id="preset_dialog_title">Save preset</h3>
      <p id="preset_dialog_help">Save the current export settings. Input and output folders are not included.</p>
      <label for="preset_dialog_name">Preset name</label>
      <input id="preset_dialog_name" name="preset_name" required maxlength="60" autocomplete="off" />
      <label for="preset_dialog_description">Description (optional)</label>
      <textarea id="preset_dialog_description" name="preset_description" rows="3" maxlength="240"></textarea>
      <div class="preset-warning" id="preset_dialog_warning" hidden></div>
      <div class="actions">
        <button class="outline" type="button" id="preset_dialog_cancel">Cancel</button>
        <button class="primary" type="submit" id="preset_dialog_save">Save preset</button>
      </div>
    </form>
  </dialog>
</main>

<script>
const FORMAT_OPTIONS = ["psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf"];
const DEFAULT_PRESET_NAME = "psd_only";
const POLL_INTERVAL_MS = 1200;
const WATCHDOG_INTERVAL_MS = 2000;
const WATCHDOG_POLL_STALL_MS = 45000;
const WATCHDOG_HEARTBEAT_STALL_MS = 120000;
const WATCHDOG_MAX_POLL_RETRIES = 12;
const MAX_RENDERED_EVENTS = 500;
const MAX_EVENT_CHARACTERS = 4000;

let currentJobId = null;
let eventsOffset = 0;
let eventsByteOffset = 0;
let pollTimer = null;
let watchdogTimer = null;
let pollInFlight = false;
let lastErrorLine = null;
let lastErrorAtMs = 0;
let lastPollSuccessAtMs = 0;
let lastHeartbeatAtMs = 0;
let lastHeartbeatSequence = null;
let lastKnownJobStatus = "";
let watchdogPollRetryCount = 0;
let presetsCache = {};
let builtInPresetNames = new Set(["psd_only", "preview_bundle", "print_bundle", "large_clip_safe", "email_jpeg"]);
let presetDialogMode = "create";
let presetDialogOriginalName = null;
let currentFileState = null;
let lastPreflight = null;
let failedFiles = [];
let latestHistory = [];
let finishedFiles = [];
let finishedFilesJobId = null;
let reviewedPayloadSignature = null;
let renderedEvents = [];
let omittedEventCount = 0;
let eventsRawMode = false;
let currentRenderFraction = null;
let runState = { status: "", startedAtMs: 0, finishedAtMs: 0 };
let runTickTimer = null;
const FORM_STATE_KEY = "clip-converter-form-v1";
const RAW_EVENTS_KEY = "clip-converter-events-raw";
const FOLLOW_EVENTS_KEY = "clip-converter-events-follow";
const DEFAULT_TITLE = "Multi-Exporter for Clip Studio Paint";
const FOLLOW_RELEASE_PX = 40;
let eventsFollow = true;
let newEventsWhilePaused = 0;
let truncatedEventCount = 0;
let eventJobId = null;        // job whose events the stream shows
let eventJobLogPath = null;   // its events.jsonl (opens the job's log folder)
let startedReviewSignature = null;  // settings the last job was started with
let lastReviewSignature = null;
let lastReview = null;        // { status, issues, summaryText } from the latest review
let appSettings = null;
let notifyWatchJobId = null;  // job seen running in this page (finish notification)

function $id(id) { return document.getElementById(id); }

function readPref(key, fallback) {
  try { const value = localStorage.getItem(key); return value === null ? fallback : value === "1"; } catch (_error) { return fallback; }
}

function writePref(key, value) {
  try { localStorage.setItem(key, value ? "1" : "0"); } catch (_error) {}
}

// Events are kept as {raw, ev}. The readable view formats ev; the Raw JSON view
// shows the exact original line. Both come from the same records.
function appendEvent(line, ev = null) {
  const el = $id("events");
  const text = String(line);
  const truncated = text.length > MAX_EVENT_CHARACTERS;
  const record = {
    raw: truncated ? text.slice(0, MAX_EVENT_CHARACTERS) + "… [full event in job log]" : text,
    ev,
    truncated,
    at: Date.now(),
  };
  if (truncated) truncatedEventCount += 1;
  renderedEvents.push(record);
  if (renderedEvents.length > MAX_RENDERED_EVENTS) {
    omittedEventCount += renderedEvents.length - MAX_RENDERED_EVENTS;
    renderedEvents.splice(0, renderedEvents.length - MAX_RENDERED_EVENTS);
    renderAllEvents();
    noteNewEvent();
    return;
  }
  const previous = el.querySelector && el.querySelector(".ev-row.latest");
  if (previous) previous.classList.remove("latest");
  el.appendChild(buildEventNode(record, true));
  noteNewEvent();
}

// Follow keeps the newest event in view; while paused, count what arrived.
function noteNewEvent() {
  const el = $id("events");
  if (eventsFollow) {
    el.scrollTop = el.scrollHeight;
    return;
  }
  newEventsWhilePaused += 1;
  const pill = $id("events_new_pill");
  if (pill) {
    pill.textContent = `${newEventsWhilePaused} new ↓`;
    pill.hidden = false;
  }
}

function setEventsFollow(on, persist = false) {
  eventsFollow = on;
  const box = $id("events_follow");
  if (box) box.checked = on;
  if (persist) writePref(FOLLOW_EVENTS_KEY, on);
  if (on) {
    newEventsWhilePaused = 0;
    const pill = $id("events_new_pill");
    if (pill) pill.hidden = true;
    const el = $id("events");
    el.scrollTop = el.scrollHeight;
  }
}

function renderAllEvents() {
  const el = $id("events");
  // Keep the reading position roughly in place when switching views.
  const ratio = el.scrollHeight ? el.scrollTop / el.scrollHeight : 0;
  el.replaceChildren();
  if (omittedEventCount) {
    addText(el, "div", `[${omittedEventCount} earlier events omitted; full history is in the job log.]`, "ev-omitted");
  }
  renderedEvents.forEach((record, index) => el.appendChild(buildEventNode(record, index === renderedEvents.length - 1)));
  el.scrollTop = eventsFollow ? el.scrollHeight : Math.round(ratio * el.scrollHeight);
}

function clearEvents() {
  renderedEvents = [];
  omittedEventCount = 0;
  truncatedEventCount = 0;
  newEventsWhilePaused = 0;
  const pill = $id("events_new_pill");
  if (pill) pill.hidden = true;
  $id("events").replaceChildren();
}

function setEventJob(jobId, logPath = null) {
  eventJobId = jobId || null;
  eventJobLogPath = logPath;
  const idButton = $id("event_job_id");
  idButton.textContent = eventJobId || "";
  idButton.hidden = !eventJobId;
  for (const id of ["copy_log_btn", "open_log_folder_btn"]) {
    const button = $id(id);
    button.disabled = !eventJobId;
    button.title = eventJobId ? "" : "No job loaded";
  }
}

function flashButton(button, text, ms = 1500) {
  const original = button.dataset.label || button.textContent;
  button.dataset.label = original;
  button.textContent = text;
  window.clearTimeout(button._flashTimer);
  button._flashTimer = window.setTimeout(() => { button.textContent = original; }, ms);
}

async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch (_error) {
    // Fall back to a hidden textarea (clipboard API blocked or unavailable).
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  const ok = document.execCommand && document.execCommand("copy");
  area.remove();
  if (!ok) throw new Error("Clipboard is unavailable.");
}

async function fullLogLines(jobId) {
  const lines = [];
  let offset = 0;
  for (let guard = 0; guard < 400; guard += 1) {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/events?offset=${offset}&limit=5000`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "The job log could not be read.");
    for (const ev of data.events || []) lines.push(`${ev.timestamp} ${ev.type} ${JSON.stringify(ev.payload)}`);
    if ((data.events || []).length < 5000) break;
    offset = data.next_offset;
  }
  return lines;
}

// Copies the raw lines (not the readable summaries). When the page only holds
// part of the log, the full log is read from the server first.
async function copyLog() {
  const button = $id("copy_log_btn");
  if (!eventJobId) return;
  try {
    let lines = renderedEvents.map((record) => record.raw);
    if (omittedEventCount > 0 || truncatedEventCount > 0) lines = await fullLogLines(eventJobId);
    await writeClipboard(lines.join("\n"));
    flashButton(button, "Copied");
  } catch (_error) {
    flashButton(button, "Couldn't copy", 2500);
  }
}

async function openLogFolder() {
  if (!eventJobId) return;
  let path = eventJobLogPath;
  if (!path) {
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(eventJobId)}`);
      const data = await res.json();
      path = res.ok && data.summary ? data.summary.events_path : null;
    } catch (_error) { path = null; }
  }
  if (!path) {
    $id("stream_feedback").textContent = "The log location for this job is unknown.";
    return;
  }
  await openJobPath(eventJobId, path, "folder", $id("stream_feedback"));
}

async function copyJobId() {
  if (!eventJobId) return;
  const feedback = $id("stream_feedback");
  try {
    await writeClipboard(eventJobId);
    feedback.textContent = "Job ID copied.";
  } catch (_error) {
    feedback.textContent = "Couldn't copy the job ID.";
  }
  window.clearTimeout(feedback._clearTimer);
  feedback._clearTimer = window.setTimeout(() => { feedback.textContent = ""; }, 2000);
}

// Same output as toLocaleTimeString([], { hour12: false }); one shared formatter
// keeps re-rendering 500 rows cheap.
const EVENT_CLOCK_FORMAT = new Intl.DateTimeFormat([], { hour: "numeric", minute: "numeric", second: "numeric", hour12: false });

function eventClock(record) {
  const stamp = record.ev && record.ev.timestamp ? Date.parse(record.ev.timestamp) : record.at;
  const date = new Date(Number.isFinite(stamp) ? stamp : record.at);
  return EVENT_CLOCK_FORMAT.format(date);
}

function buildEventNode(record, latest) {
  if (eventsRawMode) {
    const raw = document.createElement("div");
    raw.className = "ev-raw";
    raw.textContent = record.raw;
    return raw;
  }
  let type = record.ev ? record.ev.type : "info";
  let summary = record.ev ? summarizeEvent(record.ev) : record.raw;
  if (!record.ev) {
    const match = /^(ERROR|INFO|WARNING):\s*/.exec(record.raw);
    if (match) {
      type = match[1].toLowerCase();
      summary = record.raw.slice(match[0].length);
    }
  }
  const row = document.createElement("div");
  row.className = `ev-row t-${type}${latest ? " latest" : ""}`;
  addText(row, "span", eventClock(record), "ev-time");
  addText(row, "span", type, "ev-name");
  const sum = addText(row, "span", summary, "ev-sum");
  sum.title = record.raw;
  return row;
}

function gb(bytes) {
  const value = Number(bytes);
  return Number.isFinite(value) ? `${(value / 1024 ** 3).toFixed(2)} GB` : "";
}

function summarizeEvent(ev) {
  const p = ev.payload || {};
  const parts = [];
  const add = (value) => { if (value !== undefined && value !== null && value !== "" && value !== false) parts.push(String(value)); };
  switch (ev.type) {
    case "job_started": {
      const r = p.request || {};
      if (r.preset_name) add(`preset “${r.preset_name}”`);
      add(`formats ${(r.formats || []).join(", ")}`);
      for (const flag of ["recursive", "mirror_tree", "use_source_dpi", "overwrite", "continue_on_error"]) if (r[flag]) add(flag);
      if (r.workers) add(`workers ${r.workers}`);
      break;
    }
    case "preflight":
      add(p.estimated_execution_mode && `mode ${p.estimated_execution_mode}`);
      add(p.effective_workers !== undefined && `effective_workers ${p.effective_workers}`);
      add(p.largest_input_bytes !== undefined && `largest ${formatBytes(p.largest_input_bytes)}`);
      add(`safeguard ${p.large_file_safeguard_enabled ? "on" : "off"}`);
      add(p.total_files !== undefined && `total_files ${p.total_files}`);
      break;
    case "file_started":
      add(basename(p.input_path));
      add(p.queue_index && `queue ${p.queue_index}/${p.total_files || "?"}`);
      break;
    case "file_stage":
      if (p.stage === "render_progress") {
        add(basename(p.input_path));
        add(`rendering ${Math.round(Number(p.fraction || 0) * 100)}%`);
        break;
      }
      add(p.attempt && `attempt ${p.attempt}${p.attempt_name ? ` ${p.attempt_name}` : ""}`);
      add(p.stage && `${p.stage}${p.target_format || p.format ? ` → ${p.target_format || p.format}` : ""}`);
      if (Array.isArray(p.formats)) add(p.formats.join(", "));
      add(p.size_gb && `${p.size_gb} GB`);
      if (!p.attempt) add(basename(p.input_path));
      add(p.error && `error: ${p.error}`);
      break;
    case "file_completed":
    case "file_failed":
    case "file_skipped":
    case "file_canceled":
      add(basename(p.input_path));
      add(p.status);
      add((p.outputs || []).map((o) => `${o.format} ${o.status}`).join(", "));
      add(p.duration_ms !== undefined && `${(Number(p.duration_ms) / 1000).toFixed(1)}s`);
      add(p.error && `error: ${p.error}`);
      break;
    case "heartbeat":
      add(p.sequence !== undefined && `#${p.sequence}`);
      add(p.status);
      add(p.pending_files !== undefined && `pending ${p.pending_files}`);
      add(p.elapsed_seconds !== undefined && `elapsed ${Number(p.elapsed_seconds).toFixed(1)}s`);
      break;
    case "job_completed":
    case "job_canceled":
    case "job_failed":
      add(p.status);
      add(p.completed_files !== undefined && `${p.completed_files} succeeded`);
      add(p.failed_files !== undefined && `${p.failed_files} failed`);
      add(p.skipped_files !== undefined && `${p.skipped_files} skipped`);
      break;
    default:
      for (const [key, value] of Object.entries(p)) {
        if (key === "message" || value === null || value === undefined || typeof value === "object") continue;
        const text = String(value);
        if (text.length > 80 || /[\\/]/.test(text) && key.endsWith("path")) continue;
        add(`${key} ${text}`);
      }
      if (p.message) add(p.message);
  }
  return parts.join(" · ") || ev.type;
}

function setHeartbeatLabel(text) {
  $id("heartbeat_label").textContent = text;
}

function appendErrorOnce(message, windowMs = 10000) {
  const now = Date.now();
  if (message === lastErrorLine && (now - lastErrorAtMs) < windowMs) {
    return;
  }
  lastErrorLine = message;
  lastErrorAtMs = now;
  appendEvent(`ERROR: ${message}`);
}

function resetProgress() {
  $id("progress_fill").style.strokeDashoffset = "100";
  $id("progress_label").textContent = "0";
  $id("progress_counts").textContent = "0 / 0 files";
  currentRenderFraction = null;
  $id("succeeded_count").textContent = "0";
  $id("failed_count").textContent = "0";
  $id("skipped_count").textContent = "0";
  $id("canceled_count").textContent = "0";
  finishedFiles = [];
  finishedFilesJobId = currentJobId;
  renderFinishedFiles();
  setHeartbeatLabel("heartbeat: waiting");
}

// Lazy preview image; removed quietly when the file has no preview.
function thumbnailImage(path, jobId = null, size = 96) {
  const img = document.createElement("img");
  img.className = "thumb";
  img.alt = "";
  img.loading = "lazy";
  img.decoding = "async";
  img.width = 40;
  img.height = 40;
  const query = new URLSearchParams({ path, size: String(size) });
  if (jobId) query.set("job_id", jobId);
  img.addEventListener("error", () => img.remove());
  img.src = `/api/thumbnail?${query}`;
  return img;
}

function renderFinishedFiles(results = finishedFiles, jobId = finishedFilesJobId) {
  finishedFiles = Array.isArray(results) ? results : [];
  finishedFilesJobId = jobId;
  const list = $id("finished_file_list");
  if (!list) return;
  list.replaceChildren();
  $id("finished_file_count").textContent = String(finishedFiles.length);
  const filter = $id("finished_filter")?.value || "all";
  const visibleFiles = filter === "all" ? finishedFiles : finishedFiles.filter((file) => file.status === filter);
  $id("finished_files_empty_box").hidden = visibleFiles.length > 0;
  $id("finished_files_empty").textContent = finishedFiles.length
    ? "No finished files match this filter."
    : "Exported files appear here as the job runs.";
  for (const button of document.querySelectorAll("#finished_segments button")) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
  }
  $id("copy_failure_report_btn").disabled = !finishedFiles.some((file) => file.status === "failed");
  for (const file of visibleFiles) {
    const item = document.createElement("li");
    item.className = `finished-file-item ${file.status || ""}`;
    const head = document.createElement("div");
    head.className = "btn-row";
    const preview = (file.outputs || []).find((output) => output.status === "written" && /\.(png|jpe?g|tiff?)$/i.test(output.path || ""));
    if (preview && jobId) head.appendChild(thumbnailImage(preview.path, jobId));
    addText(head, "strong", basename(file.input_path) || "Unknown file", "mono");
    const badgeClass = { completed: "completed", failed: "failed", skipped: "skipped", canceled: "canceled" }[file.status] || "";
    addText(head, "span", file.status || "finished", `chip badge ${badgeClass}`);
    item.appendChild(head);
    addText(item, "small", file.input_path || "Input path unavailable", "muted-note mono");
    // The Failed files panel explains these; don't repeat the details here.
    const inFailurePanel = failedFiles.includes(file);
    if (inFailurePanel) {
      appendActionButton(item, "See failure details",
        () => $id("failure_panel").scrollIntoView({ behavior: "smooth", block: "center" }), "ghost see-failure");
    } else if (file.error) {
      addText(item, "small", file.error, "file-error");
      const hint = errorGuidance(file.error);
      if (hint) addText(item, "small", `Possible cause: ${hint}`, "failure-guidance");
    }
    if (!inFailurePanel) for (const warning of file.warnings || []) addText(item, "small", warning, "file-warning");
    for (const output of file.outputs || []) {
      if (!output.path || (inFailurePanel && output.status === "failed")) continue;
      const outputRow = document.createElement("div");
      outputRow.className = "finished-file-output";
      addText(outputRow, "strong", `${output.format || "output"} · ${output.status || "unknown"}`);
      addText(outputRow, "small", output.path);
      if (["written", "skipped"].includes(output.status)) {  // otherwise there is no file to open
        const actions = document.createElement("div");
        actions.className = "actions";
        outputRow.appendChild(actions);
        const feedback = createOpenActionFeedback(outputRow);
        appendActionButton(actions, "Open file", () => openJobPath(jobId, output.path, "file", feedback), "ghost");
        appendActionButton(actions, "Open containing folder", () => openJobPath(jobId, output.path, "folder", feedback), "ghost");
      }
      item.appendChild(outputRow);
    }
    list.appendChild(item);
  }
}

function renderFailures() {
  const panel = $id("failure_panel");
  const list = $id("failure_list");
  list.replaceChildren();
  $id("failure_count").textContent = String(failedFiles.length);
  panel.hidden = failedFiles.length === 0;

  for (const failure of failedFiles) {
    const item = document.createElement("li");
    item.className = "failure-item";

    const file = document.createElement("strong");
    file.className = "failure-file";
    file.textContent = basename(failure.input_path) || "Unknown input file";
    item.appendChild(file);

    const path = document.createElement("span");
    path.className = "failure-path";
    path.textContent = failure.input_path || "Input path unavailable";
    item.appendChild(path);

    const reason = document.createElement("span");
    reason.className = "failure-reason";
    reason.textContent = failure.error || "No error details were recorded.";
    item.appendChild(reason);
    const hint = errorGuidance(failure.error || "");
    if (hint) addText(item, "span", `Possible cause: ${hint}`, "failure-guidance");
    const failedFormats = (failure.outputs || []).filter((output) => output.status === "failed");
    // Formats that failed for the file's own reason share one line.
    const sameReason = (output) => !output.error || output.error === failure.error;
    const shared = failedFormats.filter(sameReason).map((output) => formatLabel(output.format));
    if (shared.length) addText(item, "span", `Not exported: ${shared.join(", ")}`, "failure-reason");
    for (const output of failedFormats.filter((entry) => !sameReason(entry))) {
      const formatError = document.createElement("span");
      formatError.className = "failure-reason";
      formatError.textContent = `${formatLabel(output.format)} failed: ${output.error}`;
      item.appendChild(formatError);
    }
    for (const warning of failure.warnings || []) addText(item, "span", warning, "file-warning");
    list.appendChild(item);
  }
  $id("retry_failed_btn").disabled = failedFiles.length === 0 || !currentJobId;
  $id("open_failed_logs_btn").disabled = !currentJobId;
}

function errorGuidance(message) {
  const text = String(message || "").toLowerCase();
  if (/require: scipy|no module named ['\"]scipy/.test(text)) return "A compositing dependency may be missing. Install the app requirements, then restart it.";
  if (/permissionerror|access is denied|permission denied|winerror 5/.test(text)) return "The input/output folder may be blocked by permissions or a cloud-drive sync lock. Check folder access and retry.";
  if (/no space left|disk full|not enough space/.test(text)) return "The destination drive may be low on free space. Check available space or choose another output folder.";
  if (/timed out|appears stalled|no output\/psd activity/.test(text)) return "The file may need more time or memory. Try the Large Clip Safe preset and close other memory-heavy apps.";
  if (/unsupported|not supported/.test(text)) return "This file may use an artwork feature the current converter cannot preserve. Review the full error and converter limitations.";
  if (/psd-tools is required|no module named ['\"]psd_tools/.test(text)) return "A flattened export dependency may be missing. Install the app requirements, then restart it.";
  return "";
}

function basename(path) {
  if (!path) return "";
  const parts = String(path).split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

function formatElapsedSeconds(ms) {
  if (!Number.isFinite(ms) || ms < 0) return "?";
  return (ms / 1000).toFixed(1);
}

function humanStatusLine(summary) {
  const status = summary.status || "";
  if (["queued", "running", "canceling"].includes(status)) {
    if (status === "canceling") return "Canceling — finishing the current step safely.";
    if (!currentFileState) return "Preparing the job…";
    const elapsed = formatDuration(Date.now() - currentFileState.startedAtMs);
    const stage = currentRenderFraction !== null ? ` · rendering ${Math.round(currentRenderFraction * 100)}%` : "";
    return `Exporting ${basename(currentFileState.inputPath)} (${currentFileState.queueIndex}/${currentFileState.totalFiles}) · ${elapsed} on this file${stage}`;
  }
  const counts = `${summary.completed_files || 0} succeeded, ${summary.failed_files || 0} failed, ${summary.skipped_files || 0} skipped`;
  if (status === "canceled") return `Canceled — ${counts}.`;
  if (status === "interrupted") return `Interrupted — ${counts}. Saved results are available in History.`;
  return `Finished — ${counts}.`;
}

function formatStatusLine(summary) {
  const base =
    `status=${summary.status} total=${summary.total_files} completed=${summary.completed_files} ` +
    `failed=${summary.failed_files} skipped=${summary.skipped_files} canceled=${summary.canceled_files}`;

  const details = [];

  if (lastPreflight) {
    const mode = lastPreflight.estimated_execution_mode || "?";
    const requested = lastPreflight.requested_workers ?? "?";
    const effective = lastPreflight.effective_workers ?? "?";
    const largest = lastPreflight.largest_input_gb ?? "?";
    const safeguard = lastPreflight.large_file_safeguard_enabled ? "on" : "off";
    details.push(`mode=${mode} workers=${requested}->${effective} largest=${largest}GB safeguard=${safeguard}`);
  }

  if (currentFileState) {
    const elapsed = formatElapsedSeconds(Date.now() - currentFileState.startedAtMs);
    const queueIdx = currentFileState.queueIndex ?? "?";
    const queueTotal = currentFileState.totalFiles ?? summary.total_files ?? "?";
    details.push(`active=${basename(currentFileState.inputPath)} (${queueIdx}/${queueTotal}) ${elapsed}s`);
  }

  return details.length > 0 ? `${base} | ${details.join(" | ")}` : base;
}

function updateProgress(summary) {
  $id("succeeded_count").textContent = String(Number(summary.completed_files || 0));
  $id("failed_count").textContent = String(Number(summary.failed_files || 0));
  $id("skipped_count").textContent = String(Number(summary.skipped_files || 0));
  $id("canceled_count").textContent = String(Number(summary.canceled_files || 0));
  const total = Number(summary.total_files || 0);
  const done =
    Number(summary.completed_files || 0) +
    Number(summary.failed_files || 0) +
    Number(summary.skipped_files || 0) +
    Number(summary.canceled_files || 0);
  // Within-file render progress (when the renderer reports it) moves the bar
  // between file completions so long files visibly advance.
  const running = ["queued", "running", "canceling"].includes(summary.status);
  const partial = running && currentFileState && currentRenderFraction !== null ? currentRenderFraction : 0;
  const pct = total > 0 ? Math.min(100, Math.floor(((done + partial) * 100) / total)) : 0;
  $id("progress_fill").style.strokeDashoffset = String(100 - pct);
  $id("progress_label").textContent = String(pct);
  $id("progress_counts").textContent = `${done} / ${total} files`;
  updateRunState(summary, pct, done, total);
}

function formatDuration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return "";
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes}m ${String(Math.floor(seconds % 60)).padStart(2, "0")}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m`;
}

function setDetail(id, text, className = "") {
  const el = $id(id);
  el.textContent = text;
  el.className = `v${className ? ` ${className}` : ""}`;
}

// Header pill, "Now exporting", run details, progress animation and tab title
// all derive from the polled job summary.
function updateRunState(summary, pct, done, total) {
  const status = summary.status || "";
  const running = ["queued", "running", "canceling"].includes(status);
  const started = Date.parse(summary.started_at || summary.created_at || "");
  const finished = Date.parse(summary.finished_at || "");
  runState = {
    status,
    startedAtMs: Number.isFinite(started) ? started : (runState.startedAtMs || Date.now()),
    finishedAtMs: Number.isFinite(finished) ? finished : 0,
    pct, done, total,
    failed: Number(summary.failed_files || 0),
  };
  $id("progress_track").classList.toggle("is-active", running);
  if (lastPreflight) {
    setDetail("rd_mode", lastPreflight.estimated_execution_mode || "–");
    setDetail("rd_workers", `${lastPreflight.requested_workers ?? "?"} → ${lastPreflight.effective_workers ?? "?"}`);
    setDetail("rd_largest", lastPreflight.largest_input_bytes !== undefined ? formatBytes(lastPreflight.largest_input_bytes) : "–");
    setDetail("rd_safeguard", lastPreflight.large_file_safeguard_enabled ? "on" : "off");
  }
  setDetail("rd_total", String(total));
  setDetail("rd_status", historyStatusLabel(status || "idle").toLowerCase(),
    running ? "is-running" : (status === "completed" ? "is-ok" : (["failed", "completed_with_errors", "interrupted"].includes(status) ? "is-fail" : "")));
  if (running) {
    $id("now_label").textContent = currentFileState ? "Now exporting" : "Starting";
    $id("now_file").textContent = currentFileState ? basename(currentFileState.inputPath) : "Preparing files…";
  } else if (status) {
    $id("now_label").textContent = "Finished";
    $id("now_file").textContent = `${done} of ${total} ${total === 1 ? "file" : "files"} processed`;
  }
  if (running && !runTickTimer) runTickTimer = window.setInterval(tickRunState, 1000);
  if (!running && runTickTimer) { window.clearInterval(runTickTimer); runTickTimer = null; }
  tickRunState();
}

function tickRunState() {
  const pill = $id("run_pill");
  const text = $id("run_pill_text");
  const time = $id("run_pill_time");
  const { status } = runState;
  if (!status) { pill.hidden = true; document.title = DEFAULT_TITLE; return; }
  const running = ["queued", "running", "canceling"].includes(status);
  const end = running || !runState.finishedAtMs ? Date.now() : runState.finishedAtMs;
  // Server timestamps have one-second resolution; a sub-second job reads "<1s".
  const elapsed = !running && end - runState.startedAtMs < 1000 ? "<1s" : formatDuration(end - runState.startedAtMs);
  pill.hidden = false;
  pill.className = "run-pill";
  if (running) {
    pill.classList.add("is-running");
    const label = status === "canceling" ? "Canceling" : "Running";
    if (text.textContent !== label) text.textContent = label;
    time.textContent = elapsed ? ` · ${elapsed}` : "";
    document.title = `Exporting ${runState.pct || 0}% · ${DEFAULT_TITLE}`;
    const pending = Math.max(0, (runState.total || 0) - (runState.done || 0));
    $id("progress_meta_right").textContent = `${pending} pending · ${elapsed} elapsed`;
    return;
  }
  time.textContent = "";
  if (status === "canceled") {
    pill.classList.add("is-canceled");
    text.textContent = "Canceled";
  } else if (runState.failed > 0 || ["failed", "completed_with_errors", "interrupted"].includes(status)) {
    pill.classList.add("is-failed");
    text.textContent = status === "interrupted" ? "Interrupted" : `Done · ${runState.failed} failed`;
  } else {
    pill.classList.add("is-done");
    text.textContent = `Done · ${elapsed}`;
  }
  document.title = `${text.textContent} · ${DEFAULT_TITLE}`;
  $id("progress_meta_right").textContent = elapsed ? `${elapsed} total` : "";
}

function selectedFormats() {
  const checks = [...document.querySelectorAll("input[name='format']:checked")];
  return checks.map((c) => c.value);
}

function formatBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) return "unknown";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let amount = bytes;
  let unit = 0;
  while (amount >= 1024 && unit < units.length - 1) { amount /= 1024; unit += 1; }
  return `${amount.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

function addText(parent, tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text == null ? "" : String(text);
  if (className) element.className = className;
  parent.appendChild(element);
  return element;
}

function createOpenActionFeedback(parent) {
  const feedback = document.createElement("small");
  feedback.className = "open-action-feedback";
  feedback.setAttribute("role", "status");
  feedback.setAttribute("aria-live", "polite");
  feedback.hidden = true;
  parent.appendChild(feedback);
  return feedback;
}

async function openJobPath(jobId, path, action = "folder", feedback = null) {
  const targetName = action === "file" ? "file" : "folder";
  if (feedback) {
    feedback.className = "open-action-feedback";
    feedback.setAttribute("role", "status");
    feedback.setAttribute("aria-live", "polite");
    feedback.textContent = `Opening ${targetName}…`;
    feedback.hidden = false;
  }

  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/open-location`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path, action }),
    });
    let data = {};
    try { data = await res.json(); } catch (_) { /* use the HTTP status below */ }
    if (!res.ok) throw new Error(data.error || `Request failed with HTTP ${res.status}.`);

    const message = action === "file"
      ? "Opened in the default application."
      : "Sent a request to open the containing folder in File Explorer.";
    if (feedback) {
      feedback.textContent = message;
    } else {
      appendEvent(`INFO: ${message}`);
    }
  } catch (error) {
    const detail = error && error.message ? error.message : String(error);
    const message = `Could not open ${targetName}: ${detail}`;
    if (feedback) {
      feedback.className = "open-action-feedback is-error";
      feedback.setAttribute("role", "alert");
      feedback.setAttribute("aria-live", "assertive");
      feedback.textContent = message;
    }
    appendErrorOnce(message);
  }
}

async function copyPath(path) {
  try {
    await navigator.clipboard.writeText(path);
    appendEvent(`Copied path: ${path}`);
  } catch (error) {
    appendErrorOnce(`Could not copy the path: ${error && error.message ? error.message : String(error)}`);
  }
}

function renderPreflight(data) {
  const panel = $id("preflight_result");
  const list = $id("preflight_files");
  list.replaceChildren();
  panel.hidden = false;
  const free = data.free_bytes == null ? "unknown" : formatBytes(data.free_bytes);
  const estimate = formatBytes(data.estimated_output_bytes);
  const memory = data.memory || {};
  const availableMemory = memory.available_bytes == null ? "unknown" : formatBytes(memory.available_bytes);
  $id("preflight_stats").hidden = false;
  $id("pf_files").textContent = String(data.file_count ?? 0);
  $id("pf_workers").replaceChildren(document.createTextNode(`${data.effective_workers} `));
  addText($id("pf_workers"), "small", `(req. ${data.requested_workers})`);
  $id("pf_estimate").textContent = estimate;
  $id("pf_disk").textContent = free;
  $id("pf_ram").textContent = availableMemory;
  $id("preflight_summary").textContent = `${data.estimate_note || ""} ${data.memory_note || ""}`.trim();
  const formats = (data.formats || []).map(formatLabel);
  const outputsTotal = (data.files || []).reduce((n, file) => n + (file.outputs || []).length, 0);
  const fileCount = Number(data.file_count || 0);
  const outputText = formats.length === 1
    ? `${outputsTotal} ${formats[0]}`
    : `${outputsTotal} output${outputsTotal === 1 ? "" : "s"} (${formats.join(", ")})`;
  const summaryText = `${fileCount} file${fileCount === 1 ? "" : "s"} → ${outputText} · ~${estimate}`;
  $id("action_summary").textContent = summaryText;
  const issueList = $id("preflight_issues");
  if (issueList && issueList.replaceChildren) issueList.replaceChildren();
  if (Array.isArray(data.issues)) {
    const tone = { error: "preflight-error", warning: "preflight-warning", info: "preflight-info" };
    for (const issue of data.issues) addText(issueList, "li", issue.message, tone[issue.level] || "preflight-info");
  } else {
    if (data.output_root_busy) addText(list, "li", "Another job is using this output folder or an overlapping folder.", "preflight-error");
    if (data.has_collisions) addText(list, "li", `${data.collisions.length} output path collision(s). Change the input selection or enable Mirror tree before starting.`, "preflight-error");
    if (data.estimated_space_sufficient === false) addText(list, "li", "Available free space is below the rough estimate. Output size varies with artwork and compression.", "preflight-warning");
    if (data.large_file_safeguard_enabled) {
      addText(list, "li", `Large-file safeguard reduced workers to ${data.effective_workers} because the largest input is ${formatBytes(data.largest_input_bytes)} and free memory is limited.`, "preflight-warning");
    } else if (data.allow_large_file_parallelism && data.largest_input_bytes >= data.large_clip_threshold_bytes && data.requested_workers > 1) {
      addText(list, "li", `Large-file parallelism is enabled for a ${formatBytes(data.largest_input_bytes)} input. Available RAM is informational; peak conversion use depends on artwork structure.`, "preflight-warning");
    }
  }
  for (const file of data.files || []) {
    const li = document.createElement("li");
    li.className = "preflight-file";
    const line1 = document.createElement("div");
    line1.className = "line1";
    line1.appendChild(thumbnailImage(file.input_path));
    const name = addText(line1, "strong", basename(file.input_path), "fname");
    name.title = file.input_path;
    addText(line1, "span", formatBytes(file.input_bytes), "fsize");
    const badges = document.createElement("span");
    badges.className = "badges";
    for (const output of file.outputs || []) {
      const verb = { will_write: "will write", will_skip: "keep existing", will_replace: "will replace", will_overwrite: "will replace",
        not_applicable: "not made from a PSD" }[output.action] || output.action;
      const tone = output.action === "will_write" ? "ok" : (["will_skip", "not_applicable"].includes(output.action) ? "skip" : "warn");
      addText(badges, "span", `${formatLabel(output.format)} · ${verb}`, `chip ${tone}`);
    }
    line1.appendChild(badges);
    li.appendChild(line1);
    for (const output of file.outputs || []) {
      if (!output.path) continue;
      const target = addText(li, "span", `→ ${shortPath(output.path)}`, "target");
      target.title = output.path;
      if (output.exists && !output.healthy) {
        addText(li, "small", `${formatLabel(output.format)}: existing file is unreadable (${output.health_reason || "unknown reason"}) and will be regenerated unless kept.`, "preflight-warning");
      }
      if (output.exists) {
        const decisionLabel = document.createElement("label");
        decisionLabel.className = "preflight-output-decision";
        decisionLabel.textContent = `${output.format} existing-file choice: `;
        const decision = document.createElement("select");
        decision.dataset.outputAction = "true";
        decision.dataset.outputPath = output.path;
        decision.setAttribute("aria-label", `Existing ${output.format} file choice for ${output.path}`);
        const keep = document.createElement("option"); keep.value = "skip"; keep.textContent = "Keep existing / skip";
        const replace = document.createElement("option"); replace.value = "replace"; replace.textContent = "Replace / regenerate";
        decision.append(keep, replace);
        decision.value = output.action === "will_skip" ? "skip" : "replace";
        decisionLabel.appendChild(decision);
        li.appendChild(decisionLabel);
      }
    }
    list.appendChild(li);
  }
  lastReview = {
    status: data.status || (data.can_start === false ? "blocked" : "ready"),
    issues: Array.isArray(data.issues) ? data.issues : [],
    summaryText,
  };
  if (data.can_start === false) lastReview.status = "blocked";
  updateReadiness();
}

// Badge + Start button state from the latest review, compared against the
// form as it is now ("Out of date" once anything changed since the review).
function updateReadiness() {
  const badge = $id("preflight_badge");
  const start = $id("start_btn");
  if (!badge || !badge.classList) return;
  if (!lastReview) {
    badge.hidden = true;
    start.disabled = false;
    start.title = "";
    return;
  }
  const current = payloadSignature(buildPayload());
  const started = startedReviewSignature !== null && current === startedReviewSignature;
  const outOfDate = lastReviewSignature === null || current !== lastReviewSignature;
  const errors = lastReview.issues.filter((issue) => issue.level === "error");
  const warnings = lastReview.issues.filter((issue) => issue.level === "warning");
  let state = lastReview.status;
  let text = { ready: "Ready to export", warnings: `Ready with ${warnings.length} warning${warnings.length === 1 ? "" : "s"}`, blocked: "Blocked" }[state] || "Reviewed";
  if (started) { state = "stale"; text = "Used for the latest job"; }
  else if (outOfDate) { state = "stale"; text = "Out of date — review again"; }
  badge.className = `readiness is-${state}`;
  $id("preflight_badge_text").textContent = text;
  badge.hidden = false;
  const blocked = !outOfDate && lastReview.status === "blocked";
  start.disabled = blocked;
  start.title = blocked ? (errors[0] ? errors[0].message : "The review found a blocking problem.") : "";
  const summary = $id("action_summary");
  if (blocked) summary.textContent = `Can't start: ${errors[0] ? errors[0].message : "see Preflight review."}`;
  else if (lastReview.summaryText) summary.textContent = lastReview.summaryText + (started ? " · job started" : (outOfDate ? " · out of date" : ""));
  $id("preview_btn").textContent = "Review again";
}

async function previewJob() {
  const payload = buildPayload();
  const signature = payloadSignature(payload);
  const panel = $id("preflight_result");
  panel.hidden = false;
  $id("preflight_summary").textContent = "Checking selected files and planned destinations…";
  $id("preflight_files").replaceChildren();
  $id("preflight_issues").replaceChildren();
  const res = await fetch("/api/jobs/preflight", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    // Missing input, no formats, unreadable folder… : the job cannot start as set up.
    reviewedPayloadSignature = null;
    lastReviewSignature = signature;
    startedReviewSignature = null;
    $id("preflight_stats").hidden = true;
    const message = data.error || "Preflight failed.";
    $id("preflight_summary").textContent = "";
    addText($id("preflight_issues"), "li", message, "preflight-error");
    lastReview = { status: "blocked", issues: [{ level: "error", message }], summaryText: "" };
    updateReadiness();
    return null;
  }
  const current = payloadSignature(buildPayload());
  startedReviewSignature = null;
  lastReviewSignature = signature === current ? signature : null;
  renderPreflight(data);
  reviewedPayloadSignature = lastReviewSignature;
  if (!reviewedPayloadSignature) $id("preflight_summary").textContent += " Settings changed while reviewing. Review again.";
  $id("preview_btn").textContent = "Review again";
  return data;
}

function payloadSignature(payload) {
  const signatureData = { ...payload };
  delete signatureData.output_actions;
  return JSON.stringify(signatureData);
}

function selectedOutputActions() {
  return Object.fromEntries([...document.querySelectorAll("[data-output-action]")]
    .map((select) => [select.dataset.outputPath, select.value]));
}

async function copyFailureReport() {
  const failures = finishedFiles.filter((file) => file.status === "failed");
  if (!failures.length) return;
  const report = failures.map((file) => {
    const formats = (file.outputs || []).filter((output) => output.status === "failed")
      .map((output) => `  ${output.format}: ${output.error || file.error || "No details recorded."}`).join("\n");
    const hint = errorGuidance(file.error || "");
    return `${basename(file.input_path) || "Unknown input"}\n${file.input_path || "Input path unavailable"}\n${file.error || "No error details were recorded."}${formats ? `\n${formats}` : ""}${hint ? `\nPossible cause: ${hint}` : ""}`;
  }).join("\n\n");
  try {
    await navigator.clipboard.writeText(report);
    $id("status_line").textContent = `Copied ${failures.length} failure(s) to the clipboard.`;
  } catch (error) {
    appendErrorOnce("Could not copy the failure report. Check browser clipboard permissions.");
  }
}

function renderHistory(rows) {
  const list = $id("history_list");
  list.replaceChildren();
  $id("job_detail").hidden = true;
  $id("job_detail").replaceChildren();
  if (!rows.length) addText(list, "p", "No saved jobs match this search.", "muted-note");
  for (const job of rows) {
    const item = document.createElement("article");
    item.className = "history-row";
    const line1 = document.createElement("div");
    line1.className = "line1";
    addText(line1, "span", historyStatusLabel(job.status), `chip badge ${job.status || ""}`);
    addText(line1, "span", job.job_id, "jid");
    addText(line1, "span", friendlyDate(job.created_at), "when");
    item.appendChild(line1);
    const counts = document.createElement("div");
    counts.className = "counts";
    addText(counts, "span", `${job.completed_files || 0} succeeded`, "c-ok");
    addText(counts, "span", `${job.failed_files || 0} failed`, "c-fail");
    addText(counts, "span", `${job.skipped_files || 0} skipped`, "c-skip");
    if (Number(job.canceled_files || 0)) addText(counts, "span", `${job.canceled_files} canceled`, "c-cancel");
    item.appendChild(counts);
    const inputPath = job.request && job.request.input_path ? job.request.input_path : "Input path unavailable";
    addText(item, "span", inputPath, "path").title = inputPath;
    const actions = document.createElement("div");
    actions.className = "actions";
    item.appendChild(actions);
    const feedback = createOpenActionFeedback(item);
    const view = document.createElement("button");
    view.type = "button"; view.className = "ghost tall strong"; view.textContent = "View results";
    view.addEventListener("click", () => showJobDetails(job.job_id));
    actions.appendChild(view);
    const open = document.createElement("button");
    open.type = "button"; open.className = "ghost tall"; open.textContent = "Open output folder";
    open.addEventListener("click", () => openJobPath(job.job_id, job.request && job.request.output_path, "folder", feedback));
    actions.appendChild(open);
    const reuse = document.createElement("button");
    reuse.type = "button"; reuse.className = "ghost tall"; reuse.textContent = "Reuse settings";
    reuse.addEventListener("click", () => reuseJobSettings(job));
    actions.appendChild(reuse);
    const runAgain = document.createElement("button");
    runAgain.type = "button"; runAgain.className = "ghost tall"; runAgain.textContent = "Run again";
    runAgain.addEventListener("click", async () => {
      reuseJobSettings(job, true);
      await previewJob();
    });
    actions.appendChild(runAgain);
    list.appendChild(item);
  }
}

function historyStatusLabel(status) {
  return { completed_with_errors: "With errors" }[status] || (status || "unknown").replace(/_/g, " ");
}

function friendlyDate(value) {
  const parsed = Date.parse(value || "");
  if (!Number.isFinite(parsed)) return value || "Unknown date";
  return new Date(parsed).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

async function loadHistory(search = "") {
  const query = new URLSearchParams({ search, limit: "300" });
  const res = await fetch(`/api/jobs?${query}`);
  const data = await res.json();
  if (!res.ok) { appendErrorOnce(data.error || "Job history could not be loaded."); return; }
  latestHistory = data.jobs || [];
  renderHistory(latestHistory);
}

function appendActionButton(parent, label, action, className = "ghost") {
  const button = document.createElement("button");
  button.type = "button"; button.className = className; button.textContent = label;
  button.addEventListener("click", action);
  parent.appendChild(button);
}

async function showJobDetails(jobId) {
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
  const data = await res.json();
  if (!res.ok) { appendErrorOnce(data.error || "Job results could not be loaded."); return; }
  const summary = data.summary || {};
  failedFiles = (data.results || []).filter((file) => file.status === "failed");
  renderFinishedFiles(data.results || [], jobId);
  const detail = $id("job_detail");
  detail.replaceChildren();
  detail.hidden = false;
  const heading = document.createElement("article");
  heading.className = "feature-item";
  addText(heading, "strong", `${summary.status || "unknown"} · ${summary.job_id}`);
  addText(heading, "small", `${summary.completed_files || 0} succeeded · ${summary.failed_files || 0} failed · ${summary.skipped_files || 0} skipped · ${summary.canceled_files || 0} canceled`);
  const summaryActions = document.createElement("div"); summaryActions.className = "actions";
  appendActionButton(summaryActions, "Open job logs", () => openJobPath(jobId, summary.events_path || ""));
  if (summary.request && summary.request.output_path) appendActionButton(summaryActions, "Open output folder", () => openJobPath(jobId, summary.request.output_path));
  if (Number(summary.failed_files || 0) > 0) appendActionButton(summaryActions, "Retry failed files", () => retryFailed(jobId));
  heading.appendChild(summaryActions); detail.appendChild(heading);
  for (const file of data.results || []) {
    const item = document.createElement("article");
    item.className = `feature-item file-outcome ${file.status || ""}`;
    addText(item, "strong", `${file.status || "result"} · ${file.input_path || "Unknown input"}`);
    if (file.error) addText(item, "small", file.error, "file-error");
    for (const output of file.outputs || []) {
      const outcome = document.createElement("div");
      outcome.className = "feature-item";
      addText(outcome, "strong", `${output.format}: ${output.status}`);
      addText(outcome, "small", output.path || "Output path unavailable");
      if (output.error) addText(outcome, "small", output.error, "file-error");
      const outputHint = errorGuidance(output.error || file.error || "");
      if (output.status === "failed" && outputHint) addText(outcome, "small", `Possible cause: ${outputHint}`, "failure-guidance");
      const outputActions = document.createElement("div"); outputActions.className = "actions";
      if (output.path) {
        appendActionButton(outputActions, "Open output folder", () => openJobPath(jobId, output.path));
        appendActionButton(outputActions, "Copy path", () => copyPath(output.path));
      }
      outcome.appendChild(outputActions); item.appendChild(outcome);
    }
    const warningDetails = file.warning_details && file.warning_details.length
      ? file.warning_details
      : (file.warnings || []).map((message) => ({ format: null, message }));
    for (const warning of warningDetails) {
      addText(item, "small", `${warning.format ? `${warning.format}: ` : "Warning: "}${warning.message || ""}`, "file-warning");
    }
    detail.appendChild(item);
  }
  currentJobId = jobId;
  renderFailures();
  detail.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function startMonitoring(jobId) {
  currentJobId = jobId;
  setEventJob(jobId);
  eventsOffset = 0;
  eventsByteOffset = 0;
  try { localStorage.setItem("clip-converter-active-job", jobId); } catch (_error) {}
  $id("reconnect_panel").hidden = true;
  failedFiles = [];
  renderFailures();
  clearEvents();
  resetProgress();
  $id("cancel_btn").disabled = false;
  $id("status_line").textContent = `Job ${jobId} started.`;
  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = window.setInterval(pollJob, POLL_INTERVAL_MS);
  startWatchdog();
  pollJob();
  loadHistory($id("history_search").value);
}

function showReconnectActions(message, jobs) {
  const panel = $id("reconnect_panel");
  const actions = $id("reconnect_actions");
  actions.replaceChildren();
  $id("reconnect_message").textContent = message;
  panel.hidden = false;
  for (const job of jobs) {
    appendActionButton(actions, job.label, () => startMonitoring(job.job_id));
  }
}

async function loadRecoverableJobs() {
  const res = await fetch("/api/jobs/active");
  const data = await res.json();
  if (!res.ok) return;
  const active = data.jobs || [];
  let ownJobId = null;
  try { ownJobId = localStorage.getItem("clip-converter-active-job"); } catch (_error) {}
  if (ownJobId && active.some((job) => job.job_id === ownJobId)) {
    // This browser started the job: reconnect automatically after a reload.
    startMonitoring(ownJobId);
    const others = active.filter((job) => job.job_id !== ownJobId);
    if (others.length) {
      showReconnectActions(`${others.length} other job(s) are also running.`, others.map((job) => ({
        job_id: job.job_id, label: `Reconnect · ${job.job_id} · ${job.status}`,
      })));
    }
    return;
  }
  if (active.length) {
    const jobs = active.map((job) => ({
      job_id: job.job_id,
      label: `Reconnect · ${job.job_id} · ${job.status}`,
    }));
    showReconnectActions(`${active.length} job(s) are still running in this app process. Reconnect to restore live progress.`, jobs);
    return;
  }
  let savedId = null;
  try { savedId = localStorage.getItem("clip-converter-active-job"); } catch (_error) {}
  if (!savedId) return;
  const saved = await fetch(`/api/jobs/${encodeURIComponent(savedId)}`);
  const savedData = await saved.json();
  if (!saved.ok || !savedData.summary) return;
  const status = savedData.summary.status || "unknown";
  if (status === "interrupted") {
    showReconnectActions("The app restarted while this job was running. Recovered file results are available from its saved log.", [
      { job_id: savedId, label: `View recovered results · ${savedId}` },
    ]);
  }
}

async function retryFailed(jobId = currentJobId) {
  if (!jobId) return;
  const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry-failed`, { method: "POST" });
  const data = await res.json();
  if (!res.ok) { appendErrorOnce(data.error || "Failed files could not be retried."); return; }
  appendEvent(`Retrying ${data.retried_files.length} failed file(s) with overwrite disabled.`);
  startMonitoring(data.job.job_id);
}

function reuseJobSettings(job, includePaths = false) {
  const request = job && job.request;
  if (!request) {
    appendErrorOnce("This history entry does not contain the original export settings.");
    return;
  }
  if (includePaths) {
    $id("input_path").value = Array.isArray(request.input_paths) && request.input_paths.length
      ? request.input_paths.join("\n") : (request.input_path || "");
    setCheckboxInput("exports_in_source", request.exports_in_source, false);
    if (!request.exports_in_source) $id("output_path").value = request.output_path || "";
    syncOutputControl();
  }
  const presetName = request.preset_name && presetsCache[request.preset_name]
    ? request.preset_name : DEFAULT_PRESET_NAME;
  $id("preset").value = presetName;
  setFormatSelection(request.formats || ["psd"]);
  setNumberInput("workers", request.workers);
  setNumberInput("jpeg_quality", request.jpeg_quality);
  setNumberInput("dpi", request.dpi);
  setNumberInput("jpeg_max_edge", request.jpeg_max_edge);
  setNumberInput("jpeg_target_kb", request.jpeg_target_kb);
  for (const field of ["use_source_dpi", "blank_psd_preview", "continue_on_error", "allow_large_file_parallelism", "recursive", "mirror_tree"]) {
    setCheckboxInput(field, request[field], field === "continue_on_error" || field === "recursive" || field === "mirror_tree");
  }
  setCheckboxInput("overwrite", false, false);
  reviewedPayloadSignature = null;
  lastPreflight = null;
  lastReview = null;
  startedReviewSignature = null;
  lastReviewSignature = null;
  $id("preflight_result").hidden = true;
  updateReadiness();
  $id("action_summary").textContent = "Start export reviews the job first.";
  renderPresetPanel();
  scheduleSourceInspect(0);
  updateFormatCount();
  autosizeInputPath();
  saveFormState();
  $id("status_line").textContent = includePaths
    ? "Previous settings and paths loaded. Review them and the output choices before starting."
    : "Previous export settings loaded. Choose the input and output paths, then review the job.";
  $id("create-job").scrollIntoView({ behavior: "smooth", block: "start" });
}

const DIAGNOSTIC_CHECK_IDS = ["packages", "converter", "paths", "space"];

function setDiagnosticCheck(id, status, detail = "") {
  const item = $id(`diag_check_${id}`);
  if (!item) return;
  item.dataset.status = status;
  const detailEl = item.querySelector(".check-detail");
  detailEl.textContent = status === "pass" || status === "running" || status === "idle" ? "" : detail;
  item.title = detail;
  // Warnings and failures show one line; click (or Enter) expands the full message.
  const expandable = (status === "warn" || status === "fail") && Boolean(detail);
  item.classList.toggle("expandable", expandable);
  item.classList.remove("expanded");
  if (expandable) {
    item.tabIndex = 0;
    item.setAttribute("role", "button");
    item.setAttribute("aria-expanded", "false");
  } else {
    item.removeAttribute("tabindex");
    item.removeAttribute("role");
    item.removeAttribute("aria-expanded");
  }
}

function toggleDiagnosticCheck(item) {
  if (!item.classList.contains("expandable")) return;
  const expanded = item.classList.toggle("expanded");
  item.setAttribute("aria-expanded", String(expanded));
}

async function runDiagnostics() {
  $id("diagnostics_status").textContent = "Running…";
  DIAGNOSTIC_CHECK_IDS.forEach((id) => setDiagnosticCheck(id, "running"));
  const query = new URLSearchParams({ input_path: $id("input_path").value.trim(), output_path: $id("exports_in_source").checked ? "" : $id("output_path").value });
  const root = $id("diagnostics_result"); root.replaceChildren();
  const checkedAt = () => new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  let res, data;
  try {
    res = await fetch(`/api/diagnostics?${query}`);
    data = await res.json();
  } catch (error) {
    res = { ok: false };
    data = { error: `Diagnostics could not reach the app: ${error.message || error}` };
  }
  $id("diagnostics_details").hidden = false;
  if (!res.ok) {
    DIAGNOSTIC_CHECK_IDS.forEach((id) => setDiagnosticCheck(id, "idle"));
    $id("diagnostics_status").textContent = `Failed · ${checkedAt()}`;
    addText(root, "p", data.error || "Diagnostics failed.", "file-error");
    return;
  }
  const checks = Array.isArray(data.checks) ? data.checks : [];
  for (const check of checks) setDiagnosticCheck(check.id, check.status, check.detail || "");
  const issues = checks.filter((check) => check.status !== "pass").length;
  $id("diagnostics_status").textContent = issues
    ? `${issues} issue${issues === 1 ? "" : "s"} · ${checkedAt()}`
    : `All checks passed · ${checkedAt()}`;
  addText(root, "p", `Python ${data.python_version} · converter ${data.converter.available ? "available" : "missing"}`);
  for (const [name, pkg] of Object.entries(data.packages || {})) addText(root, "p", `${name}: ${pkg.available ? `available (${pkg.version})` : "missing"}`, pkg.available ? "" : "file-error");
  for (const [name, info] of Object.entries(data.paths || {})) {
    for (const path of info.paths || [info]) {
      addText(root, "p", `${name}: ${path.path} · ${path.ok ? (name === "input" ? "readable" : "writable") : "check failed"}`, path.ok ? "" : "file-error");
    }
  }
  if (data.disk) addText(root, "p", data.disk.error ? `Disk check: ${data.disk.error}` : `Free disk space at ${data.disk.path}: ${formatBytes(data.disk.free_bytes)}`);
}

async function loadRetentionSetting() {
  const res = await fetch("/api/settings");
  const data = await res.json();
  if (res.ok) $id("retention_days").value = String(data.retention_days || 180);
}

async function previewRetention() {
  const days = Number($id("retention_days").value || 0);
  const settings = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ retention_days: days }) });
  const saved = await settings.json();
  if (!settings.ok) { appendErrorOnce(saved.error || "Retention period is invalid."); return; }
  const res = await fetch("/api/jobs/retention/preview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ retention_days: days }) });
  const data = await res.json();
  const root = $id("retention_preview"); root.replaceChildren();
  if (!res.ok) { addText(root, "p", data.error || "Retention preview failed.", "file-error"); return; }
  addText(root, "p", `${data.count} eligible job log(s), ${formatBytes(data.bytes)} total. No files have been deleted.`);
  for (const job of data.jobs || []) {
    const item = document.createElement("label"); item.className = "feature-item";
    const check = document.createElement("input"); check.type = "checkbox"; check.value = job.job_id; check.className = "retention-choice";
    item.appendChild(check); item.appendChild(document.createTextNode(` ${job.job_id} · ${job.status} · ${job.finished_at} · ${formatBytes(job.bytes)}`));
    root.appendChild(item);
  }
  $id("retention_delete_btn").hidden = !(data.jobs || []).length;
}

async function deleteSelectedLogs() {
  const selected = [...document.querySelectorAll(".retention-choice:checked")].map((check) => check.value);
  if (!selected.length) { appendErrorOnce("Select one or more eligible job logs first."); return; }
  const days = Number($id("retention_days").value || 0);
  if (!window.confirm(`Delete ${selected.length} selected job log folder(s)? Exported artwork will not be deleted.`)) return;
  const res = await fetch("/api/jobs/retention/delete", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ confirm: true, retention_days: days, job_ids: selected }),
  });
  const data = await res.json();
  if (!res.ok) { appendErrorOnce(data.error || "Job logs could not be deleted."); return; }
  appendEvent(`Deleted ${data.deleted.length} selected job log folder(s).`);
  if (data.errors.length) appendErrorOnce(data.errors.map((item) => `${item.job_id}: ${item.error}`).join("; "));
  await previewRetention();
  await loadHistory($id("history_search").value);
}

function parseInputPaths(value) {
  const lines = String(value || "")
    .split(/\r?\n/)
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
  const seen = new Set();
  const unique = [];
  for (const item of lines) {
    const key = item.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push(item);
  }
  return unique;
}

function formatLabel(fmt) {
  return { psd: "PSD", psb: "PSB", flat_psd: "Flat PSD", png: "PNG", tiff: "TIFF", jpeg: "JPEG", pdf: "PDF" }[fmt]
    || String(fmt || "").toUpperCase();
}

function shortPath(path) {
  const parts = String(path || "").split(/[\\/]/).filter(Boolean);
  return parts.length > 5 ? `…/${parts.slice(-5).join("/")}` : String(path || "");
}

function renderFormatChecks() {
  const root = $id("formats");
  root.replaceChildren();
  for (const fmt of FORMAT_OPTIONS) {
    const label = document.createElement("label");
    label.className = "format-tile";
    const input = document.createElement("input");
    input.type = "checkbox"; input.name = "format"; input.value = fmt; input.checked = fmt === "psd";
    label.appendChild(input);
    addText(label, "span", formatLabel(fmt), "fmt");
    root.appendChild(label);
  }
  updateFormatCount();
}

function updateFormatCount() {
  const count = selectedFormats().length;
  $id("formats_count").textContent = `${count} selected`;
}


function selectedPresetKey() {
  return ($id("preset").value || "").trim() || DEFAULT_PRESET_NAME;
}

function presetDisplayName(name) {
  const builtInLabels = {
    psd_only: "PSD Only",
    preview_bundle: "Preview Bundle",
    print_bundle: "Print Bundle",
    large_clip_safe: "Large Clip Safe",
    email_jpeg: "Email JPEG",
  };
  return builtInLabels[name] || name;
}

function normalizedPresetSettings(settings) {
  const value = settings || {};
  return {
    formats: [...(Array.isArray(value.formats) ? value.formats : ["psd"])].map((format) => String(format).toLowerCase()).sort(),
    workers: value.workers === null || value.workers === undefined || value.workers === "" ? null : Number(value.workers),
    jpeg_quality: Number(value.jpeg_quality ?? 90),
    dpi: Number(value.dpi ?? 300),
    use_source_dpi: value.use_source_dpi === true,
    overwrite: value.overwrite === true,
    blank_psd_preview: value.blank_psd_preview === true,
    layered_psd: value.layered_psd !== false,
    continue_on_error: value.continue_on_error !== false,
    allow_large_file_parallelism: value.allow_large_file_parallelism === true,
    recursive: value.recursive !== false,
    mirror_tree: value.mirror_tree !== false,
    jpeg_max_edge: Number(value.jpeg_max_edge) > 0 ? Number(value.jpeg_max_edge) : null,
    jpeg_target_kb: Number(value.jpeg_target_kb) > 0 ? Number(value.jpeg_target_kb) : null,
  };
}

function currentFormPresetSettings() {
  const base = presetOrDefault();
  const workersText = $id("workers").value.trim();
  const qualityText = $id("jpeg_quality").value.trim();
  const dpiText = $id("dpi").value.trim();
  return normalizedPresetSettings({
    formats: selectedFormats(),
    workers: workersText ? Number(workersText) : (base.workers ?? null),
    jpeg_quality: qualityText ? Number(qualityText) : (base.jpeg_quality ?? 90),
    dpi: dpiText ? Number(dpiText) : (base.dpi ?? 300),
    use_source_dpi: $id("use_source_dpi").checked,
    overwrite: $id("overwrite").checked,
    blank_psd_preview: $id("blank_psd_preview").checked,
    layered_psd: true,
    continue_on_error: $id("continue_on_error").checked,
    allow_large_file_parallelism: $id("allow_large_file_parallelism").checked,
    recursive: $id("recursive").checked,
    mirror_tree: $id("mirror_tree").checked,
    jpeg_max_edge: $id("jpeg_max_edge").value.trim(),
    jpeg_target_kb: $id("jpeg_target_kb").value.trim(),
  });
}

function presetSettingsSummary(settings) {
  const preset = normalizedPresetSettings(settings);
  const formats = preset.formats.map((format) => format.replace(/_/g, " ").toUpperCase()).join(", ");
  const workerLabel = preset.workers === null ? "automatic workers" : `${preset.workers} worker(s)`;
  const dpiLabel = preset.use_source_dpi ? "source DPI" : `${preset.dpi} DPI`;
  const summary = [`Outputs: ${formats}`, workerLabel, dpiLabel];
  if (preset.formats.includes("jpeg")) summary.push(`JPEG quality ${preset.jpeg_quality}`);
  if (preset.formats.includes("jpeg") && preset.jpeg_max_edge) summary.push(`long edge ≤ ${preset.jpeg_max_edge} px`);
  if (preset.formats.includes("jpeg") && preset.jpeg_target_kb) summary.push(`≤ ${preset.jpeg_target_kb} KB`);
  if (preset.recursive) summary.push("recursive folders");
  if (preset.mirror_tree) summary.push("mirrored output folders");
  return summary.join(" · ");
}

function renderPresetWarnings() {
  const warnings = [];
  if ($id("overwrite").checked) warnings.push("Overwrite is ON. Existing output files may be replaced.");
  if ($id("allow_large_file_parallelism").checked) warnings.push("Large-file parallelism is ON. This increases memory use and crash risk.");
  const box = $id("preset_warnings");
  box.textContent = warnings.join(" ");
  box.hidden = warnings.length === 0;
}

function renderPresetPanel() {
  const key = selectedPresetKey();
  const preset = presetsCache[key] || presetsCache[DEFAULT_PRESET_NAME] || {};
  const custom = Boolean(presetsCache[key]) && !builtInPresetNames.has(key);
  const description = preset.description || (custom ? "Custom export settings." : "Built-in export settings.");
  $id("preset_description").textContent = `${builtInPresetNames.has(key) ? "Built-in · " : "Custom · "}${description}`;
  $id("preset_summary").textContent = presetSettingsSummary(preset);
  const dirty = JSON.stringify(currentFormPresetSettings()) !== JSON.stringify(normalizedPresetSettings(preset));
  $id("preset_dirty").hidden = !dirty;
  $id("preset_edit_btn").disabled = !custom;
  $id("preset_delete_btn").hidden = !custom;
  renderPresetWarnings();
}

function setPresetFeedback(message, isError = false) {
  const feedback = $id("preset_feedback");
  feedback.textContent = message;
  feedback.classList.toggle("file-error", isError);
  feedback.hidden = !message;
}

async function loadPresets(selectedName = null) {
  const res = await fetch("/api/presets");
  const data = await res.json();
  const presets = data.presets || {};
  presetsCache = presets;
  builtInPresetNames = new Set(data.built_in_names || ["psd_only", "preview_bundle", "print_bundle", "large_clip_safe", "email_jpeg"]);
  const select = $id("preset");
  select.replaceChildren();
  const defaultOption = document.createElement("option");
  defaultOption.value = "";
  defaultOption.textContent = `Default: ${presetDisplayName(DEFAULT_PRESET_NAME)}`;
  select.appendChild(defaultOption);
  for (const name of Object.keys(presets)) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = presetDisplayName(name);
    select.appendChild(opt);
  }
  select.value = selectedName && presets[selectedName] ? selectedName : "";
  applyPresetToForm();
}

function presetOrDefault() {
  const selected = ($id("preset").value || "").trim();
  const fallback = presetsCache[DEFAULT_PRESET_NAME] || {};
  if (!selected) return fallback;
  return presetsCache[selected] || fallback;
}

function setFormatSelection(formats) {
  const desired = new Set(Array.isArray(formats) ? formats.map((fmt) => String(fmt).toLowerCase()) : ["psd"]);
  const checks = [...document.querySelectorAll("input[name='format']")];
  for (const check of checks) {
    check.checked = desired.has(String(check.value).toLowerCase());
  }
  if ([...checks].every((check) => !check.checked)) {
    const psd = checks.find((check) => String(check.value).toLowerCase() === "psd");
    if (psd) psd.checked = true;
  }
}

function setNumberInput(inputId, value) {
  const input = $id(inputId);
  if (value === null || value === undefined || value === "") {
    input.value = "";
    return;
  }
  input.value = String(value);
}

function setCheckboxInput(inputId, value, fallback) {
  const input = $id(inputId);
  if (typeof value === "boolean") {
    input.checked = value;
    return;
  }
  input.checked = Boolean(fallback);
}

function applyPresetToForm() {
  const preset = presetOrDefault();
  setFormatSelection(preset.formats || ["psd"]);
  setNumberInput("workers", preset.workers);
  setNumberInput("jpeg_quality", preset.jpeg_quality ?? 90);
  setNumberInput("dpi", preset.dpi ?? 300);
  setNumberInput("jpeg_max_edge", preset.jpeg_max_edge);
  setNumberInput("jpeg_target_kb", preset.jpeg_target_kb);

  setCheckboxInput("overwrite", preset.overwrite, false);
  setCheckboxInput("use_source_dpi", preset.use_source_dpi, false);
  setCheckboxInput("blank_psd_preview", preset.blank_psd_preview, false);
  setCheckboxInput("continue_on_error", preset.continue_on_error, true);
  setCheckboxInput("allow_large_file_parallelism", preset.allow_large_file_parallelism, false);
  setCheckboxInput("recursive", preset.recursive, true);
  setCheckboxInput("mirror_tree", preset.mirror_tree, true);

  syncDpiControl();
  updateFormatCount();
  renderPresetPanel();
  saveFormState();
}

function openPresetDialog(mode) {
  presetDialogMode = mode;
  presetDialogOriginalName = mode === "edit" ? selectedPresetKey() : null;
  const selected = presetsCache[selectedPresetKey()] || presetsCache[DEFAULT_PRESET_NAME] || {};
  const nameInput = $id("preset_dialog_name");
  const descriptionInput = $id("preset_dialog_description");
  const title = $id("preset_dialog_title");
  const help = $id("preset_dialog_help");
  const save = $id("preset_dialog_save");
  const warning = $id("preset_dialog_warning");
  const risky = [];
  if ($id("overwrite").checked) risky.push("Overwrite is enabled; existing files may be replaced.");
  if ($id("allow_large_file_parallelism").checked) risky.push("Large-file parallelism is enabled; memory use and crash risk are higher.");
  warning.textContent = risky.join(" ");
  warning.hidden = risky.length === 0;

  if (mode === "edit") {
    title.textContent = "Edit custom preset";
    help.textContent = "Save the current form settings and update this preset's name or description.";
    nameInput.value = selectedPresetKey();
    descriptionInput.value = selected.description || "";
    save.textContent = "Save changes";
  } else if (mode === "duplicate") {
    title.textContent = "Duplicate preset";
    help.textContent = "Create a separate custom preset using the current form settings.";
    nameInput.value = `${presetDisplayName(selectedPresetKey())} Copy`;
    descriptionInput.value = selected.description || "";
    save.textContent = "Create duplicate";
  } else {
    title.textContent = "Save current settings as a preset";
    help.textContent = "Input and output folders are not saved with a preset.";
    nameInput.value = "";
    descriptionInput.value = "";
    save.textContent = "Save preset";
  }
  $id("preset_dialog").showModal();
  nameInput.focus();
}

async function submitPresetDialog(event) {
  event.preventDefault();
  const name = $id("preset_dialog_name").value.trim();
  const description = $id("preset_dialog_description").value.trim();
  const settings = currentFormPresetSettings();
  const payload = { name, description, settings };
  const url = presetDialogMode === "edit"
    ? `/api/presets/${encodeURIComponent(presetDialogOriginalName)}`
    : "/api/presets";
  const method = presetDialogMode === "edit" ? "PUT" : "POST";
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    setPresetFeedback(data.error || "Preset could not be saved.", true);
    return;
  }
  $id("preset_dialog").close();
  setPresetFeedback(`Preset “${name}” saved.`);
  await loadPresets(name);
}

async function deleteSelectedPreset() {
  const name = selectedPresetKey();
  if (builtInPresetNames.has(name)) return;
  if (!window.confirm(`Delete the custom preset “${name}”? This will not delete any exported files.`)) return;
  const res = await fetch(`/api/presets/${encodeURIComponent(name)}`, { method: "DELETE" });
  const data = await res.json();
  if (!res.ok) {
    setPresetFeedback(data.error || "Preset could not be deleted.", true);
    return;
  }
  setPresetFeedback(`Preset “${name}” deleted.`);
  await loadPresets();
}

let browseInFlight = false;

function setBrowseFeedback(message, isError = false) {
  const feedback = $id("browse_feedback");
  feedback.textContent = message;
  feedback.hidden = !message;
  feedback.classList.toggle("file-error", isError);
}

async function browsePath(target, kind, destinationId = null) {
  if (browseInFlight) return;
  browseInFlight = true;
  const buttons = ["browse_input_file", "browse_input_folder", "browse_output_folder", "set_default_output_browse"].map($id);
  buttons.forEach((button) => { button.disabled = true; });
  setBrowseFeedback(`Opening ${kind === "file" ? "file" : "folder"} picker… Choose a path or Cancel in the Windows dialog.`);
  const endpoint = `/api/browse/${target}`;
  const inputId = destinationId || (target === "input" ? "input_path" : "output_path");
  const multiple = target === "input" && kind === "file";

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, multiple }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Browse action failed.");
    }

    if (data.canceled) {
      setBrowseFeedback("Selection canceled. Existing paths were kept.");
      return;
    }
    let selected = "";
    if (target === "input" && kind === "file" && Array.isArray(data.paths) && data.paths.length > 0) {
      selected = data.paths.join("\n");
    } else if (data.path) {
      selected = data.path;
    }
    if (selected) {
      $id(inputId).value = selected;
      $id(inputId).dispatchEvent(new Event("input", { bubbles: true }));
      setBrowseFeedback("Selected path added. Review the job before starting.");
    } else {
      setBrowseFeedback("No path selected. Existing paths were kept.");
    }
  } catch (error) {
    const message = `Browse failed: ${error && error.message ? error.message : String(error)}`;
    setBrowseFeedback(message, true);
    appendErrorOnce(message);
  } finally {
    browseInFlight = false;
    buttons.forEach((button) => { button.disabled = false; });
    syncOutputControl();
  }
}

function syncOutputControl() {
  const inSource = $id("exports_in_source").checked;
  $id("output_path").disabled = inSource;
  $id("browse_output_folder").disabled = inSource || browseInFlight;
}

function syncDpiControl() {
  const useSourceDpi = $id("use_source_dpi");
  const dpiInput = $id("dpi");
  if (!useSourceDpi || !dpiInput) {
    return;
  }

  const lockDpi = Boolean(useSourceDpi.checked);
  dpiInput.disabled = lockDpi;
  $id("dpi_note").hidden = !lockDpi;
  if (lockDpi) {
    dpiInput.title = "Disabled because 'use source dpi' is enabled.";
  } else {
    dpiInput.title = "";
  }
}

const PERSISTED_CHECKBOXES = ["overwrite", "use_source_dpi", "blank_psd_preview", "continue_on_error",
  "allow_large_file_parallelism", "recursive", "mirror_tree", "exports_in_source"];

// Paths and settings survive a page reload (refresh, browser tab sleeping,
// app restart). Stored only in this browser.
let formStateReady = false;  // don't overwrite saved state while the page initializes

function saveFormState() {
  if (!formStateReady) return;
  const state = {
    input_path: $id("input_path").value,
    output_path: $id("output_path").value,
    preset: $id("preset").value,
    formats: selectedFormats(),
    workers: $id("workers").value,
    jpeg_quality: $id("jpeg_quality").value,
    dpi: $id("dpi").value,
    jpeg_max_edge: $id("jpeg_max_edge").value,
    jpeg_target_kb: $id("jpeg_target_kb").value,
  };
  for (const id of PERSISTED_CHECKBOXES) state[id] = $id(id).checked;
  try { localStorage.setItem(FORM_STATE_KEY, JSON.stringify(state)); } catch (_error) {}
}

function restoreFormState() {
  let state = null;
  try { state = JSON.parse(localStorage.getItem(FORM_STATE_KEY) || "null"); } catch (_error) { state = null; }
  if (!state || typeof state !== "object") return false;
  if (typeof state.preset === "string" && [...$id("preset").options].some((option) => option.value === state.preset)) {
    $id("preset").value = state.preset;
  }
  if (typeof state.input_path === "string") $id("input_path").value = state.input_path;
  if (typeof state.output_path === "string") $id("output_path").value = state.output_path;
  if (Array.isArray(state.formats) && state.formats.length) setFormatSelection(state.formats);
  for (const id of ["workers", "jpeg_quality", "dpi", "jpeg_max_edge", "jpeg_target_kb"]) if (typeof state[id] === "string") $id(id).value = state[id];
  for (const id of PERSISTED_CHECKBOXES) if (typeof state[id] === "boolean") $id(id).checked = state[id];
  syncDpiControl();
  syncOutputControl();
  updateFormatCount();
  autosizeInputPath();
  renderPresetPanel();
  return true;
}

function autosizeInputPath() {
  const field = $id("input_path");
  field.rows = Math.min(6, Math.max(1, field.value.split(/\r?\n/).length));
}

function buildPayload() {
  const resolvedInputPaths = parseInputPaths($id("input_path").value);
  const payload = {
    input_path: resolvedInputPaths[0] || $id("input_path").value.trim(),
    input_paths: resolvedInputPaths.length > 1 ? resolvedInputPaths : null,
    output_path: $id("exports_in_source").checked ? "" : $id("output_path").value.trim(),
    exports_in_source: $id("exports_in_source").checked,
    preset: $id("preset").value || null,
    formats: selectedFormats(),
    workers: $id("workers").value || null,
    jpeg_quality: $id("jpeg_quality").value || null,
    dpi: $id("dpi").value || null,
    // Empty means "no limit" (0), so the form wins over the preset's value.
    jpeg_max_edge: Number($id("jpeg_max_edge").value) || 0,
    jpeg_target_kb: Number($id("jpeg_target_kb").value) || 0,
    overwrite: $id("overwrite").checked,
    use_source_dpi: $id("use_source_dpi").checked,
    blank_psd_preview: $id("blank_psd_preview").checked,
    layered_psd: true,
    continue_on_error: $id("continue_on_error").checked,
    allow_large_file_parallelism: $id("allow_large_file_parallelism").checked,
    recursive: $id("recursive").checked,
    mirror_tree: $id("mirror_tree").checked,
  };
  return payload;
}

function stopWatchdog() {
  if (watchdogTimer) {
    window.clearInterval(watchdogTimer);
    watchdogTimer = null;
  }
}

function runWatchdog() {
  if (!currentJobId) return;

  const now = Date.now();
  if (lastPollSuccessAtMs > 0 && (now - lastPollSuccessAtMs) > WATCHDOG_POLL_STALL_MS && !pollInFlight) {
    watchdogPollRetryCount += 1;
    appendErrorOnce("Watchdog: status polling stalled. Retrying.", 180000);

    if (watchdogPollRetryCount >= WATCHDOG_MAX_POLL_RETRIES) {
      stopPollingWithMessage("Lost connection to local server during this job. Reload the page and reconnect to continue monitoring.");
      return;
    }

    pollJob();
    return;
  }

  const pollHealthy = lastPollSuccessAtMs > 0 && (now - lastPollSuccessAtMs) <= (WATCHDOG_POLL_STALL_MS * 1.5);
  if (pollHealthy && lastKnownJobStatus === "running" && lastHeartbeatAtMs > 0 && (now - lastHeartbeatAtMs) > WATCHDOG_HEARTBEAT_STALL_MS) {
    const staleSeconds = Math.floor((now - lastHeartbeatAtMs) / 1000);
    setHeartbeatLabel(`heartbeat: stale (${staleSeconds}s)`);
    appendErrorOnce(`Watchdog: no heartbeat for ${staleSeconds}s. Job may be busy or stalled.`, 240000);
  }
}

function startWatchdog() {
  stopWatchdog();
  watchdogTimer = window.setInterval(runWatchdog, WATCHDOG_INTERVAL_MS);
}

function stopPollingWithMessage(message) {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
  stopWatchdog();
  pollInFlight = false;
  watchdogPollRetryCount = 0;
  $id("cancel_btn").disabled = true;
  $id("status_line").textContent = message;
  if (message) {
    appendEvent(`INFO: ${message}`);
  }
  currentJobId = null;
}

function handleHeartbeatEvent(event) {
  const payload = event.payload || {};
  const parsedTs = Date.parse(event.timestamp || "");
  lastHeartbeatAtMs = Number.isFinite(parsedTs) ? parsedTs : Date.now();

  if (payload.sequence !== undefined && payload.sequence !== null) {
    lastHeartbeatSequence = payload.sequence;
  }

  const heartbeatStatus = payload.status || lastKnownJobStatus || "running";
  const pending = Number(payload.pending_files);
  const elapsed = Number(payload.elapsed_seconds);
  const pendingText = Number.isFinite(pending) ? `${pending}` : "?";
  const elapsedText = Number.isFinite(elapsed) ? elapsed.toFixed(1) : "?";
  const sequenceText = lastHeartbeatSequence !== null ? `${lastHeartbeatSequence}` : "?";

  setHeartbeatLabel(`heartbeat #${sequenceText} · ${elapsedText}s`);
  $id("heartbeat_label").title = `status=${heartbeatStatus} pending=${pendingText} elapsed=${elapsedText}s`;
}

async function startJob() {
  let payload = buildPayload();
  const signature = payloadSignature(payload);
  if (signature !== reviewedPayloadSignature) {
    // Review automatically, then start straight away unless the review found
    // something that needs a decision.
    $id("action_summary").textContent = "Reviewing the job…";
    const review = await previewJob();
    if (!review || !reviewedPayloadSignature) return;
    const existing = (review.files || []).reduce(
      (n, file) => n + (file.outputs || []).filter((output) => output.exists).length, 0);
    if (!review.can_start) {
      $id("action_summary").textContent = "The review found a problem — see Preflight review.";
      return;
    }
    if (existing > 0 || review.estimated_space_sufficient === false) {
      $id("action_summary").textContent = existing > 0
        ? `${existing} output(s) already exist. Choose Keep or Replace in Preflight review, then press Start export again.`
        : "Free disk space looks low. Check Preflight review, then press Start export again.";
      $id("preflight_result").scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }
    payload = buildPayload();
  }
  payload.output_actions = selectedOutputActions();
  if (!payload.formats || payload.formats.length === 0) {
    appendErrorOnce("Select at least one output format before starting the job.");
    return;
  }
  const riskWarnings = [];
  if (payload.overwrite) riskWarnings.push("Overwrite is enabled and may replace existing files.");
  if (payload.allow_large_file_parallelism) riskWarnings.push("Large-file parallelism is enabled and increases memory use and crash risk.");
  const selectedReplacements = Object.values(payload.output_actions || {}).filter((action) => action === "replace").length;
  if (selectedReplacements > 0 && !payload.overwrite) riskWarnings.push(`${selectedReplacements} existing output(s) are marked for replacement or regeneration.`);
  if (riskWarnings.length && !window.confirm(`${riskWarnings.join("\n")}\n\nStart this job anyway?`)) return;
  clearEvents();
  currentJobId = null;
  eventsOffset = 0;
  eventsByteOffset = 0;
  lastKnownJobStatus = "";
  lastHeartbeatAtMs = 0;
  lastHeartbeatSequence = null;
  lastPollSuccessAtMs = Date.now();
  watchdogPollRetryCount = 0;
  currentFileState = null;
  lastPreflight = null;
  failedFiles = [];
  renderFailures();
  resetProgress();
  syncDpiControl();

  const res = await fetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    appendErrorOnce(data.error || "Unable to create job.");
    return;
  }

  currentJobId = data.job.job_id;
  // A finished job changes what exists on disk, so the next start reviews again.
  reviewedPayloadSignature = null;
  lastReviewSignature = null;
  startedReviewSignature = payloadSignature(payload);
  updateReadiness();
  setEventJob(currentJobId, data.job.events_path || null);
  notifyWatchJobId = currentJobId;
  finishedFilesJobId = currentJobId;
  try { localStorage.setItem("clip-converter-active-job", currentJobId); } catch (_error) {}
  $id("cancel_btn").disabled = false;
  renderFailures();
  $id("status_line").textContent = `Job ${currentJobId} started.`;
  loadHistory($id("history_search").value);

  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = window.setInterval(pollJob, POLL_INTERVAL_MS);
  startWatchdog();
  await pollJob();
}

async function pollJob() {
  if (!currentJobId || pollInFlight) return;
  pollInFlight = true;

  try {
    const statusRes = await fetch(`/api/jobs/${currentJobId}`);
    const statusData = await statusRes.json();
    if (!statusRes.ok) {
      const message = statusData.error || "Job fetch failed.";
      if (statusRes.status === 404) {
        stopPollingWithMessage(`Job ${currentJobId} is no longer active on this server (it may have been interrupted by a restart).`);
        return;
      }
      stopPollingWithMessage(`Polling stopped: ${message}`);
      return;
    }

    lastPollSuccessAtMs = Date.now();
    watchdogPollRetryCount = 0;
    const s = statusData.summary;
    lastKnownJobStatus = s.status || "";
    if (eventJobId === currentJobId && s.events_path) eventJobLogPath = s.events_path;
    if (["queued", "running", "canceling"].includes(s.status)) notifyWatchJobId = currentJobId;

    const eventsRes = await fetch(`/api/jobs/${currentJobId}/events?offset=${eventsOffset}&byte_offset=${eventsByteOffset}&limit=200`);
    const eventsData = await eventsRes.json();
    if (eventsRes.ok) {
      for (const ev of eventsData.events || []) {
        if (ev.type === "heartbeat") {
          handleHeartbeatEvent(ev);
          continue;
        }
        if (ev.type === "preflight") {
          lastPreflight = ev.payload || {};
        }
        if (ev.type === "file_stage" && (ev.payload || {}).stage === "render_progress") {
          currentRenderFraction = Math.max(0, Math.min(1, Number(ev.payload.fraction || 0)));
          continue;  // progress ticks update the bar, not the event log
        }
        if (ev.type === "file_started") {
          currentRenderFraction = null;
          const payload = ev.payload || {};
          const startedAt = Date.parse(ev.timestamp || "");
          currentFileState = {
            inputPath: payload.input_path || "",
            queueIndex: Number(payload.queue_index || 0) || "?",
            totalFiles: Number(payload.total_files || s.total_files || 0) || "?",
            startedAtMs: Number.isFinite(startedAt) ? startedAt : Date.now(),
          };
        }
        if (["file_completed", "file_failed", "file_canceled", "file_skipped"].includes(ev.type)) {
          const payload = ev.payload || {};
          finishedFiles.push(payload);
          if (ev.type === "file_failed") failedFiles.push(payload);
          // The panel is reset before the server assigns the job id; bind the
          // live id here so Open file / Open containing folder work during a run.
          renderFinishedFiles(finishedFiles, currentJobId || finishedFilesJobId);
          if (ev.type === "file_failed") {
            renderFailures();
            if (failedFiles.length === 1) {
              $id("failure_panel").scrollIntoView({ behavior: "smooth", block: "center" });
            }
          }
          if (currentFileState && currentFileState.inputPath === payload.input_path) {
            currentFileState = null;
            currentRenderFraction = null;
          }
        }
        appendEvent(`${ev.timestamp} ${ev.type} ${JSON.stringify(ev.payload)}`, ev);
      }
      eventsOffset = eventsData.next_offset ?? eventsOffset;
      eventsByteOffset = eventsData.next_byte_offset ?? eventsByteOffset;
    } else if (eventsRes.status !== 404) {
      appendErrorOnce(eventsData.error || "Job events fetch failed.");
    }

    const statusLine = $id("status_line");
    statusLine.title = formatStatusLine(s);
    statusLine.textContent = humanStatusLine(s);
    updateProgress(s);

    if (["completed", "completed_with_errors", "canceled", "failed", "interrupted"].includes(s.status)
        && (eventsRes.status === 404 || (eventsRes.ok && (eventsData.events || []).length < 200))) {
      try {
        if (localStorage.getItem("clip-converter-active-job") === currentJobId) localStorage.removeItem("clip-converter-active-job");
      } catch (_error) {}
      if (notifyWatchJobId === currentJobId) {
        notifyWatchJobId = null;
        notifyJobFinished(s);
        loadHistory($id("history_search").value);  // show the final status, not "running"
      }
      $id("cancel_btn").disabled = true;
      if (pollTimer) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
      stopWatchdog();
    }
  } catch (error) {
    appendErrorOnce(`Unexpected polling error: ${error && error.message ? error.message : String(error)}`);
  } finally {
    pollInFlight = false;
  }
}

async function cancelJob() {
  if (!currentJobId) return;
  await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
  appendEvent("Cancel requested. Rendering stops at the next layer; an active image encoder or layered PSD write finishes first.");
}

// ---- Drag and drop anywhere on the page. Browsers hide dropped files' full paths.
// In the app window, desktop.py receives them and calls addDroppedPaths.
const DROP_PATH_HINT = "This browser doesn't share where dropped files are stored. Use Add files or Add folder instead. Dropping files works in the app window.";
const DROP_NOTHING = "Nothing usable was dropped. Drop files, folders, or a path copied from File Explorer.";

function addDroppedPaths(paths) {
  const input = $id("input_path");
  if (!paths.length) { setBrowseFeedback(DROP_NOTHING, true); return; }
  input.value = paths.join("\n");
  input.dispatchEvent(new Event("input", { bubbles: true }));
  setBrowseFeedback(`Added ${paths.length} dropped ${paths.length === 1 ? "item" : "items"}. Review the job before starting.`);
  input.closest(".path-field").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function droppedPaths(dataTransfer) {
  const files = [...(dataTransfer.files || [])];
  const full = files.map((file) => file.pywebviewFullPath || file.path || "").filter(Boolean);
  if (files.length && full.length === files.length) return { paths: full, hidden: false };
  const text = (dataTransfer.getData && dataTransfer.getData("text/plain")) || "";
  // Absolute paths only: C:\… or C:/…, \\server\share, or /…
  const typed = parseInputPaths(text).filter((line) => /^([A-Za-z]:[\\/]|\\\\|\/)/.test(line));
  if (typed.length) return { paths: typed, hidden: false };
  return { paths: [], hidden: files.length > 0 };
}

function wireSourceDrop() {
  const field = $id("input_path").closest(".path-field");
  // Files count anywhere on the page, a dragged text path only on the Source field.
  const accepts = (event) => {
    const types = [...(event.dataTransfer?.types || [])];
    return types.includes("Files") || (types.includes("text/plain") && field.contains(event.target));
  };
  window.addEventListener("dragover", (event) => {
    event.preventDefault();  // never let the browser open a dropped file
    const accepted = accepts(event);
    field.classList.toggle("is-drop", accepted);
    if (accepted) event.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) field.classList.remove("is-drop");
  });
  window.addEventListener("drop", (event) => {
    event.preventDefault();
    field.classList.remove("is-drop");
    if (!accepts(event)) return;
    const { paths, hidden } = droppedPaths(event.dataTransfer);
    if (!paths.length && hidden && window.appWindowDrop) return;  // the paths arrive through addDroppedPaths
    if (!paths.length && hidden) { setBrowseFeedback(DROP_PATH_HINT, true); return; }
    addDroppedPaths(paths);
  });
}

// ---- Source chip: what the Source field points at (debounced, latest-only).
let sourceInspectTimer = null;
let sourceInspectSeq = 0;
let sourceInspectController = null;
const SOURCE_INSPECT_TIMEOUT_MS = 3000;

function setSourceChip(text, tone = "") {
  const chip = $id("source_chip");
  if (!chip) return;
  chip.hidden = !text;
  chip.textContent = text || "";
  chip.className = `chip source-chip${tone ? ` is-${tone}` : ""}`;
}

function scheduleSourceInspect(delay = 400) {
  window.clearTimeout(sourceInspectTimer);
  sourceInspectTimer = window.setTimeout(inspectSource, delay);
}

function describeSource(data) {
  const typeLabel = (byType) => {
    const types = Object.keys(byType || {});
    return types.length === 1 ? types[0] : "files";
  };
  if (data.kind === "none") return ["", ""];
  if (data.kind === "file") {
    if ((data.missing || []).length) return ["Not found", "fail"];
    if ((data.unsupported || []).length) return ["Not a .clip or .psd file", "fail"];
    return [`File · ${formatBytes(data.total_bytes)}`, ""];
  }
  if (data.kind === "files") {
    if ((data.missing || []).length) return [`${data.missing.length} not found`, "fail"];
    if ((data.unsupported || []).length) return [`${data.unsupported.length} unsupported`, "fail"];
    return [`${data.count} files · ${formatBytes(data.total_bytes)}`, ""];
  }
  if (data.timed_out) return ["Folder", ""];
  if (!data.count) return ["No .clip or .psd files", "empty"];
  const count = data.capped ? `${Number(data.count).toLocaleString()}+` : Number(data.count).toLocaleString();
  return [`Folder · ${count} ${typeLabel(data.by_type)}`, ""];
}

async function inspectSource() {
  const paths = parseInputPaths($id("input_path").value);
  if (sourceInspectController) sourceInspectController.abort();
  const seq = ++sourceInspectSeq;
  if (!paths.length) { setSourceChip(""); return; }
  const controller = new AbortController();
  sourceInspectController = controller;
  const timer = window.setTimeout(() => controller.abort(), SOURCE_INSPECT_TIMEOUT_MS);
  setSourceChip("Scanning…");
  try {
    const res = await fetch("/api/inspect-input", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paths, recursive: $id("recursive").checked }), signal: controller.signal,
    });
    const data = await res.json();
    if (seq !== sourceInspectSeq) return;
    if (!res.ok) { setSourceChip("Check path", "fail"); return; }
    const [text, tone] = describeSource(data);
    setSourceChip(text, tone);
  } catch (_error) {
    if (seq !== sourceInspectSeq) return;
    // Slow drive or timeout: say what it looks like, without a count.
    setSourceChip(paths.length > 1 ? `${paths.length} files` : (/\.(clip|psd|psb)$/i.test(paths[0]) ? "File" : "Folder"));
  } finally {
    window.clearTimeout(timer);
    if (sourceInspectController === controller) sourceInspectController = null;
  }
}

// ---- Finish notification (Settings → Notifications).
function notifyJobFinished(summary) {
  if (!appSettings || !appSettings.settings || !appSettings.settings.notify_on_finish) return;
  if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
  const failed = Number(summary.failed_files || 0);
  const title = summary.status === "canceled" ? "Export canceled"
    : (failed ? `Export finished · ${failed} failed` : "Export finished");
  const body = `${summary.completed_files || 0} succeeded, ${failed} failed, ${summary.skipped_files || 0} skipped`;
  try {
    const note = new Notification(title, { body, tag: summary.job_id || "clip-export" });
    note.onclick = () => { window.focus(); note.close(); };
  } catch (_error) { /* notifications unavailable in this browser */ }
}

// ---- Settings drawer.
let hadSavedFormState = false;

async function loadAppSettings() {
  try {
    const res = await fetch("/api/app-settings");
    const data = await res.json();
    if (res.ok) appSettings = data;
  } catch (_error) { /* keep the form usable without settings */ }
  const effective = appSettings && appSettings.effective;
  if (effective) $id("workers").placeholder = `auto (${effective.default_workers ?? effective.automatic_workers})`;
}

function applySettingsDefaults(force = false) {
  const settings = appSettings && appSettings.settings;
  if (!settings) return false;
  let changed = false;
  if (force || !hadSavedFormState) {
    if (settings.default_preset && presetsCache[settings.default_preset]) {
      $id("preset").value = settings.default_preset;
      applyPresetToForm();
      changed = true;
    }
    if (settings.default_jpeg_quality) { $id("jpeg_quality").value = String(settings.default_jpeg_quality); changed = true; }
    if (settings.default_dpi) { $id("dpi").value = String(settings.default_dpi); changed = true; }
  }
  if (settings.default_output_path && (force || !$id("output_path").value.trim())) {
    $id("output_path").value = settings.default_output_path;
    changed = true;
  }
  if (changed) {
    reviewedPayloadSignature = null;
    renderPresetPanel();
    saveFormState();
    updateReadiness();
  }
  return changed;
}

function restartNote(data) {
  const labels = { large_file_threshold_mb: "large-file threshold", default_workers: "default workers", log_dir: "log folder" };
  const pending = (data && data.restart_pending) || [];
  const parts = [];
  if (pending.length) parts.push(`Restart the app to use the new ${pending.map((name) => labels[name] || name).join(", ")}.`);
  if (data && data.startup_error) parts.push(data.startup_error);
  return parts.join(" ");
}

function fillSettingsForm() {
  const settings = (appSettings && appSettings.settings) || {};
  const effective = (appSettings && appSettings.effective) || {};
  const select = $id("set_default_preset");
  select.replaceChildren();
  const builtIn = document.createElement("option");
  builtIn.value = "";
  builtIn.textContent = `Default: ${presetDisplayName(DEFAULT_PRESET_NAME)}`;
  select.appendChild(builtIn);
  for (const name of Object.keys(presetsCache)) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = presetDisplayName(name);
    select.appendChild(option);
  }
  select.value = settings.default_preset && presetsCache[settings.default_preset] ? settings.default_preset : "";
  $id("set_default_output").value = settings.default_output_path || "";
  $id("set_default_jpeg").value = settings.default_jpeg_quality ?? "";
  $id("set_default_dpi").value = settings.default_dpi ?? "";
  $id("set_notify").checked = Boolean(settings.notify_on_finish);
  $id("set_threshold").value = settings.large_file_threshold_mb ?? 160;
  $id("set_workers").value = settings.default_workers ?? "";
  $id("set_workers").placeholder = effective.automatic_workers ? `auto (${effective.automatic_workers})` : "auto";
  $id("set_log_dir").value = settings.log_dir || "";
  $id("set_log_dir").placeholder = effective.builtin_log_dir || "";
  const note = restartNote(appSettings);
  $id("settings_restart_note").textContent = note;
  $id("settings_restart_note").hidden = !note;
  syncNotifyNote();
}

function syncNotifyNote() {
  const note = $id("set_notify_note");
  if (typeof Notification === "undefined") {
    note.textContent = "This browser does not support notifications.";
  } else if (Notification.permission === "denied") {
    note.textContent = "Notifications are blocked for this page. Allow them in the browser's site settings to use this.";
  } else {
    note.textContent = "Shows a Windows notification from this browser tab, even when it is in the background.";
  }
}

function openSettings() {
  fillSettingsForm();
  $id("settings_feedback").textContent = "";
  $id("settings_feedback").classList.remove("file-error");
  $id("settings_drawer").showModal();
  $id("set_default_output").focus();
}

function closeSettings() {
  const drawer = $id("settings_drawer");
  if (drawer.open) drawer.close();
}

function settingsNumber(id) {
  const text = $id(id).value.trim();
  return text === "" ? null : Number(text);
}

async function saveSettings(event) {
  event.preventDefault();
  const feedback = $id("settings_feedback");
  feedback.classList.remove("file-error");
  const payload = {
    default_output_path: $id("set_default_output").value.trim(),
    default_preset: $id("set_default_preset").value,
    default_jpeg_quality: settingsNumber("set_default_jpeg"),
    default_dpi: settingsNumber("set_default_dpi"),
    notify_on_finish: $id("set_notify").checked,
    large_file_threshold_mb: settingsNumber("set_threshold") ?? 160,
    default_workers: settingsNumber("set_workers"),
    log_dir: $id("set_log_dir").value.trim(),
  };
  if (payload.notify_on_finish && typeof Notification !== "undefined" && Notification.permission === "default") {
    try { await Notification.requestPermission(); } catch (_error) { /* answered below */ }
  }
  let res, data;
  try {
    res = await fetch("/api/app-settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    data = await res.json();
  } catch (error) {
    res = { ok: false };
    data = { error: `Settings could not be saved: ${error.message || error}` };
  }
  if (!res.ok) {
    feedback.textContent = data.error || "Settings could not be saved.";
    feedback.classList.add("file-error");
    return;
  }
  appSettings = data;
  const effective = data.effective || {};
  $id("workers").placeholder = `auto (${effective.default_workers ?? effective.automatic_workers})`;
  fillSettingsForm();
  const notifyBlocked = payload.notify_on_finish && (typeof Notification === "undefined" || Notification.permission !== "granted");
  feedback.textContent = notifyBlocked ? "Saved. Notifications are not allowed in this browser yet." : "Saved";
}

async function initializePage() {
  renderFormatChecks();
  await loadPresets();
  hadSavedFormState = restoreFormState();
  formStateReady = true;
  await loadAppSettings();
  applySettingsDefaults(false);
  resetProgress();
  syncDpiControl();
  scheduleSourceInspect(0);
  wireSourceDrop();
  eventsRawMode = readPref(RAW_EVENTS_KEY, false);
  $id("events_raw_toggle").checked = eventsRawMode;
  $id("events_raw_toggle").addEventListener("change", () => {
    eventsRawMode = $id("events_raw_toggle").checked;
    writePref(RAW_EVENTS_KEY, eventsRawMode);
    renderAllEvents();
  });
  setEventsFollow(readPref(FOLLOW_EVENTS_KEY, true));
  $id("events_follow").addEventListener("change", () => setEventsFollow($id("events_follow").checked, true));
  let lastEventsScrollTop = 0;
  $id("events").addEventListener("scroll", () => {
    const el = $id("events");
    const fromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const movedDown = el.scrollTop > lastEventsScrollTop;
    lastEventsScrollTop = el.scrollTop;
    if (eventsFollow && fromBottom > FOLLOW_RELEASE_PX) setEventsFollow(false);
    else if (!eventsFollow && movedDown && fromBottom <= 2) setEventsFollow(true);
  }, { passive: true });
  $id("events_new_pill").addEventListener("click", () => setEventsFollow(true));
  $id("copy_log_btn").addEventListener("click", copyLog);
  $id("open_log_folder_btn").addEventListener("click", openLogFolder);
  $id("event_job_id").addEventListener("click", copyJobId);
  $id("diagnostics_checks").addEventListener("click", (event) => {
    const item = event.target.closest(".check-item");
    if (item) toggleDiagnosticCheck(item);
  });
  $id("diagnostics_checks").addEventListener("keydown", (event) => {
    const item = event.target.closest(".check-item.expandable");
    if (item && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); toggleDiagnosticCheck(item); }
  });
  const drawer = $id("settings_drawer");
  $id("settings_btn").addEventListener("click", openSettings);
  $id("settings_close").addEventListener("click", closeSettings);
  $id("settings_cancel").addEventListener("click", closeSettings);
  $id("settings_form").addEventListener("submit", saveSettings);
  drawer.addEventListener("click", (event) => { if (event.target === drawer) closeSettings(); });
  drawer.addEventListener("close", () => $id("settings_btn").focus());
  $id("set_default_output_browse").addEventListener("click", () => browsePath("output", "folder", "set_default_output"));
  $id("settings_apply_form").addEventListener("click", () => {
    if (!appSettings) return;
    // Apply what is in the drawer now, even before saving.
    const saved = appSettings.settings;
    appSettings.settings = { ...(saved || {}),
      default_output_path: $id("set_default_output").value.trim(),
      default_preset: $id("set_default_preset").value,
      default_jpeg_quality: settingsNumber("set_default_jpeg"),
      default_dpi: settingsNumber("set_default_dpi") };
    const changed = applySettingsDefaults(true);
    appSettings.settings = saved;
    $id("settings_feedback").textContent = changed ? "Applied to the current form." : "No defaults to apply.";
  });
  for (const button of document.querySelectorAll("#finished_segments button")) {
    button.addEventListener("click", () => {
      $id("finished_filter").value = button.dataset.filter;
      $id("finished_filter").dispatchEvent(new Event("change"));
    });
  }

  $id("start_btn").addEventListener("click", startJob);
  $id("cancel_btn").addEventListener("click", cancelJob);
  $id("preview_btn").addEventListener("click", previewJob);
  $id("retry_failed_btn").addEventListener("click", () => retryFailed());
  $id("open_failed_logs_btn").addEventListener("click", () => {
    const job = latestHistory.find((item) => item.job_id === currentJobId);
    if (job) openJobPath(currentJobId, job.events_path);
  });
  $id("history_search_btn").addEventListener("click", () => loadHistory($id("history_search").value));
  $id("history_refresh_btn").addEventListener("click", () => loadHistory($id("history_search").value));
  $id("history_search").addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadHistory($id("history_search").value);
  });
  $id("diagnostics_btn").addEventListener("click", runDiagnostics);
  $id("retention_preview_btn").addEventListener("click", previewRetention);
  $id("retention_delete_btn").addEventListener("click", deleteSelectedLogs);
  $id("retention_days").addEventListener("change", async () => {
    const days = Number($id("retention_days").value || 0);
    const res = await fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ retention_days: days }) });
    const data = await res.json();
    if (!res.ok) appendErrorOnce(data.error || "Retention setting could not be saved.");
  });

  $id("create-job").addEventListener("input", (event) => {
    if (event.target.closest("#preset_dialog")) return;
    if (event.target.matches("[data-output-action]")) return;
    if (event.target.id === "input_path") {
      autosizeInputPath();
      scheduleSourceInspect();
    }
    if (event.target.name === "format") updateFormatCount();
    saveFormState();
    reviewedPayloadSignature = null;
    renderPresetPanel();
    updateReadiness();
  });
  $id("create-job").addEventListener("change", (event) => {
    if (event.target.closest("#preset_dialog")) return;
    if (event.target.matches("[data-output-action]")) return;
    if (event.target.name === "format") updateFormatCount();
    if (event.target.id === "recursive") scheduleSourceInspect(0);
    saveFormState();
    reviewedPayloadSignature = null;
    renderPresetPanel();
    updateReadiness();
  });
  await loadHistory();
  await loadRetentionSetting();
  await loadRecoverableJobs();
  $id("finished_filter").addEventListener("change", () => renderFinishedFiles());
  $id("copy_failure_report_btn").addEventListener("click", copyFailureReport);

  $id("use_source_dpi").addEventListener("change", syncDpiControl);
  $id("exports_in_source").addEventListener("change", syncOutputControl);
  $id("preset").addEventListener("change", applyPresetToForm);
  $id("preset_save_btn").addEventListener("click", () => openPresetDialog("create"));
  $id("preset_edit_btn").addEventListener("click", () => openPresetDialog("edit"));
  $id("preset_duplicate_btn").addEventListener("click", () => openPresetDialog("duplicate"));
  $id("preset_delete_btn").addEventListener("click", deleteSelectedPreset);
  $id("preset_reset_btn").addEventListener("click", applyPresetToForm);
  $id("preset_dialog_form").addEventListener("submit", submitPresetDialog);
  $id("preset_dialog_cancel").addEventListener("click", () => $id("preset_dialog").close());
}

window.addEventListener("DOMContentLoaded", () => {
  // Bind Browse synchronously: optional startup reads must not disable pickers.
  $id("browse_input_file").addEventListener("click", () => browsePath("input", "file"));
  $id("browse_input_folder").addEventListener("click", () => browsePath("input", "folder"));
  $id("browse_output_folder").addEventListener("click", () => browsePath("output", "folder"));
  initializePage().catch((error) => appendErrorOnce(`Page setup failed: ${error.message || error}`));
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    apply_startup_settings()
    app = create_app()
    app.run(host="127.0.0.1", port=8135, debug=False)
