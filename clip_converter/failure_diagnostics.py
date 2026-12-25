"""Bounded local error evidence, without frame locals or artwork data."""
from __future__ import annotations

import json
import os
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from .diagnostics import _memory_info
from .models import utc_now_iso

MAX_REPORT_BYTES = 256 * 1024
MAX_REPORTS = 64
_LOCK = threading.Lock()


def persist_failure(log_root: Path, job_id: str, exc: Exception, context: dict) -> dict:
    """Rotate only owned reports; job history/events are never removed.

    Retain full chained Python tracebacks normally. Pathological oversized
    tracebacks are explicitly marked truncated; never serialize frame locals.
    Failures writing diagnostics must not replace the original file outcome.
    """
    root_exc = exc
    seen = set()
    while id(root_exc) not in seen:
        seen.add(id(root_exc))
        parent = root_exc.__cause__ or (None if root_exc.__suppress_context__ else root_exc.__context__)
        if parent is None:
            break
        root_exc = parent
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    result = {"exception_type": type(exc).__name__, "root_exception_type": type(root_exc).__name__}
    # Events retain a small useful preview; complete evidence has its own quota.
    result["traceback"] = trace[:2048]
    report = {"timestamp": utc_now_iso(), "job_id": job_id, **context, **result,
              "traceback": trace, "traceback_truncated": False,
              "resource_state": _memory_info(),
              "exception_context": getattr(exc, "diagnostic_context", {})}
    directory = Path(log_root) / "_failure_diagnostics"
    temporary = None
    try:
        report["disk_free_bytes"] = shutil.disk_usage(log_root).free
        # Bound the encoded JSON, including escaped exception text/context.
        for _ in range(20):
            encoded = json.dumps(report, ensure_ascii=True).encode("utf-8")
            if len(encoded) <= MAX_REPORT_BYTES:
                break
            report["traceback_truncated"] = True
            report["traceback"] = report["traceback"][:len(report["traceback"]) // 2]
            child = report["exception_context"].get("subprocess_traceback")
            if child:
                report["exception_context"] = dict(report["exception_context"],
                    subprocess_traceback=child[:len(child) // 2])
        else:
            raise ValueError("Failure context exceeds diagnostic size limit")
        with _LOCK:
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / ("failure-" + uuid.uuid4().hex + ".json")
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(encoded)
            os.replace(temporary, destination)
            # Retention is shared across jobs in this log root, including restarts.
            reports = sorted(directory.glob("failure-*.json"), key=lambda path: path.stat().st_mtime_ns)
            for old in reports[:-MAX_REPORTS]:
                old.unlink()
        result["diagnostic_path"] = str(destination)
        result["traceback_truncated"] = report["traceback_truncated"]
    except (OSError, ValueError, TypeError) as diagnostic_error:
        result["diagnostic_error"] = type(diagnostic_error).__name__
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return result
