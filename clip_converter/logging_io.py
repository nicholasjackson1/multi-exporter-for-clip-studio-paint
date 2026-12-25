from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from .models import FileTaskResult, FormatResult, JobSummary, utc_now_iso
from .failure_diagnostics import persist_failure


class JobLogWriter:
    def __init__(self, log_root: Path, job_id: str):
        self.log_root = Path(log_root)
        self.job_id = job_id
        self.job_dir = self.log_root / job_id
        self.job_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.job_dir / "events.jsonl"
        self.summary_path = self.job_dir / "summary.json"
        self._lock = threading.Lock()
        self._summary_lock = threading.Lock()

    def write_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        event = {
            "timestamp": utc_now_iso(),
            "type": event_type,
            "payload": payload,
        }
        line = json.dumps(event, ensure_ascii=True)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def write_summary(self, summary: JobSummary, results=None) -> None:
        data = asdict(summary)
        if results is not None:
            data["results"] = [item.to_dict() if hasattr(item, "to_dict") else item for item in results]
        with self._summary_lock:
            if results is None and self.summary_path.is_file():
                try:
                    previous = json.loads(self.summary_path.read_text(encoding="utf-8"))
                    if isinstance(previous, dict) and isinstance(previous.get("results"), list):
                        data["results"] = previous["results"]
                except (OSError, json.JSONDecodeError):
                    pass
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="\n", dir=self.job_dir,
                    prefix=".summary.", suffix=".tmp", delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    json.dump(data, handle, indent=2)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, self.summary_path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    def write_failure(self, event_type: str, payload: Dict[str, Any], exc: Exception) -> None:
        payload = {key: value[:1024] if isinstance(value, str) else value
                   for key, value in payload.items()}
        evidence = persist_failure(self.log_root, self.job_id, exc, payload)
        try:
            self.write_event(event_type, {**payload, **evidence})
        except OSError:
            # A full/unwritable log volume must not replace the original failure.
            # The dedicated report may still have been committed successfully.
            pass

    def read_events(self, offset: int = 0, limit: int = 500, byte_offset: int | None = None) -> Dict[str, Any]:
        events: List[Dict[str, Any]] = []
        if not self.events_path.exists():
            return {"events": events, "next_offset": 0, "next_byte_offset": 0}

        if byte_offset is not None:
            start_byte = max(0, int(byte_offset))
            next_byte = start_byte
            with self.events_path.open("rb") as handle:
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
            return {
                "events": events,
                "next_offset": max(0, int(offset)) + len(events),
                "next_byte_offset": next_byte,
            }

        with self.events_path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()

        start = max(0, int(offset))
        stop = start + max(1, int(limit))
        for line in lines[start:stop]:
            stripped = line.strip()
            if not stripped:
                continue
            events.append(json.loads(stripped))

        return {"events": events, "next_offset": min(stop, len(lines)), "next_byte_offset": None, "total": len(lines)}

    def read_file_results(self) -> List[FileTaskResult]:
        """Read completed outcomes on demand; never cache a batch in the manager."""
        results = []
        if self.events_path.is_file():
            with self.events_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") in {"file_completed", "file_failed", "file_skipped", "file_canceled"}:
                        payload = dict(event["payload"])
                        payload["outputs"] = [FormatResult(**item) for item in payload.get("outputs", [])]
                        results.append(FileTaskResult(**payload))
        return results
