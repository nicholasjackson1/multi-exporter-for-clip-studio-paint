from __future__ import annotations

import os
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .discovery import is_photoshop_input, output_roots, tasks_for_request
from . import performance as perf
from . import planning, provenance
from .engine_upstream import ConversionCanceledError, default_vendor_script, run_clip_to_psd
from .flatten_outputs import FlattenCanceledError, FlattenExportError, export_flattened_formats, render_clip_for_layered
from .fs_commit import replace_when_unlocked, unlink_when_unlocked
from .clip_render import ClipFile, ClipRenderError, Renderer, read_export_icc_profile
from .logging_io import JobLogWriter
from .models import ConversionJob, ConversionRequest, FileTask, FileTaskResult, FormatResult, JobSummary, utc_now_iso
from .output_validation import inspect_output, output_is_healthy
from .planning import LARGE_CLIP_THRESHOLD_BYTES, find_output_collisions, validate_output_actions

BASE_CONVERSION_TIMEOUT_SECONDS = 3600
TIMEOUT_SCALE_BYTES = 512 * 1024 * 1024
MAX_CONVERSION_TIMEOUT_SECONDS = 12 * 3600
RECOVERABLE_PHOTOSHOP_FAILURE_MARKERS = (
    "assert packing_type == (1, 4)",
    "size is too large for 32-bit psd",
    "psb",
)
# Photoshop opens PSD files up to 2 GB; larger documents must be PSB. The full-resolution
# merged image makes large canvases reach this sooner.
PSD_MAX_FILE_BYTES = 2 * 1024 ** 3

_OUTPUT_ROOT_GUARD = threading.Lock()
_ACTIVE_OUTPUT_ROOTS: Dict[str, str] = {}


class OutputRootConflictError(RuntimeError):
    pass


class OutputPathCollisionError(RuntimeError):
    pass


class PhotoshopExportError(RuntimeError):
    def __init__(self, message: str, output_format: Optional[str], warnings: List[str]):
        super().__init__(message)
        self.output_format = output_format
        self.warnings = list(warnings)


class _ReportedTemporaryDirectory:
    def __init__(self, logger: JobLogWriter, input_path: str, warning_sink: Optional[List[str]] = None,
                 warning_details_sink: Optional[List[Dict[str, Optional[str]]]] = None):
        self.logger = logger
        self.input_path = input_path
        self.warning_sink = warning_sink if warning_sink is not None else []
        self.warning_details_sink = warning_details_sink if warning_details_sink is not None else []
        self._temporary: Optional[tempfile.TemporaryDirectory] = None

    def __enter__(self) -> str:
        self._temporary = tempfile.TemporaryDirectory(prefix="clip-convert-")
        return self._temporary.name

    @perf.timed("working_directory_cleanup", "cleanup")
    def __exit__(self, exc_type, exc, traceback) -> bool:
        if self._temporary is None:
            return False
        path = Path(self._temporary.name)
        try:
            self._temporary.cleanup()
        except OSError as cleanup_exc:
            message = f"Temporary working files could not be fully removed: {path} ({cleanup_exc})"
            self.warning_sink.append(message)
            self.warning_details_sink.append({"format": "temporary", "message": message})
            self.logger.write_event("warning", {
                "input_path": self.input_path,
                "code": "temporary_file_cleanup_failed",
                "path": str(path),
                "message": message,
            })
            return False
        if path.exists():
            remaining = [str(item) for item in list(path.rglob("*"))[:5]]
            message = f"Temporary working folder remains after cleanup: {path}; remaining={remaining}"
            self.warning_sink.append(message)
            self.warning_details_sink.append({"format": "temporary", "message": message})
            self.logger.write_event("warning", {
                "input_path": self.input_path,
                "code": "temporary_file_cleanup_failed",
                "path": str(path),
                "message": message,
            })
        return False


def _canonical_output_root(path: str) -> str:
    return os.path.normcase(os.path.abspath(str(Path(path).expanduser().resolve(strict=False))))


def _paths_overlap(left: str, right: str) -> bool:
    try:
        common = os.path.commonpath([left, right])
    except ValueError:
        return False
    return common == left or common == right


def _claim_output_roots(request: ConversionRequest, job_id: str) -> List[str]:
    roots = [_canonical_output_root(str(path)) for path in output_roots(request)]
    with _OUTPUT_ROOT_GUARD:
        conflict = next((active for root in roots for active in _ACTIVE_OUTPUT_ROOTS if _paths_overlap(root, active)), None)
        if conflict:
            raise OutputRootConflictError(
                f"Another job is using this output folder or an overlapping folder: {conflict}"
            )
        for root in roots:
            _ACTIVE_OUTPUT_ROOTS[root] = job_id
    return roots


def _release_output_roots(roots: List[str]) -> None:
    with _OUTPUT_ROOT_GUARD:
        for root in roots:
            _ACTIVE_OUTPUT_ROOTS.pop(root, None)


def active_output_roots() -> List[str]:
    with _OUTPUT_ROOT_GUARD:
        return list(_ACTIVE_OUTPUT_ROOTS)


@perf.timed("temporary_file_cleanup", "cleanup")
def _report_temp_cleanup(path: Path, logger: JobLogWriter, input_path: str, output_format: str,
                         cancel_event: Optional[threading.Event] = None) -> Optional[str]:
    try:
        unlink_when_unlocked(path, cancel_event=cancel_event)
    except (OSError, ConversionCanceledError) as exc:
        message = f"Temporary {output_format} file could not be removed: {path} ({exc})"
        logger.write_event("warning", {
            "input_path": input_path,
            "format": output_format,
            "code": "temporary_file_cleanup_failed",
            "path": str(path),
            "message": message,
        })
        return message
    return None


@dataclass
class _ManagedJob:
    request: ConversionRequest
    summary: JobSummary
    logger: JobLogWriter
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None


def _read_canvas_resolution_from_sqlite(sqlite_path: Path) -> Optional[int]:
    conn = None
    try:
        conn = sqlite3.connect(str(sqlite_path))
        row = conn.execute("SELECT CanvasResolution FROM Canvas LIMIT 1").fetchone()
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if not row:
        return None

    try:
        dpi = int(round(float(row[0])))
    except Exception:
        return None

    return dpi if dpi > 0 else None


def _extract_sqli_chunk_to_temp_sqlite(input_clip: Path) -> Optional[Path]:
    try:
        with input_clip.open("rb") as handle:
            header = handle.read(24)
            if len(header) < 24 or header[:8] != b"CSFCHUNK":
                return None

            while True:
                chunk_header = handle.read(16)
                if not chunk_header:
                    return None
                if len(chunk_header) < 16:
                    return None
                if chunk_header[:4] != b"CHNK":
                    return None

                chunk_name = chunk_header[4:8]
                chunk_size = int.from_bytes(chunk_header[12:16], "big")
                if chunk_size < 0:
                    return None

                if chunk_name == b"SQLi":
                    sqlite_bytes = handle.read(chunk_size)
                    if len(sqlite_bytes) != chunk_size:
                        return None

                    temp_file = tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False)
                    temp_path = Path(temp_file.name)
                    try:
                        temp_file.write(sqlite_bytes)
                    finally:
                        temp_file.close()
                    return temp_path

                handle.seek(chunk_size, os.SEEK_CUR)
    except Exception:
        return None


@perf.timed("source_dpi_extraction")
def _read_clip_source_dpi(input_clip: Path, logger: Optional[JobLogWriter] = None) -> Optional[int]:
    # Fast-path for test fixtures or unusual direct-sqlite files.
    direct = _read_canvas_resolution_from_sqlite(input_clip)
    if direct:
        return direct

    sqlite_copy = _extract_sqli_chunk_to_temp_sqlite(input_clip)
    if not sqlite_copy:
        return None

    try:
        return _read_canvas_resolution_from_sqlite(sqlite_copy)
    finally:
        try:
            sqlite_copy.unlink(missing_ok=True)
            if sqlite_copy.exists() and logger:
                logger.write_event("warning", {
                    "input_path": str(input_clip),
                    "format": "temporary sqlite",
                    "code": "temporary_file_cleanup_failed",
                    "path": str(sqlite_copy),
                    "message": f"Temporary resolution database remains after cleanup: {sqlite_copy}",
                })
        except OSError as exc:
            if logger:
                logger.write_event("warning", {
                    "input_path": str(input_clip),
                    "format": "temporary sqlite",
                    "code": "temporary_file_cleanup_failed",
                    "path": str(sqlite_copy),
                    "message": f"Temporary resolution database could not be removed: {sqlite_copy} ({exc})",
                })


def _task_input_size_bytes(task: FileTask) -> int:
    try:
        size = int(task.input_file.stat().st_size)
    except Exception:
        return 0
    return size if size > 0 else 0


def _output_action(request: ConversionRequest, path: Path) -> Optional[str]:
    target = os.path.normcase(os.path.abspath(str(path)))
    return next((
        action for selected_path, action in (request.output_actions or {}).items()
        if os.path.normcase(os.path.abspath(selected_path)) == target
    ), None)


def _should_replace_output(request: ConversionRequest, path: Path) -> bool:
    action = _output_action(request, path)
    return action == "replace" if action is not None else request.overwrite


def _format_bytes_as_gb(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "0.00"
    return f"{size_bytes / (1024 ** 3):.2f}"


def _recommended_timeout_seconds(input_size_bytes: int) -> int:
    if input_size_bytes <= 0:
        return BASE_CONVERSION_TIMEOUT_SECONDS

    chunks = max(1, (input_size_bytes + TIMEOUT_SCALE_BYTES - 1) // TIMEOUT_SCALE_BYTES)
    timeout_seconds = BASE_CONVERSION_TIMEOUT_SECONDS + int(chunks - 1) * 3600
    timeout_seconds = max(BASE_CONVERSION_TIMEOUT_SECONDS, timeout_seconds)
    return int(min(timeout_seconds, MAX_CONVERSION_TIMEOUT_SECONDS))


def _is_recoverable_photoshop_failure(error_message: str) -> bool:
    lowered = str(error_message or "").lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in RECOVERABLE_PHOTOSHOP_FAILURE_MARKERS)


class ConversionRunner:
    def __init__(self, vendor_script: Optional[Path] = None, heartbeat_interval_sec: float = 2.0,
                 profile_dir: Optional[Path] = None, profile_temp_roots=()):
        self.vendor_script = Path(vendor_script) if vendor_script else default_vendor_script()
        self.profile_dir = profile_dir
        self.profile_temp_roots = profile_temp_roots
        self.heartbeat_interval_sec = float(heartbeat_interval_sec)
        if self.heartbeat_interval_sec <= 0:
            raise ValueError("heartbeat_interval_sec must be > 0.")

    def run(
        self,
        request: ConversionRequest,
        job_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        logger: Optional[JobLogWriter] = None,
    ) -> ConversionJob:
        req = request.validated()
        if self.profile_dir is not None and req.workers != 1:
            raise ValueError("Performance diagnostics require an explicit one-worker request.")
        resolved_job_id = job_id or self._new_job_id()
        reserved_roots = _claim_output_roots(req, resolved_job_id)
        recorder = None
        cancel = cancel_event or threading.Event()
        try:
            if self.profile_dir is not None:
                recorder = perf.Recorder(Path(self.profile_dir) / uuid.uuid4().hex)
                recorder.watch_cancellation(cancel)
                recorder.start_resources(self.profile_temp_roots, output_roots=[str(root) for root in output_roots(req)])
            with perf.bind(recorder):
                with perf.stage("job_total", "container"):
                    return self._run_impl(req, job_id=resolved_job_id, cancel_event=cancel, logger=logger)
        finally:
            _release_output_roots(reserved_roots)
            if recorder is not None:
                try:
                    recorder.finish(recorder.directory / "performance.json", cancel)
                except (OSError, ValueError, subprocess.SubprocessError):
                    # Optional diagnostics must not replace the conversion outcome.
                    pass

    def _profiled_file_task(self, task, request, cancel, logger, index, total, queued_ns):
        recorder = getattr(logger, "performance_recorder", None)
        with perf.bind(recorder):
            if recorder is not None:
                elapsed = time.perf_counter_ns() - queued_ns
                recorder.add("queue_wait", "waiting", elapsed, elapsed)
            with perf.stage("file_total", "container"):
                return self._process_file_task(task, request, cancel, logger, index, total)

    def _run_impl(
        self,
        request: ConversionRequest,
        job_id: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        logger: Optional[JobLogWriter] = None,
    ) -> ConversionJob:
        req = request.validated()
        cancel = cancel_event or threading.Event()
        job_id = job_id or self._new_job_id()
        active_logger = logger or JobLogWriter(Path(req.log_dir), job_id)
        active_logger.performance_recorder = perf.current()

        summary = JobSummary(
            job_id=job_id,
            status="running",
            started_at=utc_now_iso(),
            request=asdict(req),
            summary_path=str(active_logger.summary_path),
            events_path=str(active_logger.events_path),
        )
        active_logger.write_event("job_started", {"job_id": job_id, "request": summary.request})

        try:
            tasks, _ = tasks_for_request(req)
        except Exception as exc:
            summary.status = "failed"
            summary.error_count = 1
            summary.finished_at = utc_now_iso()
            active_logger.write_failure("job_failed", {"job_id": job_id, "error": str(exc)[:1024], "stage": "input_discovery", "canceled": cancel.is_set()}, exc)
            active_logger.write_summary(summary)
            return ConversionJob(summary=summary, results=[])

        collisions = find_output_collisions(req)
        if collisions:
            summary.status = "failed"
            summary.error_count = 1
            summary.finished_at = utc_now_iso()
            active_logger.write_event("job_failed", {
                "job_id": job_id,
                "error": "Multiple selected inputs resolve to the same output path.",
                "collisions": collisions,
            })
            active_logger.write_summary(summary)
            return ConversionJob(summary=summary, results=[])

        summary.total_files = len(tasks)
        results: List[FileTaskResult] = []
        summary_lock = threading.Lock()
        heartbeat_stop = threading.Event()
        heartbeat_started = time.monotonic()
        heartbeat_seq = 0

        def heartbeat_payload(final: bool = False) -> Dict[str, Any]:
            nonlocal heartbeat_seq
            with summary_lock:
                done_files = summary.completed_files + summary.failed_files + summary.skipped_files + summary.canceled_files
                payload: Dict[str, Any] = {
                    "job_id": job_id,
                    "sequence": heartbeat_seq,
                    "status": summary.status,
                    "elapsed_seconds": round(max(0.0, time.monotonic() - heartbeat_started), 2),
                    "total_files": summary.total_files,
                    "completed_files": summary.completed_files,
                    "failed_files": summary.failed_files,
                    "skipped_files": summary.skipped_files,
                    "canceled_files": summary.canceled_files,
                    "pending_files": max(0, summary.total_files - done_files),
                    "warning_count": summary.warning_count,
                    "error_count": summary.error_count,
                    "final": final,
                }
                heartbeat_seq += 1
            return payload

        def heartbeat_loop() -> None:
            while not heartbeat_stop.wait(self.heartbeat_interval_sec):
                active_logger.write_event("heartbeat", heartbeat_payload())

        active_logger.write_event("heartbeat", heartbeat_payload())
        heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat_thread.start()

        requested_workers = min(max(1, req.workers), max(1, len(tasks)))
        workers, worker_safeguard_warning, largest_input_bytes, safeguard_enabled, execution_mode = self._effective_worker_count(
            requested_workers,
            tasks,
            allow_large_file_parallelism=req.allow_large_file_parallelism,
        )

        active_logger.write_event(
            "preflight",
            {
                "job_id": job_id,
                "total_files": len(tasks),
                "largest_input_bytes": largest_input_bytes,
                "largest_input_gb": _format_bytes_as_gb(largest_input_bytes),
                "requested_workers": requested_workers,
                "effective_workers": workers,
                "large_file_safeguard_enabled": safeguard_enabled,
                "allow_large_file_parallelism": bool(req.allow_large_file_parallelism),
                "estimated_execution_mode": execution_mode,
            },
        )

        if worker_safeguard_warning:
            active_logger.write_event("warning", {"input_path": None, "message": worker_safeguard_warning})
            with summary_lock:
                summary.warning_count += 1

        active_logger.write_summary(summary)

        future_map = {}
        queued_ns = time.perf_counter_ns()
        indexed_tasks = iter(enumerate(tasks, start=1))

        def record_result(result: FileTaskResult) -> None:
            results.append(result)
            with summary_lock:
                self._update_summary_counts(summary, result)

            event_type = {
                "completed": "file_completed",
                "skipped": "file_skipped",
                "canceled": "file_canceled",
            }.get(result.status, "file_failed")
            active_logger.write_event(event_type, result.to_dict())

            warning_details = list(result.warning_details)
            known_messages = {detail.get("message") for detail in warning_details}
            warning_details.extend(
                {"format": None, "message": warning}
                for warning in result.warnings if warning not in known_messages
            )
            for detail in warning_details:
                active_logger.write_event("warning", {
                    "input_path": result.input_path,
                    "format": detail.get("format"),
                    "message": detail.get("message", ""),
                })
            # A checkpoint follows every terminal file event. The JSONL remains the
            # recovery source of truth if the summary snapshot cannot be written.
            active_logger.write_summary(summary)

        def canceled_result(task: FileTask) -> FileTaskResult:
            return FileTaskResult(
                input_path=task.input_path,
                status="canceled",
                duration_ms=0,
                outputs=[],
                warnings=["Not started because the job was canceled or stopped after an error."],
            )

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                def submit_until_full() -> None:
                    while len(future_map) < workers and not cancel.is_set():
                        try:
                            index, task = next(indexed_tasks)
                        except StopIteration:
                            break
                        future = pool.submit(
                            self._profiled_file_task, task, req, cancel, active_logger, index, len(tasks), queued_ns
                        )
                        future_map[future] = task

                submit_until_full()
                while future_map:
                    done, _pending = wait(future_map, return_when=FIRST_COMPLETED)
                    for future in done:
                        task = future_map.pop(future)
                        if future.cancelled():
                            result = canceled_result(task)
                        else:
                            try:
                                result = future.result()
                            except Exception as exc:
                                active_logger.write_failure("worker_failed", {
                                    "input_path": task.input_path, "stage": "worker_future",
                                    "formats": req.formats, "canceled": cancel.is_set(),
                                }, exc)
                                result = FileTaskResult(
                                    input_path=task.input_path,
                                    status="failed",
                                    duration_ms=0,
                                    outputs=[],
                                    error=f"Unexpected worker error: {exc}",
                                )
                        record_result(result)
                        if result.status == "failed" and not req.continue_on_error:
                            cancel.set()
                            for pending in future_map:
                                pending.cancel()
                    submit_until_full()

                # Tasks outside the bounded submission window still receive an
                # explicit terminal result when cancellation/fail-fast stopped the run.
                if cancel.is_set():
                    for _index, task in indexed_tasks:
                        record_result(canceled_result(task))
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=max(0.5, self.heartbeat_interval_sec))

        with summary_lock:
            if cancel.is_set() and (
                summary.canceled_files > 0
                or summary.completed_files + summary.failed_files + summary.skipped_files < summary.total_files
            ):
                summary.status = "canceled"
                active_logger.write_event("job_canceled", {"job_id": job_id})
            elif summary.failed_files > 0:
                summary.status = "completed_with_errors"
                active_logger.write_event("job_completed", {"job_id": job_id, "status": summary.status})
            else:
                summary.status = "completed"
                active_logger.write_event("job_completed", {"job_id": job_id, "status": summary.status})

            summary.finished_at = utc_now_iso()

        active_logger.write_event("heartbeat", heartbeat_payload(final=True))
        active_logger.write_summary(summary)
        return ConversionJob(summary=summary, results=results)

    def _run_photoshop_with_retries(
        self,
        *,
        task: FileTask,
        request: ConversionRequest,
        cancel_event: threading.Event,
        logger: JobLogWriter,
        timeout_seconds: int,
        input_size_bytes: int,
        preferred_format: str,
        output_base_override: Optional[Path] = None,
        layered_files: Optional[Dict[str, Path]] = None,
    ) -> Tuple[Path, str, List[str]]:
        warnings: List[str] = []
        layered_files = layered_files or {}

        output_base = Path(output_base_override) if output_base_override else task.output_base

        attempts = [
            {
                "name": "layered_primary",
                "format": preferred_format,
                "psd_version": 2 if preferred_format == "psb" else 1,
                "blank_psd_preview": request.blank_psd_preview,
                "psd_empty_bitmap_data": False,
            },
            {
                "name": "layered_psb_retry",
                "format": "psb",
                "psd_version": 2,
                "blank_psd_preview": request.blank_psd_preview,
                "psd_empty_bitmap_data": False,
            },
        ]

        last_error: Optional[str] = None
        last_recovery_error = ""
        last_exception = None
        last_attempt_format = preferred_format
        source_identity = provenance.conversion_identity(
            task.input_file, self.vendor_script, request.blank_psd_preview, cancel_event
        )
        # Tag the layered PSD exactly like the flattened outputs.
        icc_profile = None
        try:
            icc_profile, profile_warning = read_export_icc_profile(task.input_file)
            if profile_warning:
                warnings.append(profile_warning)
        except (ClipRenderError, OSError) as exc:
            warnings.append(f"The canvas color profile could not be read; the PSD has no embedded profile ({exc}).")
        for index, attempt in enumerate(attempts, start=1):
            if index == 2 and not _is_recoverable_photoshop_failure(last_recovery_error):
                break

            last_attempt_format = str(attempt["format"])
            output_path = output_base.with_name(f"{output_base.name}.{attempt['format']}")
            temporary_output_path = output_path.with_name(
                f".{output_path.stem}.{uuid.uuid4().hex}.tmp{output_path.suffix}"
            )
            logger.write_event(
                "file_stage",
                {
                    "input_path": task.input_path,
                    "stage": "photoshop_attempt_started",
                    "attempt": index,
                    "attempt_name": attempt["name"],
                    "target_format": attempt["format"],
                    "target_path": str(output_path),
                    "size_gb": _format_bytes_as_gb(input_size_bytes),
                    "timeout_seconds": timeout_seconds,
                    "psd_version": attempt["psd_version"],
                    "blank_psd_preview": bool(attempt["blank_psd_preview"]),
                    "psd_empty_bitmap_data": bool(attempt["psd_empty_bitmap_data"]),
                },
            )
            try:
                if cancel_event.is_set():
                    raise ConversionCanceledError("Canceled before Photoshop conversion.")
                if (output_base_override is None and output_path.exists()
                        and not _should_replace_output(request, output_path)
                        and (_output_action(request, output_path) == "skip"
                             or output_is_healthy(output_path, str(attempt["format"])))):
                    raise RuntimeError(f"Protected Photoshop destination already exists: {output_path}")
                engine_result = run_clip_to_psd(
                    input_clip=task.input_file,
                    output_psd=temporary_output_path,
                    blank_psd_preview=bool(attempt["blank_psd_preview"]),
                    vendor_script=self.vendor_script,
                    timeout_seconds=timeout_seconds,
                    cancel_event=cancel_event,
                    psd_version=int(attempt["psd_version"]),
                    psd_empty_bitmap_data=bool(attempt["psd_empty_bitmap_data"]),
                    icc_profile=icc_profile,
                    **layered_files,
                )
                if not temporary_output_path.is_file():
                    raise RuntimeError("Photoshop converter reported success but did not create its output file.")
                valid, reason = inspect_output(temporary_output_path, str(attempt["format"]))
                if not valid:
                    raise RuntimeError(f"Generated Photoshop output is invalid: {reason}")
                if attempt["format"] == "psd" and temporary_output_path.stat().st_size > PSD_MAX_FILE_BYTES:
                    raise RuntimeError("The layered document is larger than Photoshop's 2 GB PSD limit; "
                                       "it must be saved as PSB.")
                if provenance.conversion_identity(
                    task.input_file, self.vendor_script, request.blank_psd_preview, cancel_event
                ) != source_identity:
                    raise RuntimeError("Source or converter changed during conversion; output was not committed.")
                if cancel_event.is_set():
                    raise ConversionCanceledError("Canceled before Photoshop output commit.")
                if (output_base_override is None and output_path.exists()
                        and not _should_replace_output(request, output_path)
                        and (_output_action(request, output_path) == "skip"
                             or output_is_healthy(output_path, str(attempt["format"])))):
                    raise RuntimeError(f"Protected Photoshop destination appeared during conversion: {output_path}")
                if cancel_event.is_set():
                    raise ConversionCanceledError("Canceled before Photoshop output commit.")
                with perf.stage("intermediate_atomic_commit"):
                    replace_when_unlocked(temporary_output_path, output_path, cancel_event=cancel_event)
                    if output_base_override is None and perf.current() is not None:
                        perf.current().committed()
                if output_base_override is None:
                    try:
                        provenance.record(output_path, source_identity, cancel_event,
                                          merged_image="render" if "merged_image" in layered_files else None)
                    except (OSError, RuntimeError, ConversionCanceledError) as exc:
                        warnings.append(f"Intermediate provenance could not be recorded; future reuse disabled: {exc}")
                warnings.extend(engine_result.warnings)

                logger.write_event(
                    "file_stage",
                    {
                        "input_path": task.input_path,
                        "stage": "photoshop_attempt_succeeded",
                        "attempt": index,
                        "attempt_name": attempt["name"],
                        "target_format": attempt["format"],
                        "target_path": str(output_path),
                        "elapsed_ms": int(getattr(engine_result, "elapsed_ms", 0) or 0),
                        "sqlite_file": str(getattr(engine_result, "sqlite_file", "")),
                        "command": list(getattr(engine_result, "command", [])),
                    },
                )

                if preferred_format == "psd" and str(attempt["format"]) == "psb":
                    warnings.append("psd_auto_upgraded_to_psb: recovery required PSB output for compatibility.")
                return output_path, str(attempt["format"]), warnings
            except ConversionCanceledError:
                raise
            except Exception as exc:
                warnings.extend(item for item in getattr(exc, "warnings", []) if item not in warnings)
                last_error = str(exc)
                last_recovery_error = getattr(exc, "recovery_message", last_error)
                last_exception = exc
                logger.write_failure("conversion_attempt_failed", {
                    "input_path": task.input_path, "stage": "photoshop_generation_or_commit",
                    "format": attempt["format"], "attempt": index,
                    "canceled": cancel_event.is_set(),
                }, exc)
                logger.write_event(
                    "file_stage",
                    {
                        "input_path": task.input_path,
                        "stage": "photoshop_attempt_failed",
                        "attempt": index,
                        "attempt_name": attempt["name"],
                        "target_format": attempt["format"],
                        "target_path": str(output_path),
                        "error": last_error,
                        "recoverable": _is_recoverable_photoshop_failure(last_recovery_error),
                    },
                )
            finally:
                cleanup_warning = _report_temp_cleanup(
                    temporary_output_path, logger, task.input_path, str(attempt["format"]), cancel_event
                )
                if cleanup_warning:
                    warnings.append(cleanup_warning)

        raise PhotoshopExportError(
            last_error or "Photoshop conversion failed without detailed error.",
            last_attempt_format,
            warnings,
        ) from last_exception

    @staticmethod
    def _render_progress_reporter(logger: JobLogWriter, task: FileTask):
        last_reported = [-1.0]

        def report_render_progress(fraction: float) -> None:
            # Throttled to 5% steps so the event log stays small.
            step = int(fraction * 20) / 20.0
            if step > last_reported[0]:
                last_reported[0] = step
                logger.write_event("file_stage", {
                    "input_path": task.input_path,
                    "stage": "render_progress",
                    "fraction": round(step, 2),
                })

        return report_render_progress

    def _render_for_layered(self, task: FileTask, request: ConversionRequest, cancel_event: threading.Event,
                            logger: JobLogWriter, work_dir: Path, progress):
        """Render the .clip once for its layered PSD.

        Returns (RenderedClip or None, layered_files for run_clip_to_psd, warnings). The
        render supplies the full-resolution merged image (unless a blank preview was
        chosen) and the baked adjustment layers. A render failure keeps the earlier
        layered PSD (stored canvas preview, live adjustments), visibly.
        """
        try:
            if request.blank_psd_preview:
                # Render only when there are adjustment layers to bake.
                with ClipFile(task.input_file) as clip:
                    if not Renderer(clip).bakeable_layers():
                        return None, {}, []
            logger.write_event("file_stage", {"input_path": task.input_path, "stage": "layered_render_started"})
            rendered = render_clip_for_layered(task.input_file, work_dir, cancel_event, progress)
        except (ClipRenderError, FlattenExportError) as exc:
            logger.write_event("file_stage", {"input_path": task.input_path, "stage": "layered_render_failed",
                                              "error": str(exc)})
            return None, {}, [
                f"The layered PSD could not use the direct render ({exc}), so it stores Clip Studio's "
                "low-resolution preview as its merged image and keeps Hue/Saturation/Luminosity and "
                "Gradient Map as Photoshop adjustment layers, which look different from Clip Studio."]
        layered_files: Dict[str, Path] = {}
        if not request.blank_psd_preview:
            layered_files["merged_image"] = work_dir / "merged.rgb"
        warnings: List[str] = []
        if rendered.baked:
            layered_files["baked_layers"] = work_dir / "baked"
            names = [record["name"] for record in rendered.baked]
            listed = ", ".join(f"'{name}'" for name in names[:5]) + (
                f" and {len(names) - 5} more" if len(names) > 5 else "")
            warnings.append(
                f"Layered PSD: {len(names)} Hue/Saturation/Luminosity or Gradient Map adjustment layer(s) ({listed}) "
                "were stored as pixel layers named '... (baked)', so they look as in Clip Studio. They are no longer "
                "editable adjustments and do not update when the layers below them change.")
        return rendered, layered_files, warnings

    def _process_file_task(
        self,
        task: FileTask,
        request: ConversionRequest,
        cancel_event: threading.Event,
        logger: JobLogWriter,
        queue_index: int,
        total_files: int,
    ) -> FileTaskResult:
        started = time.perf_counter()
        logger.write_event(
            "file_started",
            {
                "input_path": task.input_path,
                "output_base_path": task.output_base_path,
                "queue_index": queue_index,
                "total_files": total_files,
            },
        )

        if cancel_event.is_set():
            return FileTaskResult(
                input_path=task.input_path,
                status="canceled",
                duration_ms=int((time.perf_counter() - started) * 1000),
                outputs=[],
            )

        requested = set(request.formats)
        outputs: List[FormatResult] = []
        warnings: List[str] = []
        warning_details: List[Dict[str, Optional[str]]] = []

        try:
            output_base = task.output_base
            output_base.parent.mkdir(parents=True, exist_ok=True)

            if is_photoshop_input(task.input_file):
                self._export_photoshop_input(task, request, cancel_event, logger, outputs, warnings, warning_details)
                return FileTaskResult(
                    input_path=task.input_path,
                    status="skipped" if outputs and all(item.status == "skipped" for item in outputs) else "completed",
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    outputs=outputs,
                    warnings=warnings,
                    warning_details=warning_details,
                )

            preferred_photoshop_format = "psb" if "psb" in requested else ("psd" if "psd" in requested else None)
            need_photoshop_output = preferred_photoshop_format is not None
            additional_formats = [fmt for fmt in request.formats if fmt not in {"psd", "psb"}]
            persistent_photoshop_path = task.output_path_for(preferred_photoshop_format) if preferred_photoshop_format else None

            all_requested_paths = [task.output_path_for(fmt) for fmt in request.formats]
            if all(
                path.exists()
                and (_output_action(request, path) == "skip" or output_is_healthy(path, fmt))
                and not _should_replace_output(request, path)
                for fmt, path in zip(request.formats, all_requested_paths)
            ):
                outputs = [FormatResult(format=fmt, path=str(task.output_path_for(fmt)), status="skipped") for fmt in request.formats]
                return FileTaskResult(
                    input_path=task.input_path,
                    status="skipped",
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    outputs=outputs,
                    warnings=warnings,
                )

            with _ReportedTemporaryDirectory(logger, task.input_path, warnings, warning_details) as tmp_dir:
                input_size_bytes = _task_input_size_bytes(task)
                timeout_seconds = _recommended_timeout_seconds(input_size_bytes)
                render_progress = self._render_progress_reporter(logger, task)
                # One render serves the layered PSD (merged image, baked layers) and the flattened formats.
                rendered = None

                # Layered Photoshop output is only produced when it was requested.
                # Flattened formats are composited directly from the .clip file.
                if need_photoshop_output and persistent_photoshop_path is not None:
                    photoshop_target = persistent_photoshop_path
                    photoshop_valid = output_is_healthy(photoshop_target, preferred_photoshop_format)
                    if photoshop_target.exists() and not photoshop_valid:
                        _valid, reason = inspect_output(photoshop_target, preferred_photoshop_format)
                        warnings.append(
                            f"Invalid existing {preferred_photoshop_format} output will be regenerated: {reason}"
                        )
                    photoshop_action = _output_action(request, photoshop_target)
                    should_generate_photoshop = (
                        photoshop_action == "replace"
                        or (photoshop_action is None and request.overwrite)
                        or (photoshop_action != "skip" and not photoshop_valid)
                    )
                    if should_generate_photoshop:
                        rendered, layered_files, layered_warnings = self._render_for_layered(
                            task, request, cancel_event, logger, Path(tmp_dir) / "layered", render_progress)
                        if rendered is not None and not additional_formats:
                            # Otherwise the flattened formats report the render's warnings.
                            layered_warnings = list(rendered.warnings) + layered_warnings
                        generated_path, generated_format, generated_warnings = self._run_photoshop_with_retries(
                            task=task,
                            request=request,
                            cancel_event=cancel_event,
                            logger=logger,
                            timeout_seconds=timeout_seconds,
                            input_size_bytes=input_size_bytes,
                            preferred_format=preferred_photoshop_format,
                            layered_files=layered_files,
                        )
                        generated_warnings = layered_warnings + [
                            item for item in generated_warnings if item not in layered_warnings]
                        warnings.extend(generated_warnings)
                        warning_details.extend({"format": generated_format, "message": item} for item in generated_warnings)
                        outputs.append(FormatResult(format=generated_format, path=str(generated_path), status="written"))
                    else:
                        warnings.append("Requested Photoshop output already existed and overwrite was disabled.")
                        outputs.append(FormatResult(format=preferred_photoshop_format,
                                                    path=str(photoshop_target), status="skipped"))

                if additional_formats:
                    if cancel_event.is_set():
                        return FileTaskResult(
                            input_path=task.input_path,
                            status="canceled",
                            duration_ms=int((time.perf_counter() - started) * 1000),
                            outputs=outputs,
                            warnings=warnings,
                        )

                    logger.write_event(
                        "file_stage",
                        {
                            "input_path": task.input_path,
                            "stage": "flatten_started",
                            "formats": additional_formats,
                        },
                    )
                    source_dpi_hint = _read_clip_source_dpi(task.input_file, logger=logger) if request.use_source_dpi else None
                    flatten_kwargs = dict(
                        output_base=output_base,
                        formats=additional_formats,
                        jpeg_quality=request.jpeg_quality,
                        dpi=request.dpi,
                        use_source_dpi=request.use_source_dpi,
                        overwrite=request.overwrite,
                        source_dpi_hint=source_dpi_hint,
                        output_actions=request.output_actions,
                        cancel_event=cancel_event,
                        jpeg_max_edge=request.jpeg_max_edge,
                        jpeg_target_kb=request.jpeg_target_kb,
                    )
                    flatten_source = str(task.input_file)

                    try:
                        render_exc = None
                        try:
                            flattened_results, flatten_warnings = export_flattened_formats(
                                psd_path=None, source_clip=task.input_file, progress=render_progress,
                                rendered=rendered, **flatten_kwargs)
                        except ClipRenderError as exc:
                            render_exc = exc
                        if render_exc is not None:
                            # The direct renderer could not read this document's
                            # structure. Fall back to the legacy PSD route, visibly.
                            fallback_warning = (
                                f"Direct Clip Studio rendering is not available for this file ({render_exc}); "
                                "used the legacy PSD-based renderer, so colors may differ from Clip Studio."
                            )
                            warnings.append(fallback_warning)
                            warning_details.append({"format": None, "message": fallback_warning})
                            logger.write_event("file_stage", {
                                "input_path": task.input_path,
                                "stage": "legacy_flatten_fallback",
                                "reason": str(render_exc),
                            })
                            fallback_base = Path(tmp_dir) / (task.output_base.name + ".__flatten")
                            try:
                                engine_path, _engine_format, engine_warnings = self._run_photoshop_with_retries(
                                    task=task,
                                    request=request,
                                    cancel_event=cancel_event,
                                    logger=logger,
                                    timeout_seconds=timeout_seconds,
                                    input_size_bytes=input_size_bytes,
                                    preferred_format="psd",
                                    output_base_override=fallback_base,
                                )
                            except PhotoshopExportError as engine_exc:
                                # The PSD here is only an intermediate file. Report the
                                # formats that were requested and could not be made.
                                engine_exc.output_format = None
                                if not cancel_event.is_set():
                                    for fmt in additional_formats:
                                        target = task.output_path_for(fmt)
                                        kept = target.exists() and not _should_replace_output(request, target) and (
                                            _output_action(request, target) == "skip" or output_is_healthy(target, fmt))
                                        outputs.append(FormatResult(
                                            format=fmt, path=str(target),
                                            status="skipped" if kept else "failed",
                                            error=None if kept else str(engine_exc),
                                        ))
                                raise
                            warnings.extend(engine_warnings)
                            flatten_source = str(engine_path)
                            flattened_results, flatten_warnings = export_flattened_formats(
                                psd_path=engine_path, **flatten_kwargs)
                    except ConversionCanceledError:
                        raise
                    except Exception as flatten_exc:
                        if cancel_event.is_set():
                            raise FlattenCanceledError(
                                getattr(flatten_exc, "partial_results", []), getattr(flatten_exc, "warnings", [])
                            ) from flatten_exc
                        logger.write_failure("flatten_failed", {
                            "input_path": task.input_path,
                            "flatten_source": flatten_source,
                            "formats": additional_formats,
                            "stage": getattr(flatten_exc, "failed_stage", None) or "flatten",
                            "error": str(flatten_exc),
                            "exception_type": type(flatten_exc).__name__,
                            "root_exception_type": type(flatten_exc.__cause__).__name__
                            if flatten_exc.__cause__ else type(flatten_exc).__name__,
                            "elapsed_ms": int((time.perf_counter() - started) * 1000),
                            "canceled": cancel_event.is_set(),
                        }, flatten_exc)
                        partial_warnings = list(getattr(flatten_exc, "warnings", []))
                        outputs.extend(getattr(flatten_exc, "partial_results", []))
                        warnings.extend(partial_warnings)
                        failed_flat_format = getattr(flatten_exc, "failed_format", None)
                        warning_details.extend(
                            {"format": failed_flat_format or fmt, "message": item}
                            for fmt in additional_formats for item in partial_warnings
                        )
                        if failed_flat_format:
                            outputs.append(FormatResult(
                                format=failed_flat_format,
                                path=str(getattr(flatten_exc, "failed_path", "") or ""),
                                status="failed",
                                error=str(flatten_exc),
                            ))
                        raise

                    outputs.extend(flattened_results)
                    warnings.extend(item for item in flatten_warnings if item not in warnings)
                    warning_details.extend(
                        {"format": fmt, "message": item}
                        for fmt in additional_formats for item in flatten_warnings
                    )

            status = "completed"
            if outputs and all(item.status == "skipped" for item in outputs):
                status = "skipped"

            return FileTaskResult(
                input_path=task.input_path,
                status=status,
                duration_ms=int((time.perf_counter() - started) * 1000),
                outputs=outputs,
                warnings=warnings,
                warning_details=warning_details,
            )
        except ConversionCanceledError as exc:
            outputs.extend(getattr(exc, "partial_results", []))
            warnings.extend(getattr(exc, "warnings", []))
            return FileTaskResult(
                input_path=task.input_path,
                status="canceled",
                duration_ms=int((time.perf_counter() - started) * 1000),
                outputs=outputs,
                warnings=warnings,
            )
        except Exception as exc:
            logger.write_failure("file_exception", {
                "input_path": task.input_path,
                "stage": getattr(exc, "failed_stage", None) or "file_task",
                "format": getattr(exc, "output_format", None) or getattr(exc, "failed_format", None),
                "formats": request.formats,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "canceled": cancel_event.is_set(),
            }, exc)
            exception_warnings = list(getattr(exc, "warnings", []))
            warnings.extend(item for item in exception_warnings if item not in warnings)
            failed_format = getattr(exc, "output_format", None) or getattr(exc, "failed_format", None)
            failed_path = getattr(exc, "failed_path", None)
            warning_details.extend({"format": failed_format, "message": item} for item in exception_warnings)
            if failed_format and not any(item.format == failed_format and item.status == "failed" for item in outputs):
                failed_path = failed_path or str(task.output_path_for(failed_format))
                outputs.append(FormatResult(format=failed_format, path=failed_path, status="failed", error=str(exc)))
            return FileTaskResult(
                input_path=task.input_path,
                status="failed",
                duration_ms=int((time.perf_counter() - started) * 1000),
                outputs=outputs,
                warnings=warnings,
                warning_details=warning_details,
                error=str(exc),
            )

    def _export_photoshop_input(self, task, request, cancel_event, logger, outputs, warnings, warning_details) -> None:
        """PSD/PSB input: flattened formats come from the file's saved merged image.

        Layered PSD/PSB outputs are not made (the source already is one); they are
        reported as skipped with a message. Lists are filled in place so partial
        results survive an exception.
        """
        for fmt in request.formats:
            if fmt in {"psd", "psb"}:
                message = f"{fmt.upper()} output is not made from a Photoshop input; the source is already a layered file."
                outputs.append(FormatResult(format=fmt, path="", status="skipped"))
                warnings.append(message)
                warning_details.append({"format": fmt, "message": message})
        flat_formats = [fmt for fmt in request.formats if fmt not in {"psd", "psb"}]
        if not flat_formats:
            return
        logger.write_event("file_stage", {
            "input_path": task.input_path,
            "stage": "flatten_started",
            "formats": flat_formats,
            "source": "psd_merged_image",
        })
        try:
            results, flat_warnings = export_flattened_formats(
                psd_path=task.input_file,
                output_base=task.output_base,
                formats=flat_formats,
                jpeg_quality=request.jpeg_quality,
                dpi=request.dpi,
                use_source_dpi=request.use_source_dpi,
                overwrite=request.overwrite,
                output_actions=request.output_actions,
                cancel_event=cancel_event,
                use_saved_composite=True,
                jpeg_max_edge=request.jpeg_max_edge,
                jpeg_target_kb=request.jpeg_target_kb,
            )
        except ConversionCanceledError:
            raise
        except Exception as exc:
            if cancel_event.is_set():
                raise FlattenCanceledError(getattr(exc, "partial_results", []), getattr(exc, "warnings", [])) from exc
            logger.write_failure("flatten_failed", {
                "input_path": task.input_path,
                "flatten_source": task.input_path,
                "formats": flat_formats,
                "stage": getattr(exc, "failed_stage", None) or "flatten",
                "error": str(exc),
                "exception_type": type(exc).__name__,
            }, exc)
            outputs.extend(getattr(exc, "partial_results", []))
            partial_warnings = list(getattr(exc, "warnings", []))
            warnings.extend(partial_warnings)
            failed_format = getattr(exc, "failed_format", None)
            warning_details.extend({"format": failed_format, "message": item} for item in partial_warnings)
            if failed_format:
                outputs.append(FormatResult(format=failed_format, path=str(getattr(exc, "failed_path", "") or ""),
                                            status="failed", error=str(exc)))
            raise
        outputs.extend(results)
        warnings.extend(flat_warnings)
        warning_details.extend({"format": None, "message": item} for item in flat_warnings)

    def _update_summary_counts(self, summary: JobSummary, result: FileTaskResult) -> None:
        summary.warning_count += len(result.warnings)
        if result.status == "completed":
            summary.completed_files += 1
        elif result.status == "failed":
            summary.failed_files += 1
            summary.error_count += 1
        elif result.status == "skipped":
            summary.skipped_files += 1
        elif result.status == "canceled":
            summary.canceled_files += 1

    def _new_job_id(self) -> str:
        return f"job-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{int(time.time() * 1000) % 100000}"

    def _effective_worker_count(
        self,
        requested_workers: int,
        tasks: List[FileTask],
        allow_large_file_parallelism: bool = False,
    ) -> Tuple[int, Optional[str], int, bool, str]:
        largest_input = 0
        for task in tasks:
            largest_input = max(largest_input, _task_input_size_bytes(task))

        execution_mode = "parallel" if requested_workers > 1 else "serial"

        if largest_input >= LARGE_CLIP_THRESHOLD_BYTES and requested_workers > 1:
            if not allow_large_file_parallelism:
                available = planning.available_memory_bytes()
                workers = planning.memory_limited_workers(requested_workers, largest_input, available)
                if workers >= requested_workers:
                    return requested_workers, None, largest_input, False, execution_mode
                memory = ("free memory could not be read" if available is None
                          else f"{_format_bytes_as_gb(available)} GB of memory is free")
                warning = (
                    "Large-file safeguard enabled: detected input up to "
                    f"{_format_bytes_as_gb(largest_input)} GB and {memory}. "
                    f"Workers reduced from {requested_workers} to {workers} to reduce memory pressure."
                )
                return workers, warning, largest_input, True, "serial" if workers == 1 else "parallel"

            warning = (
                "Large-file safeguard override active: processing files up to "
                f"{_format_bytes_as_gb(largest_input)} GB with {requested_workers} workers. "
                "This can increase memory pressure and crash risk."
            )
            return requested_workers, warning, largest_input, False, execution_mode

        return requested_workers, None, largest_input, False, execution_mode


def run_conversion_sync(
    request: ConversionRequest,
    vendor_script: Optional[Path] = None,
    heartbeat_interval_sec: float = 2.0,
) -> ConversionJob:
    runner = ConversionRunner(vendor_script=vendor_script, heartbeat_interval_sec=heartbeat_interval_sec)
    return runner.run(request.validated())


class ConversionJobManager:
    def __init__(self, vendor_script: Optional[Path] = None, heartbeat_interval_sec: float = 2.0,
                 max_completed_jobs: int = 16):
        self.runner = ConversionRunner(vendor_script=vendor_script, heartbeat_interval_sec=heartbeat_interval_sec)
        self._jobs: Dict[str, _ManagedJob] = {}
        self._lock = threading.Lock()
        self._max_completed_jobs = max(0, int(max_completed_jobs))

    def _prune_completed_jobs_locked(self) -> None:
        completed = [key for key, job in self._jobs.items()
                     if job.summary.status not in {"queued", "running", "canceling"}]
        for key in completed[:max(0, len(completed) - self._max_completed_jobs)]:
            self._jobs.pop(key, None)

    def create_job(self, request: ConversionRequest) -> JobSummary:
        req = request.validated()
        validate_output_actions(req)
        collisions = find_output_collisions(req)
        if collisions:
            raise OutputPathCollisionError(
                "Selected files would write to the same output path. Adjust the input selection or enable Mirror tree."
            )
        job_id = self.runner._new_job_id()
        reserved_roots = _claim_output_roots(req, job_id)
        try:
            logger = JobLogWriter(Path(req.log_dir), job_id)
        except Exception:
            _release_output_roots(reserved_roots)
            raise
        summary = JobSummary(
            job_id=job_id,
            status="queued",
            request=asdict(req),
            summary_path=str(logger.summary_path),
            events_path=str(logger.events_path),
        )
        managed = _ManagedJob(request=req, summary=summary, logger=logger)

        def _target() -> None:
            try:
                with self._lock:
                    managed.summary.status = "running"
                    managed.summary.started_at = utc_now_iso()
                job = self.runner._run_impl(
                    request=managed.request,
                    job_id=job_id,
                    cancel_event=managed.cancel_event,
                    logger=managed.logger,
                )
            except Exception as exc:
                with self._lock:
                    managed.summary.status = "failed"
                    managed.summary.error_count = max(1, managed.summary.error_count)
                    managed.summary.finished_at = utc_now_iso()
                try:
                    managed.logger.write_failure("job_failed", {"job_id": job_id, "error": str(exc)[:1024], "stage": "job_runner", "canceled": managed.cancel_event.is_set()}, exc)
                except Exception:
                    pass
                try:
                    managed.logger.write_summary(managed.summary)
                except Exception:
                    pass
                with self._lock:
                    self._prune_completed_jobs_locked()
                _release_output_roots(reserved_roots)
                return
            with self._lock:
                managed.summary = job.summary
                self._prune_completed_jobs_locked()
            _release_output_roots(reserved_roots)

        thread = threading.Thread(target=_target, daemon=True)
        managed.thread = thread

        with self._lock:
            self._jobs[job_id] = managed
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
            _release_output_roots(reserved_roots)
            raise
        return summary

    def get_job(self, job_id: str) -> Optional[ConversionJob]:
        with self._lock:
            managed = self._jobs.get(job_id)
            if not managed:
                return None
            summary = managed.summary
        return ConversionJob(summary=summary, results=managed.logger.read_file_results())

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            managed = self._jobs.get(job_id)
            if not managed:
                return False
            perf.cancellation(managed.cancel_event, "manager", requested=True)
            managed.cancel_event.set()
            if managed.summary.status in {"queued", "running"}:
                managed.summary.status = "canceling"
            return True

    def get_job_events(
        self, job_id: str, offset: int = 0, limit: int = 500, byte_offset: Optional[int] = None
    ) -> Optional[Dict[str, object]]:
        with self._lock:
            managed = self._jobs.get(job_id)
        if not managed:
            return None
        return managed.logger.read_events(offset=offset, limit=limit, byte_offset=byte_offset)

    def list_jobs(self) -> List[JobSummary]:
        with self._lock:
            return [job.summary for job in self._jobs.values()]

    def list_active_jobs(self) -> List[JobSummary]:
        with self._lock:
            return [
                job.summary for job in self._jobs.values()
                if job.summary.status in {"queued", "running", "canceling"}
            ]

    def output_conflict(self, request: ConversionRequest) -> Optional[str]:
        roots = [_canonical_output_root(str(path)) for path in output_roots(request)]
        with _OUTPUT_ROOT_GUARD:
            return next((active for root in roots for active in _ACTIVE_OUTPUT_ROOTS if _paths_overlap(root, active)), None)

    def forget_job(self, job_id: str) -> bool:
        with self._lock:
            managed = self._jobs.get(job_id)
            if not managed or managed.summary.status in {"queued", "running", "canceling"}:
                return False
            if managed.thread and managed.thread.is_alive():
                return False
            self._jobs.pop(job_id, None)
            return True
