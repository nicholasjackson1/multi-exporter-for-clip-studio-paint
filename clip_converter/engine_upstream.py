from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import List, Optional, Tuple

from . import performance as perf
from .runtime import helper_command

MIN_ACTIVITY_TIMEOUT_SECONDS = 5 * 60
MAX_ACTIVITY_TIMEOUT_SECONDS = 30 * 60
ACTIVITY_TIMEOUT_RATIO = 0.4


@dataclass
class EngineResult:
    stdout: str
    stderr: str
    warnings: List[str]
    command: List[str]
    sqlite_file: str
    elapsed_ms: int


class ConversionCanceledError(RuntimeError):
    pass


class ConverterProcessError(RuntimeError):
    """Concise UI error plus child traceback/context for local diagnostics."""

    def __init__(self, message, process, stderr, elapsed_ms, psd_version):
        lines = message.strip().splitlines()
        super().__init__((lines[-1] if lines else "Converter failed.")[:1024])
        self.recovery_message = message  # Preserve existing PSD -> PSB retry matching.
        start = stderr.find("Traceback (most recent call last):")
        self.diagnostic_context = {
            "returncode": process.returncode, "pid": getattr(process, "pid", None),
            "elapsed_ms": elapsed_ms, "psd_version": psd_version,
            "subprocess_traceback": stderr[start:] if start >= 0 else "",
        }


def default_vendor_script() -> Path:
    return (Path(__file__).resolve().parent.parent / "vendor" / "clip_to_psd" / "clip_to_psd.py").resolve()


def _collect_warnings(stdout: str, stderr: str) -> List[str]:
    warnings: List[str] = []
    for line in (stdout + "\n" + stderr).splitlines():
        lowered = line.strip().lower()
        if not lowered:
            continue
        if "warning" in lowered or "unsupported" in lowered or "not supported" in lowered:
            warnings.append(line.strip())
    return warnings


def _validate_clip_container(path: Path, cancel_event: Optional[Event]) -> None:
    """Reject truncated chunk framing before the vendor can silently slice it.

    Seek over payloads; this verifies framing only, not SQLite/layer semantics.
    """
    with Path(path).open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        header = handle.read(24)
        if len(header) != 24 or header[:8] != b"CSFCHUNK":
            raise ValueError("Input is not a complete Clip Studio container header.")
        chunks = 0
        while handle.tell() < size:
            if cancel_event is not None and cancel_event.is_set():
                raise ConversionCanceledError("Canceled while validating source.")
            chunk = handle.read(16)
            if len(chunk) != 16 or chunk[:4] != b"CHNK":
                raise ValueError("Invalid or truncated Clip Studio chunk header.")
            end = handle.tell() + int.from_bytes(chunk[12:16], "big")
            if end > size:
                raise ValueError("Truncated Clip Studio chunk payload.")
            handle.seek(end)
            chunks += 1
        if not chunks:
            raise ValueError("Clip Studio container has no chunks.")


@perf.timed("converter_capture_read")
def _read_capture_file(handle) -> str:
    try:
        handle.flush()
    except Exception:
        pass
    try:
        handle.seek(0)
        data = handle.read()
    except Exception:
        return ""

    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    if data is None:
        return ""
    return str(data)


def _safe_communicate(process: subprocess.Popen) -> Tuple[str, str]:
    try:
        out, err = process.communicate(timeout=1)
    except TypeError:
        out, err = process.communicate()
    except Exception:
        return "", ""

    out_text = out if isinstance(out, str) else ""
    err_text = err if isinstance(err, str) else ""
    return out_text, err_text


def _safe_stat_size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except Exception:
        return -1


def _capture_activity_signature(stdout_capture, stderr_capture, output_psd: Path) -> Tuple[int, int, int]:
    try:
        stdout_size = int(os.fstat(stdout_capture.fileno()).st_size)
    except Exception:
        stdout_size = -1

    try:
        stderr_size = int(os.fstat(stderr_capture.fileno()).st_size)
    except Exception:
        stderr_size = -1

    return stdout_size, stderr_size, _safe_stat_size(output_psd)


def _compute_activity_timeout_seconds(timeout_seconds: int) -> int:
    if timeout_seconds <= 0:
        return MAX_ACTIVITY_TIMEOUT_SECONDS

    scaled = int(timeout_seconds * ACTIVITY_TIMEOUT_RATIO)
    scaled = max(MIN_ACTIVITY_TIMEOUT_SECONDS, scaled)
    return min(MAX_ACTIVITY_TIMEOUT_SECONDS, scaled)


@perf.timed("converter_subprocess", "waiting")
def run_clip_to_psd(
    input_clip: Path,
    output_psd: Path,
    blank_psd_preview: bool = False,
    vendor_script: Optional[Path] = None,
    timeout_seconds: int = 3600,
    cancel_event: Optional[Event] = None,
    poll_interval_seconds: float = 0.25,
    psd_version: int = 1,
    psd_empty_bitmap_data: bool = False,
    ignore_zlib_errors: bool = False,
    keep_temp_sqlite: bool = False,
    icc_profile: Optional[bytes] = None,
    merged_image: Optional[Path] = None,
    baked_layers: Optional[Path] = None,
) -> EngineResult:
    """Run the vendored converter. ``merged_image`` (planar RGB) replaces the canvas
    preview as the PSD's merged image; ``baked_layers`` holds BakeCapture output."""
    script = Path(vendor_script or default_vendor_script()).resolve()
    if not script.exists():
        raise FileNotFoundError(
            f"Vendored converter not found: {script}. Run scripts/update_vendor.ps1 to install it."
        )

    _validate_clip_container(input_clip, cancel_event)
    output_psd.parent.mkdir(parents=True, exist_ok=True)
    if psd_version not in (1, 2):
        raise ValueError("psd_version must be 1 (PSD) or 2 (PSB).")

    temp_sqlite = tempfile.NamedTemporaryFile(prefix="clip-convert-", suffix=".sqlite", delete=False)
    temp_sqlite_path = Path(temp_sqlite.name)
    temp_sqlite.close()

    # The launcher runs the unchanged vendored script with a compiled RLE encoder.
    launcher = helper_command("fast_vendor")
    command = launcher + [
        str(script),
        str(Path(input_clip).resolve()),
        "-o",
        str(Path(output_psd).resolve()),
        "--psd-version",
        str(int(psd_version)),
        "--sqlite-file",
        str(temp_sqlite_path.resolve()),
    ]
    if blank_psd_preview:
        command.append("--blank-psd-preview")
    if psd_empty_bitmap_data:
        command.append("--psd-empty-bitmap-data")
    if ignore_zlib_errors:
        command.append("--ignore-zlib-errors")
    if keep_temp_sqlite:
        command.append("--keep-sqlite")
    temp_icc_path = None
    if icc_profile:
        with tempfile.NamedTemporaryFile(prefix="clip-convert-", suffix=".icc", delete=False) as temp_icc:
            temp_icc.write(icc_profile)
        temp_icc_path = Path(temp_icc.name)
        command += ["--icc-profile", str(temp_icc_path.resolve())]
    if merged_image is not None:
        command += ["--merged-image", str(Path(merged_image).resolve())]
    if baked_layers is not None:
        command += ["--baked-layers", str(Path(baked_layers).resolve())]

    recorder = perf.current()
    if recorder is not None:
        command = [sys.executable, str(Path(__file__).with_name("profile_vendor.py")),
                   str(script), str(recorder.child_report())] + command[len(launcher) + 1:]

    poll_interval = max(0.05, float(poll_interval_seconds))
    started = time.monotonic()
    activity_timeout_seconds = _compute_activity_timeout_seconds(int(timeout_seconds))
    warnings: List[str] = []

    try:
        with tempfile.TemporaryFile(mode="w+b") as stdout_capture, tempfile.TemporaryFile(mode="w+b") as stderr_capture:
            process = subprocess.Popen(
                command,
                stdout=stdout_capture,
                stderr=stderr_capture,
                text=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

            completed_stdout = ""
            completed_stderr = ""
            last_activity_at = started
            last_activity_signature = _capture_activity_signature(stdout_capture, stderr_capture, output_psd)

            try:
                while True:
                    now = time.monotonic()

                    if cancel_event is not None and cancel_event.is_set():
                        perf.cancellation(cancel_event, "cancel_observed_converter_poll")
                        process.kill()
                        fallback_out, fallback_err = _safe_communicate(process)
                        completed_stdout = _read_capture_file(stdout_capture) or fallback_out
                        completed_stderr = _read_capture_file(stderr_capture) or fallback_err
                        raise ConversionCanceledError("Conversion canceled by user.")

                    if timeout_seconds > 0 and (now - started) > timeout_seconds:
                        process.kill()
                        fallback_out, fallback_err = _safe_communicate(process)
                        completed_stdout = _read_capture_file(stdout_capture) or fallback_out
                        completed_stderr = _read_capture_file(stderr_capture) or fallback_err
                        message = (
                            (completed_stderr or "").strip()
                            or (completed_stdout or "").strip()
                            or f"clip_to_psd timed out after {timeout_seconds} seconds."
                        )
                        raise ConverterProcessError(message, process, completed_stderr,
                            int((now - started) * 1000), psd_version)

                    returncode = process.poll()
                    if returncode is not None:
                        fallback_out, fallback_err = _safe_communicate(process)
                        completed_stdout = _read_capture_file(stdout_capture) or fallback_out
                        completed_stderr = _read_capture_file(stderr_capture) or fallback_err
                        break

                    current_signature = _capture_activity_signature(stdout_capture, stderr_capture, output_psd)
                    if current_signature != last_activity_signature:
                        last_activity_signature = current_signature
                        last_activity_at = now
                    elif activity_timeout_seconds > 0 and (now - last_activity_at) > activity_timeout_seconds:
                        process.kill()
                        fallback_out, fallback_err = _safe_communicate(process)
                        completed_stdout = _read_capture_file(stdout_capture) or fallback_out
                        completed_stderr = _read_capture_file(stderr_capture) or fallback_err
                        stall_seconds = int(now - last_activity_at)
                        message = (
                            (completed_stderr or "").strip()
                            or (completed_stdout or "").strip()
                            or (
                                "clip_to_psd appears stalled "
                                f"(no output/psd activity for {stall_seconds}s while converting {Path(input_clip).name})."
                            )
                        )
                        raise ConverterProcessError(message, process, completed_stderr,
                            int((now - started) * 1000), psd_version)

                    time.sleep(poll_interval)
            finally:
                if process.poll() is None:
                    process.kill()
                    _safe_communicate(process)

            if process.returncode != 0:
                stderr = (completed_stderr or "").strip()
                stdout = (completed_stdout or "").strip()
                message = stderr or stdout or f"clip_to_psd exited with code {process.returncode}."
                raise ConverterProcessError(message, process, completed_stderr,
                    int((time.monotonic() - started) * 1000), psd_version)

            errors = [line.strip() for line in (completed_stdout + "\n" + completed_stderr).splitlines()
                      if line.strip().startswith(("ERROR:", "CRITICAL:"))]
            if errors:
                raise ConverterProcessError("Converter reported content errors despite exiting successfully: " + "\n".join(errors),
                    process, completed_stderr, int((time.monotonic() - started) * 1000), psd_version)

            warnings = _collect_warnings(completed_stdout, completed_stderr)
            elapsed_ms = int(max(0.0, time.monotonic() - started) * 1000)
            return EngineResult(
                stdout=completed_stdout,
                stderr=completed_stderr,
                warnings=warnings,
                command=command,
                sqlite_file=str(temp_sqlite_path),
                elapsed_ms=elapsed_ms,
            )
    finally:
        conversion_error = sys.exc_info()[1]
        if temp_icc_path is not None:
            try:
                temp_icc_path.unlink(missing_ok=True)
            except OSError:
                pass
        if (not keep_temp_sqlite) and temp_sqlite_path.exists():
            try:
                with perf.stage("sqlite_cleanup", "cleanup"):
                    temp_sqlite_path.unlink(missing_ok=True)
            except OSError as exc:
                message = f"Temporary SQLite file could not be removed: {temp_sqlite_path} ({exc})"
                warnings.append(message)
                if conversion_error is not None:
                    conversion_error.warnings = list(getattr(conversion_error, "warnings", [])) + [message]
