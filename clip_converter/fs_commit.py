"""Output commits that tolerate sync clients briefly holding freshly written files.

Google Drive for Desktop (and similar sync/antivirus tools) opens a new file to hash and
upload it without FILE_SHARE_DELETE, so renaming or deleting it fails with a Windows
sharing violation until the client lets go, which was observed to take minutes for a
large PSD. Only those transient errors are retried; anything else raises immediately.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .engine_upstream import ConversionCanceledError

# ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION
TRANSIENT_LOCK_WINERRORS = frozenset({5, 32, 33})
DEFAULT_LOCK_WAIT_SECONDS = 300.0


def is_transient_lock_error(exc: BaseException) -> bool:
    return isinstance(exc, PermissionError) and getattr(exc, "winerror", None) in TRANSIENT_LOCK_WINERRORS


def _retry_locked(action: Callable[[], None], description: str, timeout_seconds: float,
                  cancel_event: Optional[threading.Event], sleep: Optional[Callable[[float], None]],
                  clock: Optional[Callable[[], float]]) -> None:
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    deadline = clock() + max(0.0, float(timeout_seconds))
    delay = 0.25
    while True:
        try:
            action()
            return
        except OSError as exc:
            if not is_transient_lock_error(exc) or clock() >= deadline:
                if is_transient_lock_error(exc):
                    raise PermissionError(
                        exc.errno, f"{exc.strerror} (still locked after waiting {timeout_seconds:g}s; "
                        f"a sync client such as Google Drive may be uploading it)",
                        exc.filename, exc.winerror, exc.filename2,
                    ) from exc
                raise
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCanceledError(f"Canceled while waiting to {description}.")
        sleep(min(delay, max(0.0, deadline - clock())))
        delay = min(delay * 2, 2.0)


def replace_when_unlocked(source: Path, destination: Path, *, cancel_event: Optional[threading.Event] = None,
                          timeout_seconds: float = DEFAULT_LOCK_WAIT_SECONDS,
                          sleep: Optional[Callable[[float], None]] = None,
                          clock: Optional[Callable[[], float]] = None) -> None:
    _retry_locked(lambda: os.replace(source, destination), "commit output", timeout_seconds,
                  cancel_event, sleep, clock)


def unlink_when_unlocked(path: Path, *, cancel_event: Optional[threading.Event] = None,
                         timeout_seconds: float = DEFAULT_LOCK_WAIT_SECONDS,
                         sleep: Optional[Callable[[float], None]] = None,
                         clock: Optional[Callable[[], float]] = None) -> None:
    _retry_locked(lambda: Path(path).unlink(missing_ok=True), "remove a temporary file", timeout_seconds,
                  cancel_event, sleep, clock)
