"""Content-bound intermediate reuse. Metadata is a cache hint, never artwork authority."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import uuid
import sys
import zlib

from .engine_upstream import ConversionCanceledError


def fingerprint(path: Path, cancel_event: threading.Event) -> dict:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        before = os.fstat(handle.fileno())
        while True:
            if cancel_event.is_set():
                raise ConversionCanceledError("Canceled while verifying intermediate provenance.")
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    current = Path(path).stat()
    # Windows handle/path ctime can differ (creation versus change time).
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise RuntimeError(f"File changed during provenance verification: {path}")
    return {"size": after.st_size, "sha256": digest.hexdigest()}


def conversion_identity(source: Path, vendor: Path, blank_preview: bool,
                        cancel_event: threading.Event) -> dict:
    return {"schema": 1, "source": fingerprint(source, cancel_event),
            "vendor": fingerprint(vendor, cancel_event), "blank_preview": bool(blank_preview),
            "empty_bitmap": False,
            "runtime": {"python": sys.version, "zlib": zlib.ZLIB_RUNTIME_VERSION,
                        "Pillow": importlib.metadata.version("Pillow")}}


def metadata_path(output: Path) -> Path:
    return output.with_name(output.name + ".clip-export.json")


def merged_image_kind(output: Path) -> str | None:
    """The sidecar's ``merged_image`` value, if the sidecar describes this file's current size."""
    try:
        with metadata_path(output).open("rb") as handle:
            raw = handle.read(16385)
        if len(raw) > 16384:
            return None
        stored = json.loads(raw)
        if stored["output"]["size"] != Path(output).stat().st_size:
            return None
        kind = stored.get("merged_image")
        return kind if isinstance(kind, str) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def verified(output: Path, identity: dict, cancel_event: threading.Event) -> bool:
    try:
        sidecar = metadata_path(output)
        # Bound untrusted JSON, including a concurrent growing sidecar.
        with sidecar.open("rb") as handle:
            raw = handle.read(16385)
        if len(raw) > 16384:
            return False
        stored = json.loads(raw)
        return (stored["identity"] == identity
                and stored["output"] == fingerprint(output, cancel_event))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def record(output: Path, identity: dict, cancel_event: threading.Event,
           merged_image: str | None = None) -> None:
    """``merged_image="render"``: the PSD's merged image is the full render, not a preview."""
    payload = {"identity": identity, "output": fingerprint(output, cancel_event)}
    if merged_image:
        payload["merged_image"] = merged_image
    destination = metadata_path(output)
    temporary = destination.with_name("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
