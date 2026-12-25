from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Dict, Optional


BROWSE_KEYS = {"input_file", "input_folder", "output_folder"}


def default_browse_state_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        root = Path(local_app_data)
    elif os.name == "nt":
        root = Path.home() / "AppData" / "Local"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return root / "ClipStudioMultiExporter" / "browse_locations.json"


class BrowseLocationStore:
    """Persist the last successful directory used by each native picker."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        if key not in BROWSE_KEYS:
            raise ValueError(f"Unknown browse location key: {key}")
        with self._lock:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            value = data.get(key) if isinstance(data, dict) else None
            if not isinstance(value, str) or not value.strip():
                return None
            candidate = Path(value)
            return str(candidate) if candidate.is_dir() else None

    def remember(self, key: str, selected_path: str) -> None:
        if key not in BROWSE_KEYS:
            raise ValueError(f"Unknown browse location key: {key}")
        selected = Path(selected_path)
        if key == "input_file":
            selected = selected.parent
        if not selected.is_dir():
            return

        with self._lock:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            data = {name: value for name, value in data.items() if name in BROWSE_KEYS and isinstance(value, str)}
            data[key] = str(selected.resolve())
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
            try:
                temporary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                os.replace(temporary_path, self.path)
            except OSError:
                # Browsing should still work if the profile directory is read-only.
                return
            finally:
                temporary_path.unlink(missing_ok=True)
