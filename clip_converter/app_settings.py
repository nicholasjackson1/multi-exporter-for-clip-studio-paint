"""App-wide preferences from the Settings drawer, kept in settings.json.

Form defaults and the finish notification take effect in the browser right
away. Limits and the log folder are applied once when the server starts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

SETTINGS_DEFAULTS: Dict[str, Any] = {
    "default_output_path": "",
    "default_preset": "",
    "default_jpeg_quality": None,
    "default_dpi": None,
    "notify_on_finish": False,
    "large_file_threshold_mb": 160,
    "default_workers": None,
    "log_dir": "",
}
RESTART_FIELDS = ("large_file_threshold_mb", "default_workers", "log_dir")


def _optional_int(value: Any, name: str, low: int, high: int) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number.")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number.") from None
    if float(value) != number or not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return number


def _text(value: Any, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError(f"{name} must be text of up to 4096 characters.")
    return value.strip()


def validate_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return a complete, validated settings dict; unknown keys are rejected."""
    if not isinstance(payload, dict):
        raise ValueError("Settings must be an object.")
    unknown = sorted(set(payload) - set(SETTINGS_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown setting(s): {', '.join(unknown)}")
    merged = {**SETTINGS_DEFAULTS, **payload}
    log_dir = _text(merged["log_dir"], "Log folder")
    if log_dir and not Path(log_dir).expanduser().is_absolute():
        raise ValueError("Log folder must be a full path, for example C:\\Exports\\logs.")
    notify = merged["notify_on_finish"]
    if not isinstance(notify, bool):
        raise ValueError("notify_on_finish must be true or false.")
    threshold = _optional_int(merged["large_file_threshold_mb"], "Large-file threshold", 16, 1_048_576)
    return {
        "default_output_path": _text(merged["default_output_path"], "Default output folder"),
        "default_preset": _text(merged["default_preset"], "Default preset"),
        "default_jpeg_quality": _optional_int(merged["default_jpeg_quality"], "JPEG quality", 1, 100),
        "default_dpi": _optional_int(merged["default_dpi"], "DPI", 1, 10000),
        "notify_on_finish": notify,
        "large_file_threshold_mb": threshold if threshold is not None else SETTINGS_DEFAULTS["large_file_threshold_mb"],
        "default_workers": _optional_int(merged["default_workers"], "Default workers", 1, 64),
        "log_dir": log_dir,
    }


class AppSettingsStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> Dict[str, Any]:
        """Saved settings, falling back to defaults for a missing or damaged file."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return dict(SETTINGS_DEFAULTS)
        if not isinstance(raw, dict):
            return dict(SETTINGS_DEFAULTS)
        known = {key: value for key, value in raw.items() if key in SETTINGS_DEFAULTS}
        try:
            return validate_settings(known)
        except ValueError:
            # Keep each valid field rather than losing everything to one bad value.
            settings = dict(SETTINGS_DEFAULTS)
            for key, value in known.items():
                try:
                    settings[key] = validate_settings({key: value})[key]
                except ValueError:
                    pass
            return settings

    def save(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        settings = validate_settings(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
        tmp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return settings
