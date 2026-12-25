from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

from .models import ConversionPreset

ALLOWED_PRESET_FIELDS = {
    "formats",
    "workers",
    "jpeg_quality",
    "dpi",
    "use_source_dpi",
    "overwrite",
    "blank_psd_preview",
    "layered_psd",
    "continue_on_error",
    "allow_large_file_parallelism",
    "recursive",
    "mirror_tree",
    "jpeg_max_edge",
    "jpeg_target_kb",
}
PRESET_METADATA_FIELDS = {"description"}
BUILTIN_PRESET_DESCRIPTIONS = {
    "psd_only": "Layered PSD for editing workflows.",
    "preview_bundle": "Layered PSD plus PNG and JPEG previews.",
    "print_bundle": "Layered PSD plus TIFF and PDF production files.",
    "large_clip_safe": "Single-worker PSD settings intended to reduce memory pressure on large files.",
    "email_jpeg": "Small JPEGs for email: long edge up to 2000 px and about 900 KB or less.",
}
BUILTIN_PRESET_NAMES = frozenset(BUILTIN_PRESET_DESCRIPTIONS)
PRESET_NAME_MAX_LENGTH = 60


def default_presets() -> Dict[str, Dict[str, object]]:
    return {
        "psd_only": {
            "formats": ["psd"],
            "workers": None,
            "jpeg_quality": 90,
            "dpi": 300,
            "use_source_dpi": False,
            "overwrite": False,
            "blank_psd_preview": False,
            "layered_psd": True,
            "continue_on_error": True,
            "allow_large_file_parallelism": False,
            "recursive": True,
            "mirror_tree": True,
        },
        "preview_bundle": {
            "formats": ["psd", "png", "jpeg"],
            "workers": None,
            "jpeg_quality": 90,
            "dpi": 300,
            "use_source_dpi": False,
            "overwrite": False,
            "blank_psd_preview": False,
            "layered_psd": True,
            "continue_on_error": True,
            "allow_large_file_parallelism": False,
            "recursive": True,
            "mirror_tree": True,
        },
        "print_bundle": {
            "formats": ["psd", "tiff", "pdf"],
            "workers": None,
            "jpeg_quality": 90,
            "dpi": 300,
            "use_source_dpi": False,
            "overwrite": False,
            "blank_psd_preview": False,
            "layered_psd": True,
            "continue_on_error": True,
            "allow_large_file_parallelism": False,
            "recursive": True,
            "mirror_tree": True,
        },
        "large_clip_safe": {
            "formats": ["psd"],
            "workers": 1,
            "jpeg_quality": 90,
            "dpi": 300,
            "use_source_dpi": True,
            "overwrite": False,
            "blank_psd_preview": True,
            "layered_psd": True,
            "continue_on_error": True,
            "allow_large_file_parallelism": False,
            "recursive": True,
            "mirror_tree": True,
        },
        "email_jpeg": {
            "formats": ["jpeg"],
            "workers": None,
            "jpeg_quality": 85,
            "dpi": 300,
            "use_source_dpi": False,
            "overwrite": False,
            "blank_psd_preview": False,
            "layered_psd": True,
            "continue_on_error": True,
            "allow_large_file_parallelism": False,
            "recursive": True,
            "mirror_tree": True,
            "jpeg_max_edge": 2000,
            "jpeg_target_kb": 900,
        },
    }


class PresetStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def ensure_exists(self) -> None:
        if self.path.exists():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.save_raw(default_presets())

    def load_raw(self) -> Dict[str, Dict[str, object]]:
        with self._lock:
            self.ensure_exists()
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return self.validate_raw(data)

    def load(self) -> Dict[str, ConversionPreset]:
        raw = self.load_raw()
        presets: Dict[str, ConversionPreset] = {}
        for name, payload in raw.items():
            settings = {key: value for key, value in payload.items() if key in ALLOWED_PRESET_FIELDS}
            preset = ConversionPreset(**settings).normalized()
            presets[name] = preset
        return presets

    def save_raw(self, data: Dict[str, Dict[str, object]]) -> None:
        with self._lock:
            validated = self.validate_raw(data)
            self._write_validated(validated)

    def create_custom(self, name: str, settings: object, description: str = "") -> Dict[str, Dict[str, object]]:
        clean_name = self._validate_name(name)
        clean_description = self._validate_description(description)
        record = self._normalize_record(settings, clean_description)
        with self._lock:
            presets = self.load_raw()
            if clean_name in BUILTIN_PRESET_NAMES:
                raise ValueError("Built-in presets are protected. Choose a different name.")
            self._ensure_name_available(presets, clean_name)
            presets[clean_name] = record
            self._write_validated(self.validate_raw(presets))
            return self.load_raw()

    def update_custom(
        self,
        current_name: str,
        new_name: str,
        settings: object,
        description: str = "",
    ) -> Dict[str, Dict[str, object]]:
        if current_name in BUILTIN_PRESET_NAMES:
            raise ValueError("Built-in presets cannot be edited.")
        clean_name = self._validate_name(new_name)
        clean_description = self._validate_description(description)
        record = self._normalize_record(settings, clean_description)
        with self._lock:
            presets = self.load_raw()
            if current_name not in presets:
                raise KeyError(f"Preset '{current_name}' not found.")
            if clean_name in BUILTIN_PRESET_NAMES:
                raise ValueError("Built-in preset names are reserved.")
            self._ensure_name_available(presets, clean_name, excluding=current_name)
            if clean_name != current_name:
                del presets[current_name]
            presets[clean_name] = record
            self._write_validated(self.validate_raw(presets))
            return self.load_raw()

    def delete_custom(self, name: str) -> Dict[str, Dict[str, object]]:
        if name in BUILTIN_PRESET_NAMES:
            raise ValueError("Built-in presets cannot be deleted.")
        with self._lock:
            presets = self.load_raw()
            if name not in presets:
                raise KeyError(f"Preset '{name}' not found.")
            del presets[name]
            self._write_validated(self.validate_raw(presets))
            return self.load_raw()

    @staticmethod
    def normalize_record(settings: object, description: str = "") -> Dict[str, object]:
        """Validate and normalize one preset record, including optional display metadata."""
        clean_description = PresetStore._validate_description(description)
        return PresetStore._normalize_record(settings, clean_description)

    def _write_validated(self, validated: Dict[str, Dict[str, object]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(validated, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _validate_name(name: object) -> str:
        if not isinstance(name, str):
            raise ValueError("Preset name must be text.")
        clean = name.strip()
        if not clean:
            raise ValueError("Preset name cannot be blank.")
        if len(clean) > PRESET_NAME_MAX_LENGTH:
            raise ValueError(f"Preset name must be {PRESET_NAME_MAX_LENGTH} characters or fewer.")
        if not re.fullmatch(r"[\w][\w .()-]*", clean, flags=re.UNICODE):
            raise ValueError("Preset name may use letters, numbers, spaces, periods, parentheses, underscores, and hyphens.")
        return clean

    @staticmethod
    def _validate_description(description: object) -> str:
        if not isinstance(description, str):
            raise ValueError("Preset description must be text.")
        clean = description.strip()
        if len(clean) > 240:
            raise ValueError("Preset description must be 240 characters or fewer.")
        return clean

    @staticmethod
    def _normalize_record(settings: object, description: str) -> Dict[str, object]:
        if not isinstance(settings, dict):
            raise ValueError("Preset settings must be an object.")
        unknown = set(settings) - ALLOWED_PRESET_FIELDS
        if unknown:
            raise ValueError(f"Preset has unknown fields: {sorted(unknown)}")
        try:
            normalized = asdict(ConversionPreset(**settings).normalized())
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        return {**normalized, "description": description}

    @staticmethod
    def _ensure_name_available(
        presets: Dict[str, Dict[str, object]], name: str, excluding: Optional[str] = None
    ) -> None:
        duplicate = next(
            (existing for existing in presets if existing != excluding and existing.casefold() == name.casefold()),
            None,
        )
        if duplicate is not None:
            raise ValueError(f"A preset named '{duplicate}' already exists.")

    def get_preset(self, name: Optional[str]) -> ConversionPreset:
        presets = self.load()
        if not name:
            return presets["psd_only"]
        if name not in presets:
            raise KeyError(f"Preset '{name}' not found.")
        return presets[name]

    def validate_raw(self, data: object) -> Dict[str, Dict[str, object]]:
        if not isinstance(data, dict):
            raise ValueError("Presets must be a JSON object keyed by preset name.")

        validated: Dict[str, Dict[str, object]] = {}
        for name, payload in data.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Preset names must be non-empty strings.")
            if not isinstance(payload, dict):
                raise ValueError(f"Preset '{name}' must be an object.")
            unknown = set(payload.keys()) - ALLOWED_PRESET_FIELDS - PRESET_METADATA_FIELDS
            if unknown:
                raise ValueError(f"Preset '{name}' has unknown fields: {sorted(unknown)}")
            settings = {key: value for key, value in payload.items() if key in ALLOWED_PRESET_FIELDS}
            description = payload.get("description", BUILTIN_PRESET_DESCRIPTIONS.get(name, ""))
            description = self._validate_description(description)
            preset = ConversionPreset(**settings).normalized()
            validated[name] = {**asdict(preset), "description": description}

        for default_name, default_payload in default_presets().items():
            if default_name in validated:
                continue
            preset = ConversionPreset(**default_payload).normalized()
            validated[default_name] = {
                **asdict(preset),
                "description": BUILTIN_PRESET_DESCRIPTIONS[default_name],
            }

        return validated
