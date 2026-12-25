from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

SUPPORTED_FORMATS: Set[str] = {"psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf"}


JPEG_MAX_EDGE_RANGE = (64, 30000)
JPEG_TARGET_KB_RANGE = (20, 100000)


def normalize_jpeg_limit(value, name: str, bounds) -> Optional[int]:
    """None/0 mean "off"; otherwise a whole number inside bounds."""
    if value is None or value == "" or value == 0:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number.")
    number = int(value)
    if number != float(value) or not bounds[0] <= number <= bounds[1]:
        raise ValueError(f"{name} must be between {bounds[0]} and {bounds[1]}, or empty for no limit.")
    return number


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def normalize_formats(formats: List[str]) -> List[str]:
    normalized: List[str] = []
    seen: Set[str] = set()
    for raw in formats:
        fmt = raw.strip().lower()
        if fmt == "jpg":
            fmt = "jpeg"
        if not fmt:
            continue
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format '{raw}'. Supported: {sorted(SUPPORTED_FORMATS)}")
        if fmt in seen:
            continue
        seen.add(fmt)
        normalized.append(fmt)
    if not normalized:
        raise ValueError("At least one output format must be specified.")
    return normalized


@dataclass
class ConversionPreset:
    formats: List[str] = field(default_factory=lambda: ["psd"])
    workers: Optional[int] = None
    jpeg_quality: int = 90
    dpi: int = 300
    use_source_dpi: bool = False
    overwrite: bool = False
    blank_psd_preview: bool = False
    layered_psd: bool = True
    continue_on_error: bool = True
    allow_large_file_parallelism: bool = False
    recursive: bool = True
    mirror_tree: bool = True
    jpeg_max_edge: Optional[int] = None
    jpeg_target_kb: Optional[int] = None

    def normalized(self) -> "ConversionPreset":
        data = asdict(self)
        data["formats"] = normalize_formats(self.formats)
        boolean_fields = (
            "use_source_dpi",
            "overwrite",
            "blank_psd_preview",
            "layered_psd",
            "continue_on_error",
            "allow_large_file_parallelism",
            "recursive",
            "mirror_tree",
        )
        for field_name in boolean_fields:
            if not isinstance(data[field_name], bool):
                raise ValueError(f"{field_name} must be a boolean.")
        workers = data.get("workers")
        if workers is not None and int(workers) < 1:
            raise ValueError("workers must be >= 1.")
        jpeg_quality = int(data["jpeg_quality"])
        if jpeg_quality < 1 or jpeg_quality > 100:
            raise ValueError("jpeg_quality must be between 1 and 100.")
        dpi = int(data["dpi"])
        if dpi < 1:
            raise ValueError("dpi must be >= 1.")
        data["workers"] = int(workers) if workers is not None else None
        data["jpeg_quality"] = jpeg_quality
        data["dpi"] = dpi
        data["jpeg_max_edge"] = normalize_jpeg_limit(data["jpeg_max_edge"], "jpeg_max_edge", JPEG_MAX_EDGE_RANGE)
        data["jpeg_target_kb"] = normalize_jpeg_limit(data["jpeg_target_kb"], "jpeg_target_kb", JPEG_TARGET_KB_RANGE)
        return ConversionPreset(**data)


@dataclass
class ConversionRequest:
    input_path: str
    output_path: str
    formats: List[str]
    workers: int
    input_paths: Optional[List[str]] = None
    output_actions: Optional[Dict[str, str]] = None
    jpeg_quality: int = 90
    dpi: int = 300
    use_source_dpi: bool = False
    overwrite: bool = False
    blank_psd_preview: bool = False
    layered_psd: bool = True
    continue_on_error: bool = True
    allow_large_file_parallelism: bool = False
    recursive: bool = True
    mirror_tree: bool = True
    log_dir: str = "logs/jobs"
    preset_name: Optional[str] = None
    jpeg_max_edge: Optional[int] = None
    jpeg_target_kb: Optional[int] = None
    # Export into an "Exports" folder inside each source folder (output_path is then derived).
    exports_in_source: bool = False
    # Folders the selected files were found in, so a retry of some files keeps their output paths.
    source_folders: Optional[List[str]] = None

    def validated(self) -> "ConversionRequest":
        req = ConversionRequest(**asdict(self))
        req.formats = normalize_formats(req.formats)
        if req.input_paths is not None:
            req.input_paths = [str(path).strip() for path in req.input_paths if str(path).strip()]
            if not req.input_paths:
                req.input_paths = None
        if req.source_folders is not None:
            if not isinstance(req.source_folders, list) or not all(isinstance(item, str) for item in req.source_folders):
                raise ValueError("source_folders must be a list of folder paths.")
            req.source_folders = [item for item in req.source_folders if item.strip()] or None
        if req.output_actions is not None:
            if not isinstance(req.output_actions, dict):
                raise ValueError("output_actions must be an object keyed by output path.")
            normalized_actions = {}
            for path, action in req.output_actions.items():
                if not isinstance(path, str) or not path.strip():
                    raise ValueError("output_actions keys must be non-empty output paths.")
                if not isinstance(action, str) or action not in {"skip", "replace"}:
                    raise ValueError("output_actions values must be 'skip' or 'replace'.")
                normalized_actions[path] = action
            req.output_actions = normalized_actions
        if req.workers < 1:
            raise ValueError("workers must be >= 1.")
        if req.jpeg_quality < 1 or req.jpeg_quality > 100:
            raise ValueError("jpeg_quality must be between 1 and 100.")
        if req.dpi < 1:
            raise ValueError("dpi must be >= 1.")
        req.jpeg_max_edge = normalize_jpeg_limit(req.jpeg_max_edge, "jpeg_max_edge", JPEG_MAX_EDGE_RANGE)
        req.jpeg_target_kb = normalize_jpeg_limit(req.jpeg_target_kb, "jpeg_target_kb", JPEG_TARGET_KB_RANGE)
        for field_name in (
            "use_source_dpi",
            "overwrite",
            "blank_psd_preview",
            "layered_psd",
            "continue_on_error",
            "allow_large_file_parallelism",
            "recursive",
            "mirror_tree",
            "exports_in_source",
        ):
            if not isinstance(getattr(req, field_name), bool):
                raise ValueError(f"{field_name} must be a boolean.")
        if "psd" in req.formats and not req.layered_psd:
            raise ValueError("Flattened PSD export is not supported. Enable layered_psd or remove psd from formats.")
        if "psb" in req.formats and not req.layered_psd:
            raise ValueError("Flattened PSB export is not supported. Enable layered_psd or remove psb from formats.")
        if "psd" in req.formats and "psb" in req.formats:
            raise ValueError("Choose either psd or psb as layered Photoshop output, not both.")
        return req


@dataclass
class FileTask:
    input_path: str
    output_base_path: str

    @property
    def input_file(self) -> Path:
        return Path(self.input_path)

    @property
    def output_base(self) -> Path:
        return Path(self.output_base_path)

    @property
    def output_psd_path(self) -> Path:
        return self.output_base.with_name(f"{self.output_base.name}.psd")

    def output_path_for(self, fmt: str) -> Path:
        normalized = "jpeg" if fmt == "jpg" else fmt
        if normalized == "flat_psd":
            return self.output_base.with_name(f"{self.output_base.name}_flat.psd")
        return self.output_base.with_name(f"{self.output_base.name}.{normalized}")


@dataclass
class FormatResult:
    format: str
    path: str
    status: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileTaskResult:
    input_path: str
    status: str
    duration_ms: int
    outputs: List[FormatResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    warning_details: List[Dict[str, Optional[str]]] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["outputs"] = [item.to_dict() for item in self.outputs]
        return payload


@dataclass
class WarningEvent:
    file_path: str
    message: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ErrorEvent:
    file_path: str
    message: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class JobSummary:
    job_id: str
    status: str
    created_at: str = field(default_factory=utc_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    total_files: int = 0
    completed_files: int = 0
    failed_files: int = 0
    skipped_files: int = 0
    canceled_files: int = 0
    warning_count: int = 0
    error_count: int = 0
    request: Optional[Dict[str, Any]] = None
    summary_path: Optional[str] = None
    events_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversionJob:
    summary: JobSummary
    results: List[FileTaskResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "results": [item.to_dict() for item in self.results],
        }
