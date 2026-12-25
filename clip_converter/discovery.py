from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import ConversionRequest, FileTask

OUTPUT_FILE_EXTENSIONS = {".psd", ".png", ".tiff", ".tif", ".jpeg", ".jpg", ".pdf"}
PHOTOSHOP_INPUT_EXTENSIONS = {".psd", ".psb"}
INPUT_FILE_EXTENSIONS = {".clip"} | PHOTOSHOP_INPUT_EXTENSIONS
INPUT_TYPES_LABEL = ".clip, .psd or .psb"
EXPORTS_FOLDER = "Exports"


def is_photoshop_input(path: Path) -> bool:
    return Path(path).suffix.lower() in PHOTOSHOP_INPUT_EXTENSIONS


def _check_input_file(path: Path) -> None:
    if path.suffix.lower() not in INPUT_FILE_EXTENSIONS:
        raise ValueError(f"Input file must be a {INPUT_TYPES_LABEL} file: {path}")


def _export_stem(path: Path) -> str:
    """Name a .clip export would have, without its format suffix (e.g. "Art_flat" -> "art")."""
    stem = path.stem
    if stem.lower().endswith("_flat"):
        stem = stem[:-5]
    return stem.casefold()


def discover_clip_files(input_path: Path, recursive: bool = True) -> List[Path]:
    """Supported input files under a folder (or the single file given).

    A .psd/.psb named like a .clip in the same scan is almost always an export
    of that .clip (beside it, or in an Exports folder inside the tree), so the
    .clip is used and the Photoshop file is left out.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        _check_input_file(input_path)
        return [input_path.resolve()]

    pattern = "**/*" if recursive else "*"
    candidates = [path for path in input_path.glob(pattern)
                  if path.suffix.lower() in INPUT_FILE_EXTENSIONS and path.is_file()]
    clip_stems = {path.stem.casefold() for path in candidates if path.suffix.lower() == ".clip"}
    files = sorted(
        path.resolve() for path in candidates
        if not (is_photoshop_input(path) and _export_stem(path) in clip_stems)
    )
    if not files:
        raise FileNotFoundError(f"No {INPUT_TYPES_LABEL} files found under: {input_path}")
    return files


def _build_unique_base(base: Path, used: Dict[str, int]) -> Path:
    key = str(base).lower()
    if key not in used:
        used[key] = 1
        return base
    index = used[key]
    used[key] = index + 1
    return base.parent / f"{base.name}__{index}"


def _is_within_tree(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _containing_folder(path: Path, folders: Optional[List[str]]) -> Optional[Path]:
    for folder in folders or []:
        resolved = Path(folder).expanduser().resolve(strict=False)
        if _is_within_tree(resolved, path):
            return resolved
    return None


def _source_folder(entry: Path, source_folders: Optional[List[str]] = None) -> Path:
    """The selected folder itself, or the folder a selected file came from."""
    entry = Path(entry).expanduser().resolve(strict=False)
    if entry.is_dir():
        return entry
    return _containing_folder(entry, source_folders) or entry.parent


def output_roots(request: ConversionRequest) -> List[Path]:
    """Every folder this request writes into (several only with exports_in_source)."""
    if not request.exports_in_source:
        return [Path(request.output_path)]
    entries = request.input_paths or [request.input_path]
    roots = {}
    for entry in entries:
        root = _source_folder(Path(entry), request.source_folders) / EXPORTS_FOLDER
        roots.setdefault(os.path.normcase(str(root)), root)
    return list(roots.values())


def common_source_folder(entries: List[Path]) -> Optional[Path]:
    """Folder whose tree a selection of files and folders is mirrored from; None across drives."""
    try:
        return Path(os.path.commonpath([str(Path(entry).resolve().parent) for entry in entries])).resolve()
    except ValueError:
        return None


def tasks_for_request(request: ConversionRequest) -> Tuple[List[FileTask], Path]:
    return build_file_tasks(
        Path(request.input_path),
        Path(request.output_path),
        recursive=request.recursive,
        mirror_tree=request.mirror_tree,
        explicit_files=[Path(path) for path in request.input_paths] if request.input_paths else None,
        exports_in_source=request.exports_in_source,
        source_folders=request.source_folders,
    )


def _build_source_export_tasks(entries: List[Path], recursive: bool, mirror_tree: bool,
                               source_folders: Optional[List[str]]) -> Tuple[List[FileTask], Path]:
    """Tasks that write into an Exports folder inside each source folder."""
    tasks: List[FileTask] = []
    used_output_bases: Dict[str, int] = {}
    seen_sources = set()
    for entry in entries:
        folder = _source_folder(entry, source_folders)
        root = folder / EXPORTS_FOLDER
        if root.is_file():
            raise ValueError(f"Output path points to a file and must be a folder: {root}")
        for path in discover_clip_files(entry, recursive=recursive):
            relative = path.relative_to(folder)
            # Earlier exports are not sources: this job's own folder, and Photoshop files in nested ones.
            if Path(entry).is_dir() and (_is_within_tree(root, path) or (
                    is_photoshop_input(path)
                    and EXPORTS_FOLDER.casefold() in (part.casefold() for part in relative.parts[:-1]))):
                continue
            key = os.path.normcase(str(path))
            if key in seen_sources:
                continue
            seen_sources.add(key)
            base = (root / relative).with_suffix("") if mirror_tree else root / path.stem
            tasks.append(FileTask(input_path=str(path),
                                  output_base_path=str(_build_unique_base(base, used_output_bases))))
    if not tasks:
        raise FileNotFoundError(f"No {INPUT_TYPES_LABEL} files found outside the {EXPORTS_FOLDER} folder: {entries[0]}")
    return tasks, _source_folder(entries[0], source_folders)


def build_file_tasks(
    input_path: Path,
    output_path: Path,
    recursive: bool = True,
    mirror_tree: bool = True,
    explicit_files: Optional[List[Path]] = None,
    exports_in_source: bool = False,
    source_folders: Optional[List[str]] = None,
) -> Tuple[List[FileTask], Path]:
    input_path = Path(input_path)
    if exports_in_source:
        return _build_source_export_tasks(explicit_files or [input_path], recursive, mirror_tree, source_folders)
    output_path = Path(output_path)
    files: List[Path]
    if explicit_files:
        files = []
        seen_sources = set()
        for candidate in explicit_files:
            path = Path(candidate)
            if not path.exists():
                raise FileNotFoundError(f"Input path does not exist: {path}")
            for resolved in discover_clip_files(path, recursive=recursive):
                key = os.path.normcase(str(resolved))
                if key not in seen_sources:
                    seen_sources.add(key)
                    files.append(resolved)
    else:
        files = discover_clip_files(input_path, recursive=recursive)

    tasks: List[FileTask] = []
    used_output_bases: Dict[str, int] = {}

    if output_path.suffix.lower() in OUTPUT_FILE_EXTENSIONS:
        raise ValueError("Output path must be a folder, not a file path.")

    if output_path.exists() and output_path.is_file():
        raise ValueError(f"Output path points to a file and must be a folder: {output_path}")

    if explicit_files is None and input_path.is_file():
        source = files[0]
        output_base = (output_path / source.stem).resolve()
        output_base = _build_unique_base(output_base, used_output_bases)
        tasks.append(FileTask(input_path=str(source), output_base_path=str(output_base)))
        return tasks, source.parent.resolve()

    cross_drive_explicit_files = False
    if explicit_files:
        original_folder = _containing_folder(files[0], source_folders)
        if original_folder and all(_is_within_tree(original_folder, path) for path in files):
            source_root = original_folder
        else:
            source_root = common_source_folder(explicit_files)
        if source_root is None:
            # Windows cannot compute a common path across drive roots. For
            # explicit selections, retain each drive's relative tree below.
            source_root = Path(files[0].anchor).resolve() if files[0].anchor else files[0].parent.resolve()
            cross_drive_explicit_files = True
    else:
        source_root = input_path.resolve()
    output_root = output_path.resolve()

    # Output folders inside the input tree are allowed.
    # If so, skip any .clip files that already live under the output folder
    # to avoid recursively re-processing exported areas.
    if _is_within_tree(source_root, output_root):
        files = [path for path in files if not _is_within_tree(output_root, path)]
        if not files:
            raise FileNotFoundError(
                f"No {INPUT_TYPES_LABEL} files found under input after excluding output folder: {output_root}"
            )

    for file_path in files:
        if mirror_tree:
            if cross_drive_explicit_files:
                try:
                    relative = file_path.relative_to(source_root)
                except ValueError:
                    drive_label = file_path.drive.rstrip(":\\/") or "external"
                    relative = Path(drive_label, *file_path.parts[1:])
            else:
                relative = file_path.relative_to(source_root)
            output_base = (output_root / relative).with_suffix("")
        else:
            output_base = output_root / file_path.stem
        output_base = _build_unique_base(output_base, used_output_bases)
        tasks.append(FileTask(input_path=str(file_path), output_base_path=str(output_base)))

    return tasks, source_root
