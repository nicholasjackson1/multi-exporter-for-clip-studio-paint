"""Where files live and how helper scripts start, from source and in the packaged app."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from .browse_state import default_browse_state_path

HELPER_FLAG = "--clip-helper"
HELPERS = ("fast_vendor", "native_picker")
# The packaged window has no console, so helpers run through the console program beside it.
HELPER_EXE_STEM = "clip-exporter-cli"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def data_dir(app_dir: Path) -> Path:
    """Folder for presets and job logs: the project folder, or the user profile when
    packaged (the install folder can be read-only and is replaced by updates)."""
    return default_browse_state_path().parent if is_frozen() else Path(app_dir)


def helper_command(name: str, python: str = "") -> List[str]:
    """Command prefix that runs ``clip_converter/<name>.py`` in a separate process."""
    if name not in HELPERS:
        raise ValueError(f"Unknown helper: {name}")
    if is_frozen():
        current = Path(sys.executable)
        return [str(current.with_name(HELPER_EXE_STEM + current.suffix)), HELPER_FLAG, name]
    return [python or sys.executable, str(Path(__file__).with_name(f"{name}.py"))]


def run_helper(argv: List[str]) -> int:
    """Entry point for ``--clip-helper <name> ...`` in the packaged app."""
    name = argv[0] if argv else ""
    if name not in HELPERS:
        raise SystemExit(f"Unknown helper: {name}")
    sys.argv = [name] + argv[1:]
    if name == "fast_vendor":
        from . import fast_vendor as helper
    else:
        from . import native_picker as helper
    helper.main()
    return 0
