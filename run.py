from __future__ import annotations

import argparse
import socket
import json
import threading
import time
import webbrowser
from urllib.request import urlopen
from pathlib import Path
from typing import Dict, Optional

from clip_converter.job_manager import run_conversion_sync
from clip_converter.preset_store import PresetStore
from clip_converter.runtime import data_dir
from clip_converter.request_builder import build_request, parse_formats_value

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = data_dir(APP_DIR)
DEFAULT_LOG_DIR = DATA_DIR / "logs" / "jobs"
DEFAULT_PRESETS_PATH = DATA_DIR / "presets.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clip Studio .clip multi-export tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    convert = subparsers.add_parser("convert", help="Convert one file or a folder tree.")
    convert.add_argument("input_path", help="Input .clip/.psd/.psb file or folder")
    destination = convert.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", help="Output folder path")
    destination.add_argument("--exports-folder", action="store_true",
                             help="Save in an Exports folder inside the source folder")
    convert.add_argument("--preset", default=None, help="Preset name from presets.json")
    convert.add_argument("--formats", default=None, help="Comma-separated formats: psd,psb,flat_psd,png,tiff,jpeg,pdf")
    convert.add_argument("--workers", type=int, default=None, help="Number of parallel workers")
    convert.add_argument("--jpeg-quality", type=int, default=None, help="JPEG quality (1-100)")
    convert.add_argument("--dpi", type=int, default=None, help="Export DPI")
    convert.add_argument("--jpeg-max-edge", type=int, default=None,
                         help="Shrink JPEG output so its long edge is at most this many pixels (0 = full size)")
    convert.add_argument("--jpeg-target-kb", type=int, default=None,
                         help="Lower JPEG quality as needed to fit this size in KB (0 = no limit)")
    convert.add_argument("--log-dir", default=None, help="Job log root directory")
    convert.add_argument("--vendor-script", default=None, help="Override vendor clip_to_psd.py path")

    convert.add_argument("--overwrite", dest="overwrite", action="store_true")
    convert.add_argument("--no-overwrite", dest="overwrite", action="store_false")
    convert.set_defaults(overwrite=None)

    convert.add_argument("--use-source-dpi", dest="use_source_dpi", action="store_true")
    convert.add_argument("--no-use-source-dpi", dest="use_source_dpi", action="store_false")
    convert.set_defaults(use_source_dpi=None)

    convert.add_argument("--blank-psd-preview", dest="blank_psd_preview", action="store_true")
    convert.add_argument("--no-blank-psd-preview", dest="blank_psd_preview", action="store_false")
    convert.set_defaults(blank_psd_preview=None)

    convert.add_argument("--layered-psd", dest="layered_psd", action="store_true")
    convert.add_argument("--no-layered-psd", dest="layered_psd", action="store_false")
    convert.set_defaults(layered_psd=None)

    convert.add_argument("--continue-on-error", dest="continue_on_error", action="store_true")
    convert.add_argument("--fail-fast", dest="continue_on_error", action="store_false")
    convert.set_defaults(continue_on_error=None)

    convert.add_argument("--allow-large-file-parallelism", dest="allow_large_file_parallelism", action="store_true")
    convert.add_argument("--no-allow-large-file-parallelism", dest="allow_large_file_parallelism", action="store_false")
    convert.set_defaults(allow_large_file_parallelism=None)

    convert.add_argument("--recursive", dest="recursive", action="store_true")
    convert.add_argument("--no-recursive", dest="recursive", action="store_false")
    convert.set_defaults(recursive=None)

    convert.add_argument("--mirror-tree", dest="mirror_tree", action="store_true")
    convert.add_argument("--no-mirror-tree", dest="mirror_tree", action="store_false")
    convert.set_defaults(mirror_tree=None)

    web = subparsers.add_parser("web", help="Run local web UI")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8135)

    return parser


def _build_overrides(args: argparse.Namespace) -> Dict[str, object]:
    overrides: Dict[str, object] = {
        "workers": args.workers,
        "jpeg_quality": args.jpeg_quality,
        "dpi": args.dpi,
        "jpeg_max_edge": getattr(args, "jpeg_max_edge", None),
        "jpeg_target_kb": getattr(args, "jpeg_target_kb", None),
        "use_source_dpi": args.use_source_dpi,
        "overwrite": args.overwrite,
        "blank_psd_preview": args.blank_psd_preview,
        "layered_psd": args.layered_psd,
        "continue_on_error": args.continue_on_error,
        "allow_large_file_parallelism": args.allow_large_file_parallelism,
        "recursive": args.recursive,
        "mirror_tree": args.mirror_tree,
        "log_dir": args.log_dir,
    }
    formats = parse_formats_value(args.formats)
    if formats is not None:
        overrides["formats"] = formats
    return overrides


def run_convert(args: argparse.Namespace) -> int:
    preset_store = PresetStore(DEFAULT_PRESETS_PATH)
    overrides = _build_overrides(args)
    request = build_request(
        input_path=args.input_path,
        output_path=args.output or "",
        exports_in_source=getattr(args, "exports_folder", False),
        preset_name=args.preset,
        preset_store=preset_store,
        overrides=overrides,
        default_log_dir=DEFAULT_LOG_DIR,
    )

    vendor = Path(args.vendor_script).resolve() if args.vendor_script else None
    result = run_conversion_sync(request, vendor_script=vendor)

    summary = result.summary
    print(f"Job ID: {summary.job_id}")
    print(f"Status: {summary.status}")
    print(
        "Files: "
        f"total={summary.total_files} "
        f"completed={summary.completed_files} "
        f"failed={summary.failed_files} "
        f"skipped={summary.skipped_files} "
        f"canceled={summary.canceled_files}"
    )
    print(f"Events log: {summary.events_path}")
    print(f"Summary log: {summary.summary_path}")

    if summary.failed_files:
        print("Failed files:")
        for item in result.results:
            if item.status == "failed":
                print(f"- {item.input_path}: {item.error}")

    if summary.status == "completed" and summary.failed_files == 0:
        return 0
    return 1


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.35)
        try:
            sock.connect((host, int(port)))
            return True
        except OSError:
            return False


def _is_web_server_running(host: str, port: int) -> bool:
    """True when this app (not just any program) answers on the port."""
    if not _is_port_open(host, port):
        return False
    try:
        with urlopen(f"http://{host}:{port}/api/health", timeout=2) as response:
            return json.load(response).get("service") == "clip-converter"
    except Exception:
        return False


def _open_when_ready(url: str, stopped: threading.Event) -> None:
    deadline = time.monotonic() + 60
    while not stopped.is_set() and time.monotonic() < deadline:
        try:
            with urlopen(url + "/api/health", timeout=1) as response:
                health = json.load(response)
            if health.get("ok") and health.get("service") == "clip-converter":
                if not webbrowser.open(url):
                    print(f"Could not open the browser automatically. Open {url}")
                return
        except Exception:
            pass
        stopped.wait(0.25)
    if not stopped.is_set():
        print(f"Startup is taking longer than expected. Open {url} when ready.")


def run_web(args: argparse.Namespace) -> int:
    if _is_web_server_running(args.host, args.port):
        url = f"http://{args.host}:{args.port}"
        print(f"Server already running at {url}")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        return 0

    if _is_port_open(args.host, args.port):
        print(f"Port {args.port} is used by another program. Close it, or choose another port with --port.")
        return 1

    from web_app import apply_startup_settings, create_app

    apply_startup_settings()
    app = create_app(allowed_hosts=[args.host])
    stopped = threading.Event()
    opener = threading.Thread(
        target=_open_when_ready,
        args=(f"http://{args.host}:{args.port}", stopped),
        daemon=True,
    )
    opener.start()
    try:
        app.run(host=args.host, port=args.port, debug=False)
    finally:
        stopped.set()
        opener.join(timeout=2)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        return run_convert(args)
    if args.command == "web":
        return run_web(args)

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
