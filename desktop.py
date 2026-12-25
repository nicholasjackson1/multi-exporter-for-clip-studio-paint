"""Desktop app: the local dashboard in its own window.

The packaged build makes two programs from this file: a windowed one, and a
console one (``clip-exporter-cli``) that offers the ``run.py`` commands and runs
the converter and file-dialog helpers. The server only listens on 127.0.0.1.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import webbrowser

from clip_converter.runtime import HELPER_FLAG, data_dir, run_helper

APP_TITLE = "Multi-Exporter for Clip Studio Paint"
HOST = "127.0.0.1"
PREFERRED_PORT = 8135  # a fixed port keeps the settings the page remembers
CLOSE_WAIT_SECONDS = 20.0
CLOSE_WARNING = "An export is still running. Closing the window cancels it. Close anyway?"


def start_server():
    """Start the dashboard on 127.0.0.1; returns the server (its port is ``server_port``)."""
    import run
    from web_app import apply_startup_settings, create_app
    from werkzeug.serving import make_server

    apply_startup_settings()
    port = 0 if run._is_port_open(HOST, PREFERRED_PORT) else PREFERRED_PORT
    server = make_server(HOST, port, create_app(), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def cancel_running_jobs(timeout: float = CLOSE_WAIT_SECONDS) -> None:
    """Cancel active jobs and give them time to remove their temporary files."""
    from web_app import manager

    for summary in manager.list_active_jobs():
        manager.cancel_job(summary.job_id)
    deadline = time.monotonic() + timeout
    while manager.list_active_jobs() and time.monotonic() < deadline:
        time.sleep(0.1)


def _message(text: str) -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, APP_TITLE, 0x40)
    else:
        print(text)
        input("Press Enter to stop the app. ")


def dropped_paths(event) -> list:
    """Full paths of the files in a pywebview drop event."""
    files = ((event or {}).get("dataTransfer") or {}).get("files") or []
    return [item["pywebviewFullPath"] for item in files if item.get("pywebviewFullPath")]


def enable_file_drop(window) -> None:
    """Hand dropped files to the page; only Python gets their full paths from the window."""
    from webview.dom import DOMEventHandler

    def on_drop(event):
        if ((event or {}).get("dataTransfer") or {}).get("files"):  # dropped text is handled by the page
            window.run_js(f"addDroppedPaths({json.dumps(dropped_paths(event))})")

    window.dom.document.events.drop += DOMEventHandler(on_drop, prevent_default=True)
    window.run_js("window.appWindowDrop = true")


def show_window(url: str) -> None:
    """Block until the app window closes."""
    import webview
    from web_app import manager

    window = webview.create_window(APP_TITLE, url, width=1440, height=960, min_size=(480, 600),
                                   background_color="#141312")

    def on_closing():
        # pywebview reads this right after the handler and asks only when it is set.
        window.confirm_close = bool(manager.list_active_jobs())

    window.events.closing += on_closing
    window.events.loaded += lambda: enable_file_drop(window)  # again after a page reload
    storage = data_dir(os.path.dirname(os.path.abspath(__file__))) / "webview"
    webview.start(private_mode=False, storage_path=str(storage),
                  localization={"global.quitConfirmation": CLOSE_WARNING})


def run_app() -> int:
    import run

    url = f"http://{HOST}:{PREFERRED_PORT}"
    if run._is_web_server_running(HOST, PREFERRED_PORT):
        webbrowser.open(url)  # already open: show that one instead of a second copy
        return 0
    server = start_server()
    url = f"http://{HOST}:{server.server_port}"
    try:
        try:
            show_window(url)
        except Exception as exc:
            # For example, the WebView2 runtime is missing. The dashboard still works in a browser.
            webbrowser.open(url)
            _message(f"The app window could not open ({exc}).\n\n{APP_TITLE} is running in your browser at {url}. "
                     "Keep this message open while you use it; closing it stops the app.")
        cancel_running_jobs()
    finally:
        server.shutdown()
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == [HELPER_FLAG]:
        return run_helper(args[1:])
    # A windowed program has no console streams, and libraries may still write to them.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if args:
        import run
        return run.main(args)
    return run_app()


if __name__ == "__main__":
    raise SystemExit(main())
