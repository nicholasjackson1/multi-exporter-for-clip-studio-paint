# Desktop app

Status: **built** with pywebview + PyInstaller (`desktop.py`, `packaging/clip-exporter.spec`,
`build-exe.bat`, `.github/workflows/windows.yml`). Not signed, by choice (no paid certificate). Not done: installer, auto-update.

How it works:

- `desktop.py` serves the dashboard on `127.0.0.1` (port 8135, or a free one if another program
  uses it) and shows it in a WebView2 window. If the window cannot open, it uses the browser.
- The build has two programs: the window, and the console `clip-exporter-cli`, which also runs the
  converter and file-dialog helpers (`clip_converter/runtime.py`).
- Presets, settings and job logs live in `%LOCALAPPDATA%\ClipStudioMultiExporter`.
- Dropped files: `desktop.py` receives their full paths and calls `addDroppedPaths` in the page.
- `scripts/check_packaged_app.py` checks a finished build.

The notes below are the decisions and open points behind it.

## Decision summary

- **Keep the Python engine.** Do not rewrite in Rust. The renderer's color accuracy is
  calibrated against native Clip Studio exports; a port would have to re-prove all of it
  (estimated 1–3 months, mostly `clip_render.py`, `flatten_outputs.py` and the vendored
  `clip_to_psd` PSD writer, which has no Rust library equivalent for layered PSD writing).
- **Wrap the existing Flask server + HTML UI in a desktop window.** Recommended first step:
  **pywebview + PyInstaller**.
- If the app later needs polished auto-updates, a macOS build or a nicer installer, move the
  shell to **Tauri** (or Electron) with the bundled Python as a sidecar process. The backend
  doesn't change.

## Options compared

| Option | How it works | Installer | Effort | Tradeoff |
|---|---|---|---|---|
| **pywebview + PyInstaller** (recommended) | Python opens a native window on Windows' built-in WebView2, pointed at the Flask UI | ~80–150 MB | Days | Fewest moving parts, all Python. Updates and installer polish are DIY. |
| Tauri + Python sidecar | Small Rust shell on WebView2 launches the bundled Python backend | ~90–160 MB | 1–2 weeks | Good installer and updater tooling; adds a Rust toolchain to the build. |
| Electron + Python sidecar | Bundled Chromium + Node.js launches the bundled Python backend | ~250–350 MB | 1–2 weeks | Most mature ecosystem (electron-builder, auto-update, signing); heaviest, two runtimes to ship. |
| PySide6 (Qt) | Native Qt UI in Python | ~150 MB+ | Weeks | Requires rewriting the UI and losing the current design. Not recommended. |
| Rust rewrite | Port everything | Small | 1–3 months | Faster and smaller, but fidelity must be re-verified from scratch. Not recommended. |

Middle ground if speed ever becomes the problem: port only the compositor (`clip_render`) to
Rust as a Python extension via PyO3, keeping everything else in Python.

## Original plan for the pywebview route

1. **Launcher script** (e.g. `desktop.py`): start Flask on `127.0.0.1` with a free random
   port in a background thread, wait until it responds, then open a `webview` window on it.
   Shut the server down when the window closes.
2. **File dialogs:** replace the Tk picker (`clip_converter/native_picker.py`) with
   pywebview's native `create_file_dialog` when running as the desktop app. Keep the Tk
   picker for the browser-based `run.py web` mode.
3. **Drag-and-drop:** pywebview exposes real dropped paths (`pywebviewFullPath`), which
   unblocks the drag-and-drop TODO item.
4. **PyInstaller spec:** include `static/`, the fonts, `vendor/clip_to_psd`, `presets.json`
   defaults, ICC profiles and the numpy/Pillow/psd-tools binaries. Prefer `--onedir` over
   `--onefile` (faster startup, fewer antivirus false positives).
5. **Writable data locations:** in a packaged app the install folder may be read-only. Move
   job logs (`logs/jobs/...`), presets and settings to `%LOCALAPPDATA%\Clip Studio
   Multi-Exporter\`, migrating existing files on first run without overwriting.
6. **Subprocesses:** anything that launches `python` or the vendored converter as a child
   process must work in a frozen build (`sys.frozen` / `sys.executable` handling,
   `multiprocessing.freeze_support()`).
7. **Installer:** Inno Setup or NSIS around the `--onedir` output.

## Must preserve (from AGENTS.md)

- Export pipeline, output file/path behavior, and visible failure/results reporting.
- **Local-only binding:** the server listens on `127.0.0.1` only, never `0.0.0.0`.
- Job logs and their JSONL schema.
- Current UI appearance (`static/darkroom.css`); no redesign as part of packaging.

## Release blockers to check first

- **Licenses:** confirm redistribution rights for the vendored `clip_to_psd`, the bundled
  Archivo fonts, and any ICC profiles; update `THIRD_PARTY_NOTICES.md`. See
  `PUBLIC_RELEASE_CHECKLIST.md`.
- **Code signing:** unsigned installers trigger Windows SmartScreen warnings. A code-signing
  certificate (or Azure Trusted Signing) is a real cost for a public release.
- **WebView2:** preinstalled on Windows 11 and current Windows 10; the installer should
  bootstrap it if missing.
- **Personal data:** keep machine-specific paths, local samples and `tests/local_samples.json`
  out of the build.

## Verification when this is built

- Run the focused tests and the converter suite on the source tree.
- Install the packaged build on a clean Windows user profile (or VM) without Python installed.
- Convert a single file and a recursive batch; compare outputs byte-for-byte or pixel-for-pixel
  against the same files exported by `run.py`.
- Confirm job logs, presets, retries and cancellation work, and that failures are shown in the UI.
- Confirm the server is unreachable from another machine on the network.
