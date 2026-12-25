# Technical guide

Details behind [Multi-Exporter for Clip Studio Paint](../README.md).

Local app for converting Clip Studio Paint `.clip` files to `.psd` and optional flattened outputs (`flat_psd`, `png`, `tiff`, `jpeg`, `pdf`).

Clip Studio Paint is a product of CELSYS, Inc. This project is independent and is not affiliated with or endorsed by CELSYS.

This app is path-based (local filesystem), supports single file or recursive batch conversion, and includes:
- CLI entrypoint (`run.py convert`)
- Local web UI (`run.py web`)
- Named JSON presets (`presets.json`)
- JSONL audit logs per job (`logs/jobs/<job_id>/events.jsonl`)
- Searchable job history, failed-file retries, and explicit job-log cleanup controls
- Preflight planning, environment diagnostics, and color-coded job outcomes
- Bounded batch scheduling, resumable job monitoring, and per-file recovery checkpoints

## How flattened exports are rendered

PNG, JPEG, TIFF, PDF and flat PSD outputs are composited directly from the `.clip`
file by `clip_converter/clip_render.py`, following Clip Studio's own rules: 8-bit
straight-alpha layers, CSP opacity, layer masks, all CSP blend modes, pass-through
and normal folders, clipping, paper/fill layers, and adjustment layers. Outputs embed
the canvas DPI (with **Use source DPI**) and an ICC profile, including flat PSD.
JPEGs keep full-resolution color (4:4:4, no chroma subsampling) so sharp
colored edges don't bleed; files are about 25% larger than with standard subsampling.

### Color profiles

Every output of a file, the layered PSD included, carries the same profile, and pixel
values are never converted. A canvas whose profile is a standard working space (sRGB,
Adobe RGB, Display P3, ...) keeps it. Desktop Clip Studio defaults new canvases to the
*monitor* profile (for example "Monitor 1-low"); Clip Studio's own exports of
such canvases are tagged sRGB with unchanged pixels, so the exporter does the same and
lists a warning. Embedding the monitor profile made color-managed viewers shift those
images by up to 65 code values in blue. Canvases without a profile stay untagged.

Measured against a native Clip Studio Paint 5.0.4 PNG export of a 9750 × 5850
painting that uses Tone Curve, Color Balance and Overlay layers, the exported PNG/TIFF
differs by a mean of 0.15–0.35 code values per channel and at most 4 (out of 255);
59–75% of pixels are identical per channel. The previous PSD-based route was off by
about 6 code values in red (Color Balance was dropped) with errors up to 96.

Checked against Clip Studio's own full-resolution JPEG exports of 17 paintings (Tone
Curve, Color Balance, Gradient Map, Overlay, Multiply, Screen): 15 differ by a mean of
0.3–1.1 code values per channel, about the JPEG noise of the reference itself. The two
others use Hue/Saturation/Luminosity and Levels and differ by 1–6.

Calibrated to native output: Tone Curve, Color Balance (every range, preserve
luminosity on and off; each channel is a black point, white point and gamma), Normal
and Overlay. Other blend modes use the standard formulas. Gradient Map (fitted to one
export), Levels, Brightness/Contrast and Hue/Saturation/Luminosity are
**approximations**: the file's results list a warning when one is used. Unsupported
adjustment types (posterize, binarize) are skipped with a warning, never silently. If a
document's structure can't be read directly, the file falls back to the legacy
PSD/psd-tools route with a visible warning.

The layered `psd` output is still produced by the vendored `clip_to_psd` converter for
editing in other apps; it is not used for flattened exports. Photoshop's Color Balance
math differs from Clip Studio's, so each Color Balance layer is written as a Curves
(mapping) adjustment layer holding the same per-channel tables the flattened exports
use; Photoshop then shows the same result. Photoshop redraws Hue/Saturation/Luminosity
and Gradient Map with its own formulas, so each visible layer of those types is stored as
a pixel layer named `... (baked)` holding the direct compositor's result (same position,
clipping, opacity and mask). It looks as in Clip Studio, but it is no longer an editable
adjustment and does not follow later edits to the layers below; the job lists which
layers were baked. Hidden ones are written as before. Levels uses Photoshop's own math.
The layered PSD's merged image (used by Explorer, Bridge and apps that read only the
flattened image) is the full-resolution render on white, unless **Blank PSD preview** is
on. If the direct compositor cannot read a file, the layered PSD stores Clip Studio's
low-resolution preview and keeps live adjustments, with a warning.

## Windows app

`build-exe.bat` (needs Python 3.12 or newer) builds a standalone app in `dist\Multi-Exporter for Clip Studio Paint`. Run `Multi-Exporter for Clip Studio Paint.exe` in that folder; keep the whole folder together. The computer that runs it does not need Python. The GitHub workflow **Windows tests and app build** builds and checks the same folder.

- The app opens the dashboard in its own window and stops when the window closes. It asks first if an export is running.
- Presets, settings and job logs are kept in `%LOCALAPPDATA%\ClipStudioMultiExporter`.
- `clip-exporter-cli.exe` in the same folder offers the command line described below (`clip-exporter-cli.exe convert ...`).
- The app is not code-signed, so Windows SmartScreen may warn on first start.
- The window uses Microsoft Edge WebView2, which is part of Windows 11 and current Windows 10. Without it, the dashboard opens in your browser.

## Quick Start from source

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### CLI

```powershell
python run.py convert "C:\path\input.clip" --output "C:\path\exports"
python run.py convert "C:\path\clips" --output "C:\path\exports" --formats psd,png,jpeg --preset preview_bundle
```

### Web UI

```powershell
python run.py web --host 127.0.0.1 --port 8135
```

Double-click `run-web.bat`. The launcher prefers this app's `.venv` Python environment and opens your default browser after the server is ready. Opening it again reuses the running server.

Address: `http://127.0.0.1:8135`. The direct `run.py web` command also opens the browser automatically.

The server is for this computer only. It answers only on local addresses and refuses requests sent by other websites. There is no login, so do not expose it to a network.

## Dashboard

The dashboard uses the "Darkroom" theme (`static/darkroom.css`, self-hosted Archivo and JetBrains Mono fonts under the SIL Open Font License, see `static/fonts/OFL-*.txt`). The input/output paths and export settings are remembered in this browser, so a page reload does not clear them.

**Start export** reviews the job first and starts it in the same click unless the review needs a decision: a blocking problem, outputs that already exist (choose Keep or Replace per file, then press Start export again) or low free disk space. While a job runs, the header shows a pulsing **Running** pill with elapsed time, the progress bar animates, the browser tab title shows the percentage, and long renders report progress within the current file. Reloading the page reconnects automatically to a job started from this browser. The event stream shows readable summaries; tick **Raw JSON** for the original log lines.

## Browse controls

**Add files** selects one or more local `.clip` paths; **Add folder** and **Choose folder** select an input or output directory. These controls bind before preset/history loading, so a failed startup request does not disable browsing. The form shows pending selection, cancellation and picker/network errors; canceling preserves existing paths. Selecting a path invalidates any previous job review.

On Windows, Tk dialogs run on the main thread of a short-lived Python process, instead of creating Tk interpreters in Flask request threads. The launcher bypasses the virtual-environment wrapper so a timeout stops the actual picker process. If Tk cannot be imported, a separate Windows PowerShell process uses an explicit STA thread and UTF-8 output. Cancellation and picker errors do not trigger another dialog. Other platforms retain Tk dialogs. A pending native dialog has a five-minute timeout. Automated tests cover launcher configuration and route/UI behavior; actual desktop selection must also be verified on the running Windows session.

## CLI Contract

Primary command:

```powershell
python run.py convert <input_path> --output <output_folder>
```

Supported options:
- `--formats psd,flat_psd,png,tiff,jpeg,pdf` (default: preset/default => `psd`)
- `--preset <name>`
- `--workers <n>`
- `--jpeg-quality <1-100>` (default: 90)
- `--dpi <int>` (default: 300)
- `--use-source-dpi` / `--no-use-source-dpi`
- `--overwrite` / `--no-overwrite`
- `--blank-psd-preview` / `--no-blank-psd-preview`
- `--layered-psd` / `--no-layered-psd` (PSD format supports layered output only)
- `--continue-on-error` / `--fail-fast`
- `--recursive` / `--no-recursive`
- `--mirror-tree` / `--no-mirror-tree`
- `--log-dir <path>`

Secondary command:

```powershell
python run.py web --host 127.0.0.1 --port 8135
```

## Presets

Stored in `presets.json` as a top-level object keyed by preset name.

Built-ins:
- `psd_only` — layered PSD for editing workflows.
- `preview_bundle` — PSD, PNG, and JPEG for review.
- `print_bundle` — PSD, TIFF, and PDF for production.
- `large_clip_safe` — PSD with one worker, source DPI, and a blank preview to reduce memory pressure.

In the web app, choose a preset to load its settings into the job form. You can adjust those values for one job without changing the saved preset. The preset summary shows its formats and key options; a change notice appears when the form no longer matches the selected preset, and **Reset** restores the saved values.

Use **Save current as preset** to save the current export settings and an optional description. Input and output folders are not included. Select a custom preset to edit or delete it; built-in presets are protected, but can be duplicated and customized. Preset names must be unique. Deleting a custom preset asks for confirmation and does not delete output files. The app warns and asks before starting a job when overwrite or large-file parallelism is enabled.

Custom presets remain in `presets.json` and are loaded when the app page opens. Existing JSON presets without descriptions continue to work. The UI does not yet import/export preset packs or choose a custom startup default; copy the JSON file to back up or transfer presets, and keep the matching names unique when combining files.

## Large File Behavior

- For large `.clip` inputs (>= `160 MiB`), a runtime safeguard limits workers so their estimated peak memory fits in three quarters of the free memory: about 12x the largest file per worker for layered PSD conversion, plus 18x for the one flattened render (measured 2026-10-17: about 9x and 11x). If free memory cannot be read, it uses `1` worker. The 2026-10-09 failures (190–239 MiB files) came from the earlier psd-tools renderer running several full-canvas composites at once; renders are still limited to one at a time.
- Preflight shows requested and effective workers. `.clip` file size only roughly predicts peak memory, so the estimates include a margin.
- **Allow large-file parallelism** overrides the safeguard and can increase memory use and crash risk. Keep it off unless you have a reason to accept that risk.
- Preflight, the override warning, and execution share the same `160 MiB` threshold. Flatten/render/export work is serialized process-wide even when the worker safeguard is overridden. A single complex canvas can still exceed available memory.
- PSD conversion timeout scales with source size (up to 12 hours max).
- Event stream emits `file_stage` events (`psd_conversion_started`, `flatten_started`) so long-running phases are visible.

## Cancellation

Cancel stops pending conversions and checks for cancellation at roughly 100 ms intervals while waiting for the flatten lock. Direct `.clip` rendering checks for cancellation before each layer of each tile. Image encoding and layered PSD writing are synchronous and cannot safely be interrupted in the current process. Cancellation is checked between these operations and before committing each flattened output. A canceled encoding removes its temporary file and preserves the previous destination; formats already committed remain in the results. The final atomic file replacement is a small non-interruptible boundary.

## Logs

Each job writes:
- `events.jsonl`: event stream (`job_started`, `heartbeat`, `file_started`, `warning`, `file_completed`, `file_failed`, `job_completed`, `job_canceled`)
- `summary.json`: aggregate counts and timestamps

Default log root:
`logs/jobs` in the project folder, or `%LOCALAPPDATA%\ClipStudioMultiExporter\logs\jobs` in the Windows app. **Settings** can choose another folder.

Use **History** to search jobs and inspect per-file/per-format results, errors, and warnings. The **Finished files** panel lists finished files during a run and offers **Open file** and **Open containing folder** for each exported output; these actions are also available when viewing saved results. Failed-file retry reuses the original export settings and always disables overwrite. Use **Logs** to set a retention period, preview eligible old job logs, and select the logs to delete; exported artwork is never included in cleanup. Retention is manual and does not delete logs automatically.

Before starting a job, **Review job** (or **Start export**, which reviews automatically) lists the selected inputs, planned output paths, existing output health, path collisions, available disk space, and a rough size estimate. Existing outputs default to **Keep existing / skip**; choose **Replace / regenerate** per output when you want that specific file replaced. Review the plan again after changing settings or paths. Starting with replacements selected or the large-file parallelism override enabled asks for confirmation. The estimate is informational because artwork and compression determine actual output sizes. **Diagnostics** reports Python/dependency and converter availability, input/output path access, free disk space, and available memory when the operating system exposes it.

The **Finished files** panel can filter finished inputs by outcome and copy a failure report. Error hints suggest common causes while preserving each original error. History offers **Reuse settings** or **Run again**; Run again fills the previous input/output paths and settings, then opens a fresh preflight for review. It does not start the job automatically, and overwrite starts disabled.

When a page is reloaded, the app offers to reconnect to jobs still running in the server process. If the server restarted, it offers the saved results for the last monitored job. The server checkpoints each finished input atomically, so completed, failed, skipped, and canceled outcomes can be recovered from an interrupted job. Event polling uses byte offsets so a long event history does not need to be reread from the beginning on each poll.

The manager retains all active jobs and at most 16 completed job records. Per-file results are read from disk on demand rather than retained in the manager. Eviction does not delete logs; History and saved-result monitoring use the log files. The event display keeps the most recent 500 events, with up to 4,000 characters per event and an omission notice. Full events remain in `events.jsonl`, pagination continues independently of the display limit, and the failed-file summary remains available.

Existing outputs are skipped only when their format checks pass. Corrupt or empty outputs are regenerated. Concurrent jobs with overlapping output folders are rejected, and temporary-file cleanup problems are recorded as per-file warnings and job events.

PSD/PSB checks validate the full header, section boundaries, and merged-image payload completeness (raw byte count, RLE row table and payload length, or ZIP checksum/end and decoded byte count) using bounded buffers without rendering layers. They do not guarantee that internal layer/resource records or RLE packets decode correctly, or that effects render faithfully. ZIP validation must stream the compressed image and can take time on large files. An explicit **Keep existing / skip** decision preserves that file even when its health check fails.

## Output Folder Behavior

For directory-based conversions, output may be inside or outside the input tree.

**Save in an Exports folder inside the source folder** (`--exports-folder` on the command line) needs no output path. Selected files export to `Exports` in the folder they came from; a selected folder gets one `Exports` folder that mirrors its subfolders. Photoshop files inside `Exports` folders are not used as sources.

If output is inside the input tree, the scanner automatically skips `.clip` files that are already under the output folder to avoid recursive re-processing.

## Limitations

Fidelity has been verified against one native Clip Studio export (see **How flattened exports are rendered**); documents relying on the approximated adjustments listed there may still differ slightly. Drag-and-drop needs the app window; a browser does not share the paths of dropped files.

Persistent Photoshop exports generated by the exporter have an adjacent `<name>.psd.clip-export.json` or `<name>.psb.clip-export.json` provenance record. Flattened exports never read an existing PSD; they always render from the source `.clip`. Existing final exports still follow Keep/Replace decisions.

Layered export recovery can try PSB but no longer reports an empty-bitmap preview fallback as a successful layered document. Protected alternate PSB destinations are not overwritten. Generated intermediates are structurally checked, source/converter identity is rechecked, and cancellation is observed before atomic commit. Truncated .clip chunk framing and converter ERROR/CRITICAL content messages fail conversion instead of being accepted as success. Framing checks do not validate every document feature; upstream unsupported-feature warnings still require review.

Cancellation cannot interrupt synchronous Photoshop payload validation, library rendering/encoding, or the final atomic replacement. Converter subprocess polling and source/provenance streaming observe cancellation. The 160 MiB worker safeguard limits workers by free memory; one complex document may still exceed RAM. Preflight disk estimates remain informational and do not reserve temporary space or guarantee peak resource usage.

Repeated explicit source paths are scheduled once. Destinations are checked again after encoding and before commit to protect a file created while encoding was running; explicit replacement still works. SQLite cleanup failures are returned as warnings instead of being silently discarded. These checks do not lock out unrelated external writers during the final filesystem operation.

- Layered PSD fidelity depends on upstream `clip_to_psd` (with local patches for Color Balance, baked Hue/Saturation/Luminosity and Gradient Map layers, the ICC profile and the merged image); unsupported adjustment layers are reported as warnings.
- Layer borders (**Border effect: Edge**) are rendered on layers and folders, within 2 code values of native Clip Studio Paint exports of a test chart (3 to 25 px, with and without anti-aliasing, masks, clipping, semi-transparent paint). **Watercolor edge** and **Tone** are left out with a warning. In the layered PSD a border is a Photoshop stroke, with slightly different edge smoothing. If the bordered layer is below 100% opacity, its paint looks more transparent in Photoshop, because Clip Studio Paint shows the border color through it.
- Text and vector layers use the raster cache Clip Studio saves in the file.
- PSD output is layered (from upstream `clip_to_psd`).
- Non-PSD outputs are flattened composites (not layered). `flat_psd` writes a single-layer PSD named `*_flat.psd`.
- Vector and animation/timeline data are not guaranteed in outputs.

## Vendor Update

Vendored files live in `vendor/clip_to_psd/`.

To refresh from a local checkout of `dobrokot/clip_to_psd`:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/update_vendor.ps1 -UpstreamPath "C:\path\to\clip_to_psd" -UpstreamRef "<commit-or-tag>"
```

See `THIRD_PARTY_NOTICES.md` for attribution/license. The vendored script carries local
patches (marked `Multi-Exporter for Clip Studio Paint local patch`, listed in
`THIRD_PARTY_NOTICES.md`); re-apply them after an update. `tests/test_clip_render.py`
fails if the Color Balance tables drift apart.

## Local failure diagnostics

Unexpected conversion, rendering, encoding, worker and job failures write chained Python tracebacks and safe stage/format/source/job context to `<log_dir>/_failure_diagnostics/failure-*.json`. Render/encode failures include available image dimensions; reports include an OS memory snapshot and free log-volume disk space. Child-process failures retain their stderr Python traceback, exit code, PID, version and elapsed time while the UI receives a concise error. Existing PSD-to-PSB retry matching is preserved. Frame locals, environment, artwork pixels, source payloads and arbitrary stdout are not collected. Error text and tracebacks can contain local paths; these are local diagnostic files.

This diagnostic store retains at most 64 reports of at most 256 KiB each per log root (16 MiB), shared across jobs in the running process. Older diagnostic reports rotate independently of job history, so old event links may expire. Extremely large tracebacks are marked `traceback_truncated`; events retain only a short preview. Existing job history/summary retention is unchanged. Unwritable diagnostic storage is reported when possible and does not replace the original file error. Memory/free-disk values are failure-time observations, not process peaks, reservations or safe-capacity guarantees.

The 160 MiB memory-based worker safeguard reduces concurrent pressure but cannot guarantee a complex canvas fits memory; no automatic downscaling or resolution limit is applied.

## Curves mapping compatibility

The application temporarily supplies a Curves mapping handler during its serialized psd-tools render and restores the original registry handler even on failure. Installed packages and PSD resources are not modified. Point curves delegate to the installed compositor unchanged; other adjustments, blending and ICC behavior are unchanged.

Supported mappings are 8-bit RGB version-1 Curves resources with version-3 extra records containing unique channel indices 0 (master), 1 (red), 2 (green), 3 (blue), and exactly 256 integer output bytes per table. Input byte `i` selects output `table[i]`; individual channel tables apply first, master last, following the existing compositor order. Identity tables leave fractional color values untouched; alpha is never mapped. Fractional composited inputs are rounded to the nearest byte (half upward) for non-identity lookup. This is an explicit application convention; native equivalence at fractional inputs, masks or partial adjustment opacity has not been established. Malformed or unsupported mapping modes/depths/metadata fail with diagnostics rather than silently losing the adjustment.

Disposable tests establish exact table transformations and unchanged alpha/unaffected channels. Existing float32 adjustment blending and truncating image-byte conversion can produce a one-code-value RGB difference at the final PNG boundary; this compatibility fix does not alter blending to conceal it. JPEG remains lossy and uses the existing white matte. Broad native Curves fidelity has not been established.

This integration depends on psd-tools' private adjustment registry/alpha helper. All application renders use the scoped, locked integration; independent threads compositing directly through psd-tools in the same process could observe its temporary handler. `requirements.txt` therefore pins psd-tools; revalidate this integration before updating it.

## License

MIT; see [LICENSE](../LICENSE). Third-party components are listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
