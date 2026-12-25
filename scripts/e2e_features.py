r"""End-to-end checks for the Darkroom new features, in installed Microsoft Edge.

Source chip, preflight readiness badge, event stream Follow / Copy log /
Open log folder / job ID copy, diagnostics checks, Settings drawer (focus,
Esc, backdrop, save, apply, validation), finish notification, and real
cancel / forced-failure runs reflected in the header pill.

Start the isolated test server first (writes only to scripts/e2e-work):
    .venv\Scripts\python.exe scripts\e2e_server.py
Then run with a Python that has playwright + numpy + pillow:
    set PYTHONIOENCODING=utf-8 && <pwenv>\Scripts\python.exe scripts\e2e_features.py
"""
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from playwright.sync_api import sync_playwright

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "tests"))
from clip_fixtures import L, build_clip, solid  # noqa: E402

WORK = Path(__file__).parent / "e2e-work"
BASE = "http://127.0.0.1:8136"
src = WORK / "feat-in" / "[02] Work" / "Set 1"
out = WORK / "feat-out"
empty = WORK / "feat-empty"
for folder in (WORK / "feat-in", out, empty):
    shutil.rmtree(folder, ignore_errors=True)
(src / "sub").mkdir(parents=True)
empty.mkdir()
build_clip(src / "Alpha art.clip", 600, 400, [L("paint", solid(600, 400, (200, 40, 40, 255)))])
build_clip(src / "sub" / "Beta.clip", 600, 400, [L("paint", solid(600, 400, (40, 200, 40, 255)))])
big = WORK / "feat-in" / "big"
big.mkdir()
rng = np.random.default_rng(3)
for index in range(4):
    noise = rng.integers(0, 255, (3000, 4200, 4), dtype=np.uint8)
    noise[..., 3] = 255
    build_clip(big / f"Big {index}.clip", 4200, 3000, [L("paint", noise)])
broken = WORK / "feat-in" / "broken"
broken.mkdir()
(broken / "Broken.clip").write_bytes(b"CSFCHUNK not really a clip file")
(WORK / "settings.json").unlink(missing_ok=True)

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def chip(page):
    page.wait_for_function("() => { const c = document.querySelector('#source_chip'); return !c.hidden && c.textContent !== 'Scanning…'; }", timeout=8000)
    return page.inner_text("#source_chip")


def set_source(page, value):
    page.fill("#input_path", value)
    page.wait_for_timeout(500)
    return chip(page)


def select_formats(page, wanted):
    for fmt in ("psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf"):
        box = page.locator(f"#formats input[value='{fmt}']")
        if box.is_checked() != (fmt in wanted):
            box.click()


def wait_finished(page, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        cls = page.get_attribute("#run_pill", "class") or ""
        if any(state in cls for state in ("is-done", "is-failed", "is-canceled")):
            return page.inner_text("#run_pill_text"), cls
        page.wait_for_timeout(300)
    return page.inner_text("#run_pill_text"), page.get_attribute("#run_pill", "class")


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    context.grant_permissions(["clipboard-read", "clipboard-write", "notifications"], origin=BASE)
    # Record notifications instead of relying on the OS showing them.
    context.add_init_script("""
      window.__notes = [];
      class FakeNotification { constructor(title, options) { window.__notes.push({ title, body: (options || {}).body }); }
        close() {} }
      FakeNotification.permission = 'granted';
      FakeNotification.requestPermission = async () => 'granted';
      window.Notification = FakeNotification;
    """)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    # The checks below provoke 400s on purpose (missing input, invalid setting,
    # outside-folder probe); the browser logs those as failed resources. Synthetic
    # .clip files without a stored preview get 415 from /api/thumbnail (image hidden).
    page.on("console", lambda m: errors.append(m.text) if m.type == "error"
            and "status of 400" not in m.text and "status of 415" not in m.text else None)
    page.goto(BASE)
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("#formats .format-tile")

    # ---- Source chip
    page.check("#recursive")
    text = set_source(page, str(src))
    check("chip: folder with brackets counts recursively", text == "Folder · 2 .clip", text)
    page.uncheck("#recursive")
    page.wait_for_timeout(200)
    text = chip(page)
    check("chip: recount when Include subfolders changes", text == "Folder · 1 .clip", text)
    page.check("#recursive")
    text = set_source(page, str(src / "Alpha art.clip"))
    check("chip: single file shows size", text.startswith("File · ") and "KB" in text, text)
    text = set_source(page, f"{src / 'Alpha art.clip'}\n{src / 'sub' / 'Beta.clip'}")
    check("chip: multiple files", text.startswith("2 files · "), text)
    text = set_source(page, str(WORK / "does-not-exist"))
    check("chip: missing path", text == "Not found" and "is-fail" in page.get_attribute("#source_chip", "class"), text)
    text = set_source(page, str(empty))
    check("chip: empty folder", text == "No .clip or .psd files" and "is-empty" in page.get_attribute("#source_chip", "class"), text)
    # Latest-only: a quick second edit wins over the first.
    page.fill("#input_path", str(WORK / "nope"))
    page.wait_for_timeout(150)
    page.fill("#input_path", str(src))
    page.wait_for_timeout(600)
    check("chip: only the latest input is shown", chip(page) == "Folder · 2 .clip", page.inner_text("#source_chip"))

    # ---- Preflight readiness
    page.fill("#output_path", str(out))
    select_formats(page, {"png"})
    page.click("#preview_btn")
    page.wait_for_function("!document.querySelector('#preflight_badge').hidden", timeout=15000)
    check("badge: Ready to export", page.inner_text("#preflight_badge_text") == "Ready to export", page.inner_text("#preflight_badge_text"))
    summary = page.inner_text("#action_summary")
    check("action bar summary format", summary.startswith("2 files → 2 PNG · ~"), summary)
    select_formats(page, {"png", "jpeg"})
    check("badge: out of date after a change", page.inner_text("#preflight_badge_text") == "Out of date — review again")
    check("summary flags out of date", page.inner_text("#action_summary").endswith("· out of date"), page.inner_text("#action_summary"))
    check("review button relabelled", page.inner_text("#preview_btn") == "Review again")
    # Blocked: two inputs map to one output path.
    page.uncheck("#mirror_tree")
    (src / "Alpha art_flat.clip").write_bytes((src / "Alpha art.clip").read_bytes())
    select_formats(page, {"psd", "flat_psd"})
    page.click("#preview_btn")
    page.wait_for_function("document.querySelector('#preflight_badge_text').textContent === 'Blocked'", timeout=15000)
    check("badge: Blocked with Start disabled", page.is_disabled("#start_btn") and page.get_attribute("#start_btn", "title"),
          page.get_attribute("#start_btn", "title"))
    check("blocked reason shown in action bar", page.inner_text("#action_summary").startswith("Can't start"), page.inner_text("#action_summary"))
    page.check("#mirror_tree")
    check("change after blocked re-enables Start", not page.is_disabled("#start_btn"))
    (src / "Alpha art_flat.clip").unlink()
    # Error from preflight (missing input) is blocked too.
    page.fill("#input_path", str(WORK / "missing-folder"))
    page.click("#preview_btn")
    page.wait_for_function("document.querySelector('#preflight_badge_text').textContent === 'Blocked'", timeout=15000)
    check("missing input review is Blocked", page.locator("#preflight_issues .preflight-error").count() == 1)

    # ---- Successful job, event stream controls, notification
    page.fill("#input_path", str(src))
    select_formats(page, {"png"})
    page.click("#start_btn")
    pill, cls = wait_finished(page)
    check("job completed (pill Done)", "is-done" in cls, pill)
    job_id = page.inner_text("#event_job_id")
    check("job id shown as button", job_id.startswith("job-") and page.is_visible("#event_job_id"), job_id)
    check("copy/open log enabled", not page.is_disabled("#copy_log_btn") and not page.is_disabled("#open_log_folder_btn"))
    page.click("#copy_log_btn")
    page.wait_for_timeout(300)
    clip = page.evaluate("navigator.clipboard.readText()")
    check("Copy log copies raw lines", " job_started {" in clip and "file_completed" in clip, clip[:120])
    check("Copy log button says Copied", page.inner_text("#copy_log_btn") == "Copied")
    page.wait_for_timeout(1700)
    check("Copy log label restored", page.inner_text("#copy_log_btn") == "Copy log")
    page.click("#event_job_id")
    page.wait_for_timeout(300)
    check("clicking job id copies it", page.evaluate("navigator.clipboard.readText()") == job_id)
    opened = []
    page.route("**/open-location", lambda route: (opened.append((route.request.url, route.request.post_data)),
               route.fulfill(status=200, content_type="application/json", body='{"ok": true}')))
    page.click("#open_log_folder_btn")
    page.wait_for_timeout(500)
    body = json.loads(opened[0][1]) if opened else {}
    check("Open log folder targets this job's log", opened and job_id in opened[0][0] and body.get("path", "").endswith("events.jsonl")
          and job_id in body.get("path", ""), opened)
    page.unroute("**/open-location")
    # Real endpoint accepts the job log folder (validated on the server).
    real = page.evaluate("""async (args) => { const r = await fetch(`/api/jobs/${args.id}/open-location`, {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path: args.path, action: 'folder'})});
        return [r.status, await r.json()]; }""", {"id": job_id, "path": body.get("path", "")})
    check("server opens only the job's log folder", real[0] == 200 and real[1]["path"].endswith(job_id), real)
    outside = page.evaluate("""async (id) => { const r = await fetch(`/api/jobs/${id}/open-location`, {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path: 'C:/Windows', action: 'folder'})});
        return r.status; }""", job_id)
    check("server refuses folders outside the job", outside == 400, outside)
    check("no finish notification when disabled", page.evaluate("window.__notes.length") == 0)

    # Follow: scroll up pauses, new events show a pill, clicking resumes.
    page.evaluate("for (let i = 0; i < 40; i++) appendEvent('INFO: filler ' + i)")
    page.evaluate("const e = document.querySelector('#events'); e.scrollTop = 0; e.dispatchEvent(new Event('scroll'))")
    page.wait_for_timeout(100)
    check("scrolling up turns Follow off", not page.is_checked("#events_follow"))
    page.evaluate("appendEvent('INFO: new one'); appendEvent('INFO: new two')")
    check("new events pill counts", page.inner_text("#events_new_pill") == "2 new ↓" and page.is_visible("#events_new_pill"),
          page.inner_text("#events_new_pill"))
    page.click("#events_new_pill")
    page.wait_for_timeout(100)
    at_bottom = page.evaluate("(() => { const e = document.querySelector('#events'); return e.scrollHeight - e.scrollTop - e.clientHeight < 3; })()")
    check("pill jumps down and re-enables Follow", page.is_checked("#events_follow") and at_bottom and not page.is_visible("#events_new_pill"))
    page.uncheck("#events_follow")
    page.reload()
    page.wait_for_selector("#formats .format-tile")
    check("Follow preference persists", not page.is_checked("#events_follow"))
    page.check("#events_follow")

    # ---- Diagnostics
    page.click("#diagnostics_btn")
    page.wait_for_function("!document.querySelector('#diagnostics_status').textContent.startsWith('Running')", timeout=15000)
    statuses = page.evaluate("[...document.querySelectorAll('#diagnostics_checks .check-item')].map(i => i.dataset.status)")
    check("diagnostics dots set", all(s in {"pass", "warn", "fail"} for s in statuses), statuses)
    status_text = page.inner_text("#diagnostics_status")
    check("diagnostics header status", status_text.startswith("All checks passed ·") or " issue" in status_text, status_text)
    check("diagnostics details disclosure", page.is_visible("#diagnostics_details") and page.locator("#diagnostics_result p").count() > 3)
    page.fill("#input_path", str(WORK / "missing.clip"))
    page.click("#diagnostics_btn")
    page.wait_for_function("document.querySelector('#diag_check_paths').dataset.status === 'fail'", timeout=15000)
    page.click("#diag_check_paths")
    check("failed check expands", page.get_attribute("#diag_check_paths", "aria-expanded") == "true")

    # ---- Settings drawer
    page.focus("#settings_btn")
    page.keyboard.press("Enter")
    page.wait_for_selector("#settings_drawer[open]")
    check("drawer opens from keyboard", page.evaluate("document.activeElement.id") == "set_default_output")
    for _ in range(30):
        page.keyboard.press("Tab")
    inside = page.evaluate("document.querySelector('#settings_drawer').contains(document.activeElement) || document.activeElement === document.body")
    check("focus stays in the drawer", inside, page.evaluate("document.activeElement.id"))
    page.keyboard.press("Escape")
    page.wait_for_timeout(150)
    check("Esc closes and focus returns", not page.evaluate("document.querySelector('#settings_drawer').open")
          and page.evaluate("document.activeElement.id") == "settings_btn")
    page.click("#settings_btn")
    page.mouse.click(40, 500)
    page.wait_for_timeout(150)
    check("backdrop click closes", not page.evaluate("document.querySelector('#settings_drawer').open"))
    page.click("#settings_btn")
    page.fill("#set_log_dir", "relative/logs")
    page.click("#settings_save")
    page.wait_for_timeout(300)
    check("invalid setting shows an error", "full path" in page.inner_text("#settings_feedback"), page.inner_text("#settings_feedback"))
    page.fill("#set_log_dir", "")
    page.fill("#set_default_jpeg", "77")
    page.fill("#set_default_output", str(out))
    page.select_option("#set_default_preset", "print_bundle")
    page.check("#set_notify")
    page.fill("#set_threshold", "300")
    page.click("#settings_save")
    page.wait_for_function("document.querySelector('#settings_feedback').textContent.startsWith('Saved')")
    check("settings saved", page.inner_text("#settings_feedback") == "Saved", page.inner_text("#settings_feedback"))
    check("restart note for threshold", "large-file threshold" in page.inner_text("#settings_restart_note"))
    page.click("#settings_apply_form")
    check("apply defaults to current form", page.input_value("#jpeg_quality") == "77" and page.input_value("#preset") == "print_bundle")
    page.click("#settings_cancel")
    saved = json.loads((WORK / "settings.json").read_text(encoding="utf-8"))
    check("settings.json written", saved["default_jpeg_quality"] == 77 and saved["notify_on_finish"] is True, saved)
    # A fresh browser profile gets the defaults.
    page.evaluate("localStorage.clear()")
    page.reload()
    page.wait_for_selector("#formats .format-tile")
    check("defaults fill a new form", page.input_value("#output_path") == str(out) and page.input_value("#jpeg_quality") == "77"
          and page.input_value("#preset") == "print_bundle", [page.input_value("#output_path"), page.input_value("#jpeg_quality")])

    # ---- Forced failure (broken .clip) → pill + notification
    page.fill("#input_path", str(broken))
    page.fill("#output_path", str(out / "broken"))
    select_formats(page, {"png"})
    page.click("#start_btn")
    pill, cls = wait_finished(page, 60)
    check("forced failure → pill 'Done · 1 failed'", "is-failed" in cls and pill.lower() == "done · 1 failed", pill)
    page.wait_for_timeout(500)
    notes = page.evaluate("window.__notes")
    check("finish notification sent", notes and "1 failed" in notes[-1]["title"], notes)

    # ---- Cancel during a real run
    page.fill("#input_path", str(big))
    page.fill("#output_path", str(out / "big"))
    select_formats(page, {"png", "tiff"})
    page.fill("#workers", "1")
    page.click("#start_btn")
    page.wait_for_function("document.querySelector('#now_label').textContent === 'Now exporting'", timeout=60000)
    page.click("#cancel_btn")
    pill, cls = wait_finished(page, 240)
    check("cancel → pill 'Canceled'", "is-canceled" in cls and pill.lower() == "canceled", pill)
    check("title shows canceled", page.title().startswith("Canceled"), page.title())

    check("history shows final status after the run",
          page.locator("#history_list .history-row").first.locator(".badge").inner_text().lower() == "canceled",
          page.locator("#history_list .history-row").first.locator(".badge").inner_text())

    # ---- Drag and drop onto Source
    drop_js = """([kind, value]) => {
      const dt = new DataTransfer();
      if (kind === 'file') dt.items.add(new File(['x'], 'Dropped.clip'));
      else dt.setData('text/plain', value);
      const field = document.querySelector('#input_path').closest('.path-field');
      field.dispatchEvent(new DragEvent('dragover', { dataTransfer: dt, bubbles: true, cancelable: true }));
      const highlighted = field.classList.contains('is-drop');
      field.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
      return highlighted;
    }"""
    page.fill("#input_path", "")
    highlighted = page.evaluate(drop_js, ["file", ""])
    check("drop target highlights while dragging", highlighted)
    check("dropped file explains the browser limit", "desktop app" in page.inner_text("#browse_feedback")
          and page.input_value("#input_path") == "", page.inner_text("#browse_feedback"))
    page.evaluate(drop_js, ["text", str(src)])
    page.wait_for_timeout(600)
    check("dropped path text fills Source", page.input_value("#input_path") == str(src) and chip(page) == "Folder · 2 .clip",
          page.input_value("#input_path"))

    # ---- PSD input + Email JPEG preset + thumbnails
    psd_dir = WORK / "feat-in" / "psd"
    psd_dir.mkdir()
    subprocess.run([str(APP / ".venv" / "Scripts" / "python.exe"), "-c", (
        "import numpy as np; from PIL import Image; from psd_tools import PSDImage; import sys\n"
        "rng = np.random.default_rng(4); y, x = np.mgrid[0:1800, 0:2400]\n"
        "px = np.stack([x / 2400 * 255, y / 1800 * 255, (x + y) / 4200 * 255], -1) + rng.normal(0, 14, (1800, 2400, 3))\n"
        "px = px.clip(0, 255).astype(np.uint8)\n"
        "PSDImage.frompil(Image.fromarray(px, 'RGB')).save(sys.argv[1])"), str(psd_dir / "Photo.psd")], check=True)
    # Real Clip Studio files always store a CanvasPreview; the layered PSD and thumbnails read it.
    preview_png = io.BytesIO()
    PILImage.fromarray(solid(300, 200, (30, 60, 200, 255))[..., :3]).save(preview_png, "PNG")
    build_clip(psd_dir / "Drawn.clip", 600, 400, [L("paint", solid(600, 400, (30, 60, 200, 255)))],
               preview=preview_png.getvalue())
    text = set_source(page, str(psd_dir))
    check("chip counts mixed .clip + .psd", text == "Folder · 2 files", text)
    page.fill("#output_path", str(out / "email"))
    page.select_option("#preset", "email_jpeg")
    check("Email JPEG preset fills size fields", page.input_value("#jpeg_max_edge") == "2000" and page.input_value("#jpeg_target_kb") == "900")
    select_formats(page, {"psd", "jpeg"})
    page.click("#preview_btn")
    page.wait_for_function("!document.querySelector('#preflight_badge').hidden && document.querySelector('#preflight_badge_text').textContent !== 'Out of date — review again'", timeout=15000)
    chips = page.locator("#preflight_files .chip").all_inner_texts()
    check("preflight: PSD output not made from a PSD input", any("not made from a PSD" in c for c in chips), chips)
    page.wait_for_timeout(1500)
    loaded = page.evaluate("[...document.querySelectorAll('#preflight_files img.thumb')].filter(i => i.complete && i.naturalWidth > 0).length")
    check("preflight cards show input thumbnails", loaded == 2, loaded)
    page.click("#start_btn")
    # The pill still shows the previous run's result until this job starts.
    page.wait_for_function("!/is-(done|failed|canceled)/.test(document.querySelector('#run_pill').className)", timeout=30000)
    pill, cls = wait_finished(page, 120)
    check("PSD + clip job completes", "is-done" in cls, pill)
    photo = out / "email" / "Photo.jpeg"
    check("email JPEG fits size and edge", photo.is_file() and photo.stat().st_size <= 900 * 1024, photo.stat().st_size if photo.exists() else None)
    with PILImage.open(photo) as im:
        check("email JPEG long edge 2000", max(im.size) == 2000, im.size)
    check("no PSD written for PSD input", not (out / "email" / "Photo.psd").exists() and (out / "email" / "Drawn.psd").exists())
    page.wait_for_timeout(1500)
    finished_thumbs = page.evaluate("[...document.querySelectorAll('#finished_file_list img.thumb')].filter(i => i.complete && i.naturalWidth > 0).length")
    check("finished files show output thumbnails", finished_thumbs == 2, finished_thumbs)
    warnings_text = page.inner_text("#finished_file_list")
    check("finished files show per-file warnings", "not made from a Photoshop input" in warnings_text and "quality lowered" in warnings_text,
          warnings_text[:300])

    for width in (1000, 640):
        page.set_viewport_size({"width": width, "height": 1000})
        page.wait_for_timeout(300)
        overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
        check(f"no horizontal scroll at {width}px", not overflow)
        page.screenshot(path=str(WORK / f"features-{width}.png"), full_page=True)
    page.set_viewport_size({"width": 1440, "height": 1000})
    page.screenshot(path=str(WORK / "features-1440.png"), full_page=True)
    page.click("#settings_btn")
    page.screenshot(path=str(WORK / "features-settings.png"))
    page.set_viewport_size({"width": 640, "height": 900})
    page.wait_for_timeout(200)
    width = page.evaluate("document.querySelector('#settings_drawer').getBoundingClientRect().width")
    check("drawer is full width on narrow windows", width >= 638, width)
    page.screenshot(path=str(WORK / "features-settings-640.png"))

    check("no console errors", not errors, errors)
    browser.close()

(WORK / "settings.json").unlink(missing_ok=True)
failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
