r"""End-to-end dashboard checks in installed Microsoft Edge (Playwright).

Clicks through the real UI with synthetic .clip files: path memory across preset
changes and reloads, one-click Start export, running pill / tab title / progress,
render-progress events, finished files + open-folder job id, event stream raw
toggle, outcome filter, existing-output guard, and narrow layouts.

Setup (outside the app's own venv):
    python -m venv %TEMP%\pwenv && %TEMP%\pwenv\Scripts\pip install playwright numpy
Start a test server on :8136 whose job logs go to scripts/e2e-work/logs:
    .venv\Scripts\python.exe -c "import web_app; from pathlib import Path; web_app.DEFAULT_LOG_DIR = Path('scripts/e2e-work/logs').resolve(); web_app.DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True); web_app.create_app().run(host='127.0.0.1', port=8136)"
Then run:
    set PYTHONIOENCODING=utf-8 && %TEMP%\pwenv\Scripts\python.exe scripts\e2e_dashboard.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "tests"))
from clip_fixtures import L, build_clip, color_balance_info, solid  # noqa: E402

HERE = Path(__file__).parent / "e2e-work"
HERE.mkdir(exist_ok=True)
BASE = "http://127.0.0.1:8136"
src = HERE / "flow-in"
out = HERE / "flow-out"
shutil.rmtree(src, ignore_errors=True)
shutil.rmtree(out, ignore_errors=True)
src.mkdir()
rng = np.random.default_rng(1)
for name in ("Alpha [02] art", "Beta art"):
    noise = rng.integers(0, 255, (3000, 4200, 4), dtype=np.uint8)
    noise[..., 3] = 255
    build_clip(src / f"{name}.clip", 4200, 3000, [L("paint", noise), L("cb", filter_info=color_balance_info(midtones=(9, -3, -11)))])

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    # Synthetic .clip files have no stored preview, so /api/thumbnail answers 415 (image hidden).
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "status of 415" not in m.text else None)
    posts = []
    page.on("request", lambda r: posts.append(r.url) if r.method == "POST" else None)

    page.goto(BASE)
    page.wait_for_selector("#formats .format-tile")

    # 1. Paths survive preset / format changes and a reload.
    page.fill("#input_path", str(src))
    page.fill("#output_path", str(out))
    page.select_option("#preset", "print_bundle")
    page.click("#formats .format-tile:has-text('JPEG')")
    check("paths kept after preset+format change",
          page.input_value("#input_path") == str(src) and page.input_value("#output_path") == str(out))
    page.reload()
    page.wait_for_selector("#formats .format-tile")
    check("paths restored after reload",
          page.input_value("#input_path") == str(src) and page.input_value("#output_path") == str(out),
          page.input_value("#input_path"))
    check("preset restored after reload", page.input_value("#preset") == "print_bundle")
    jpeg_checked = page.is_checked("#formats input[value='jpeg']")
    check("format selection restored after reload", jpeg_checked)

    # Choose exactly JPEG + TIFF for the run.
    for fmt in ("psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf"):
        box = page.locator(f"#formats input[value='{fmt}']")
        want = fmt in ("jpeg", "tiff")
        if box.is_checked() != want:
            box.click()
    check("formats count label", page.inner_text("#formats_count") == "2 selected", page.inner_text("#formats_count"))

    # 2. One click starts the job.
    posts.clear()
    page.click("#start_btn")
    page.wait_for_function("document.querySelector('#run_pill') && !document.querySelector('#run_pill').hidden", timeout=20000)
    started = any(u.endswith("/api/jobs") for u in posts)
    check("single click on Start export starts the job", started, str([u.rsplit('/', 2)[-2:] for u in posts]))

    # 3. Running state is obvious.
    saw_running = saw_active = saw_title = saw_now = False
    pct_values = set()
    deadline = time.time() + 180
    while time.time() < deadline:
        state = page.evaluate("""() => ({
          pill: document.querySelector('#run_pill_text').textContent,
          pillClass: document.querySelector('#run_pill').className,
          active: document.querySelector('#progress_track').classList.contains('is-active'),
          title: document.title,
          now: document.querySelector('#now_label').textContent,
          pct: document.querySelector('#progress_label').textContent,
        })""")
        if "is-running" in state["pillClass"]:
            saw_running = True
        saw_active |= state["active"]
        saw_title |= state["title"].startswith("Exporting")
        saw_now |= state["now"] == "Now exporting"
        pct_values.add(state["pct"])
        if state["pill"].lower().startswith("done") or "is-failed" in state["pillClass"]:
            break
        page.wait_for_timeout(250)
    page.screenshot(path=str(HERE / "flow-finished.png"), full_page=True)
    check("header pill showed Running", saw_running)
    check("progress bar animated while running", saw_active)
    check("tab title showed progress", saw_title)
    check("'Now exporting' label shown", saw_now)
    final_pill = page.inner_text("#run_pill_text")
    check("pill shows Done at end", final_pill.lower().startswith("done"), final_pill)
    check("progress reached 100", page.inner_text("#progress_label") == "100")
    check("percentage moved through intermediate values", len(pct_values - {"0", "100"}) >= 1, sorted(pct_values))
    check("title shows done state", page.title().startswith("Done"), page.title())
    check("progress animation stopped", not page.evaluate("document.querySelector('#progress_track').classList.contains('is-active')"))
    check("run details status completed", page.inner_text("#rd_status") == "completed", page.inner_text("#rd_status"))
    outputs = sorted(f.name for f in out.rglob("*") if f.is_file())
    check("outputs written", len(outputs) == 4, outputs)

    # Render progress events were logged.
    job_id = page.inner_text("#event_job_id")
    events = (HERE / "logs" / job_id / "events.jsonl").read_text(encoding="utf-8")
    progress_events = [json.loads(l) for l in events.splitlines() if '"render_progress"' in l]
    check("render progress events logged", len(progress_events) >= 4, len(progress_events))

    # 4. Finished files + open-folder uses the real job id.
    check("finished files listed", page.locator("#finished_file_list li").count() == 2)
    opened = []
    page.route("**/open-location", lambda route: (opened.append(route.request.url),
               route.fulfill(status=200, content_type="application/json", body='{"ok": true}')))
    page.locator("#finished_file_list button", has_text="Open containing folder").first.click()
    page.wait_for_timeout(500)
    check("open containing folder sends job id (not null)",
          opened and "/null/" not in opened[0] and job_id in opened[0], opened)

    # 5. Event stream readable + raw toggle.
    rows = page.locator("#events .ev-row").count()
    check("readable event rows rendered", rows >= 4, rows)
    first_sum = page.locator("#events .ev-row .ev-sum").first.inner_text()
    check("job_started summarized", "formats" in first_sum, first_sum)
    page.check("#events_raw_toggle")
    raw = page.locator("#events .ev-raw").first.inner_text()
    check("raw JSON view shows original lines", '"request"' in raw or "{" in raw, raw[:80])
    page.uncheck("#events_raw_toggle")

    # 6. Segmented filter.
    page.click("#finished_segments button[data-filter='failed']")
    check("filter Failed hides succeeded files",
          page.locator("#finished_file_list li").count() == 0
          and page.get_attribute("#finished_segments button[data-filter='failed']", "aria-pressed") == "true")
    page.click("#finished_segments button[data-filter='all']")

    # 7. Starting again with existing outputs stops for a decision (one click shows why).
    posts.clear()
    page.click("#start_btn")
    page.wait_for_timeout(2500)
    msg = page.inner_text("#action_summary")
    check("existing outputs stop auto-start with a message", "already exist" in msg and not any(u.endswith("/api/jobs") for u in posts), msg)
    check("review button relabelled", page.inner_text("#preview_btn") == "Review again")
    check("preflight cards rendered", page.locator("#preflight_files .preflight-file").count() == 2)

    # 8. Reload during idle keeps the finished state out of the pill but paths in place.
    page.reload()
    page.wait_for_selector("#formats .format-tile")
    check("paths still there after second reload", page.input_value("#output_path") == str(out))

    for width in (1000, 640):
        page.set_viewport_size({"width": width, "height": 1000})
        page.wait_for_timeout(300)
        overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth")
        check(f"no horizontal scroll at {width}px", not overflow)
        page.screenshot(path=str(HERE / f"flow-{width}.png"), full_page=True)

    check("no console errors", not errors, errors)
    browser.close()

failed = [r for r in results if not r[1]]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
