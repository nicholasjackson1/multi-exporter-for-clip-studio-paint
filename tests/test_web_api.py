from __future__ import annotations

import json
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import web_app
from clip_converter.browse_state import BrowseLocationStore


class WebApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.input_dir = self.root / "in"
        self.output_dir = self.root / "out"
        self.input_dir.mkdir(parents=True)
        self.output_dir.mkdir(parents=True)
        (self.input_dir / "a.clip").write_bytes(b"data")

        self.presets_path = self.root / "presets.json"
        self.log_dir = self.root / "logs"

        self._orig_default_log_dir = web_app.DEFAULT_LOG_DIR
        self._orig_browse_locations = web_app.browse_locations
        self._orig_retention_settings_path = web_app.RETENTION_SETTINGS_PATH
        web_app.DEFAULT_LOG_DIR = self.log_dir
        web_app.browse_locations = BrowseLocationStore(self.root / "browse_locations.json")
        web_app.RETENTION_SETTINGS_PATH = self.root / "retention.json"

        web_app.preset_store = web_app.PresetStore(self.presets_path)
        web_app.manager = web_app.ConversionJobManager(heartbeat_interval_sec=0.05)
        self.app = web_app.create_app()
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        # A terminal API status can precede the worker's last checkpoint write.
        # Finish controlled test workers before deleting their temporary logs.
        with web_app.manager._lock:
            managed_jobs = list(web_app.manager._jobs.values())
        for managed in managed_jobs:
            if managed.thread and managed.thread.is_alive():
                managed.cancel_event.set()
                managed.thread.join(timeout=5)
                self.assertFalse(managed.thread.is_alive(), "test worker did not stop")
        web_app.DEFAULT_LOG_DIR = self._orig_default_log_dir
        web_app.browse_locations = self._orig_browse_locations
        web_app.RETENTION_SETTINGS_PATH = self._orig_retention_settings_path
        self.tmp.cleanup()

    def test_presets_get_and_put(self) -> None:
        get_res = self.client.get("/api/presets")
        self.assertEqual(get_res.status_code, 200)
        self.assertIn("psd_only", get_res.get_json()["presets"])
        self.assertIn("psd_only", get_res.get_json()["built_in_names"])
        self.assertTrue(get_res.get_json()["presets"]["psd_only"]["description"])

        payload = {
            "psd_only": {"formats": ["psd"]},
            "quick": {"formats": ["psd", "png"], "jpeg_quality": 88, "dpi": 300},
        }
        put_res = self.client.put("/api/presets", data=json_dumps(payload), content_type="application/json")
        self.assertEqual(put_res.status_code, 200)
        self.assertIn("quick", put_res.get_json()["presets"])

    def test_custom_preset_api_create_update_and_delete(self) -> None:
        created = self.client.post(
            "/api/presets",
            data=json_dumps({"name": "Client Preview", "description": "Review exports.", "settings": {"formats": ["png"]}}),
            content_type="application/json",
        )
        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.get_json()["presets"]["Client Preview"]["description"], "Review exports.")

        duplicate = self.client.post(
            "/api/presets",
            data=json_dumps({"name": "client preview", "settings": {"formats": ["jpeg"]}}),
            content_type="application/json",
        )
        self.assertEqual(duplicate.status_code, 409)

        updated = self.client.put(
            "/api/presets/Client%20Preview",
            data=json_dumps({"name": "Client Preview v2", "description": "Updated.", "settings": {"formats": ["png", "jpeg"]}}),
            content_type="application/json",
        )
        self.assertEqual(updated.status_code, 200)
        self.assertNotIn("Client Preview", updated.get_json()["presets"])
        self.assertEqual(updated.get_json()["presets"]["Client Preview v2"]["formats"], ["png", "jpeg"])

        deleted = self.client.delete("/api/presets/Client%20Preview%20v2")
        self.assertEqual(deleted.status_code, 200)
        self.assertNotIn("Client Preview v2", deleted.get_json()["presets"])

    def test_preset_api_protects_builtins_and_rejects_bad_custom_settings(self) -> None:
        update_builtin = self.client.put(
            "/api/presets/psd_only",
            data=json_dumps({"settings": {"formats": ["png"]}}),
            content_type="application/json",
        )
        self.assertEqual(update_builtin.status_code, 400)

        delete_builtin = self.client.delete("/api/presets/psd_only")
        self.assertEqual(delete_builtin.status_code, 400)

        overwrite_builtin = self.client.put(
            "/api/presets",
            data=json_dumps({"psd_only": {"formats": ["jpeg"]}}),
            content_type="application/json",
        )
        self.assertEqual(overwrite_builtin.status_code, 400)

        invalid = self.client.post(
            "/api/presets",
            data=json_dumps({"name": "Unsafe", "settings": {"formats": ["psd"], "overwrite": "false"}}),
            content_type="application/json",
        )
        self.assertEqual(invalid.status_code, 400)

    def test_browse_api_input_and_output(self) -> None:
        with patch("web_app._browse_path", return_value=str(self.input_dir / "a.clip")) as mocked:
            browse_in = self.client.post(
                "/api/browse/input",
                data=json_dumps({"kind": "file"}),
                content_type="application/json",
            )
        self.assertEqual(browse_in.status_code, 200)
        self.assertEqual(browse_in.get_json()["path"], str(self.input_dir / "a.clip"))
        mocked.assert_called_once_with(target="input", kind="file", initial_dir=None)

        with patch("web_app._browse_path", return_value=str(self.output_dir)) as mocked:
            browse_out = self.client.post(
                "/api/browse/output",
                data=json_dumps({"kind": "folder"}),
                content_type="application/json",
            )
        self.assertEqual(browse_out.status_code, 200)
        self.assertEqual(browse_out.get_json()["path"], str(self.output_dir))
        mocked.assert_called_once_with(target="output", kind="folder", initial_dir=None)

    def test_multi_file_picker_remembers_last_input_folder(self) -> None:
        selected = [str(self.input_dir / "a.clip")]
        with patch("web_app._browse_paths_input_files", return_value=selected) as mocked:
            first = self.client.post(
                "/api/browse/input",
                data=json_dumps({"kind": "file", "multiple": True}),
                content_type="application/json",
            )
        self.assertEqual(first.status_code, 200)
        mocked.assert_called_once_with(initial_dir=None)

        with patch("web_app._browse_paths_input_files", return_value=selected) as mocked:
            second = self.client.post(
                "/api/browse/input",
                data=json_dumps({"kind": "file", "multiple": True}),
                content_type="application/json",
            )
        self.assertEqual(second.status_code, 200)
        mocked.assert_called_once_with(initial_dir=str(self.input_dir.resolve()))

    def test_windows_file_dialog_receives_escaped_initial_directory(self) -> None:
        result = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        initial_dir = "C:\\Art\\Artist's files"
        with patch("web_app.subprocess.run", return_value=result) as mocked:
            web_app._browse_path_windows_dialog("input", "file", initial_dir=initial_dir)
        script = mocked.call_args.args[0][-1]
        self.assertIn("$dialog.InitialDirectory = 'C:\\Art\\Artist''s files'", script)

    def test_tk_file_picker_receives_initial_directory(self) -> None:
        root = MagicMock()
        dialogs = types.SimpleNamespace(askopenfilename=MagicMock(return_value=""))
        tkinter_module = types.SimpleNamespace(Tk=MagicMock(return_value=root), filedialog=dialogs)
        with patch.dict("sys.modules", {"tkinter": tkinter_module, "tkinter.filedialog": dialogs}):
            web_app._browse_path_tk("input", "file", initial_dir=str(self.input_dir))
        self.assertEqual(dialogs.askopenfilename.call_args.kwargs["initialdir"], str(self.input_dir))

    @unittest.skipUnless(web_app.os.name == "nt", "Windows picker routing")
    def test_windows_browse_uses_sta_process_without_entering_request_thread_tk(self) -> None:
        selected = str(self.input_dir / "a.clip")
        completed = types.SimpleNamespace(returncode=0, stdout=selected + "\n", stderr="")
        with patch("web_app._browse_in_worker", return_value=None), patch("web_app.subprocess.run", return_value=completed) as run, patch(
            "web_app._browse_paths_tk_input_files", side_effect=AssertionError("must not enter Tk")
        ), patch("web_app._browse_path_tk", side_effect=AssertionError("must not enter Tk")):
            result = self.client.post("/api/browse/input", json={"kind": "file", "multiple": True})
            self.assertEqual(result.get_json()["paths"], [selected])
            command = run.call_args.args[0]
            self.assertIn("-STA", command)
            self.assertTrue(Path(command[0]).is_absolute())
            self.assertIn("$dialog.Multiselect = $true", command[-1])
            self.assertIn("$dialog.ShowDialog($owner)", command[-1])
            self.assertEqual(run.call_args.kwargs["encoding"], "utf-8")
            self.assertEqual(run.call_args.kwargs["startupinfo"].wShowWindow, 1)
            completed.stdout = str(self.input_dir)
            folder = self.client.post("/api/browse/input", json={"kind": "folder"})
            self.assertEqual(folder.get_json()["path"], str(self.input_dir))
            self.assertIn("FolderBrowserDialog", run.call_args.args[0][-1])
            self.assertIn("$dialog.ShowNewFolderButton = $false", run.call_args.args[0][-1])
            completed.stdout = str(self.output_dir)
            output = self.client.post("/api/browse/output", json={"kind": "folder"})
            self.assertEqual(output.get_json()["path"], str(self.output_dir))
            self.assertIn("$dialog.ShowNewFolderButton = $true", run.call_args.args[0][-1])

    @unittest.skipUnless(web_app.os.name == "nt", "Windows picker routing")
    def test_windows_picker_cancel_and_failure_return_without_tk_retry(self) -> None:
        completed = types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("web_app._browse_in_worker", return_value=None), patch("web_app.subprocess.run", return_value=completed), patch(
            "web_app._browse_path_tk", side_effect=AssertionError("unsafe retry")
        ):
            canceled = self.client.post("/api/browse/input", json={"kind": "folder"})
            self.assertTrue(canceled.get_json()["canceled"])
            completed.returncode = 1
            completed.stderr = "controlled Windows picker failure"
            failed = self.client.post("/api/browse/output", json={"kind": "folder"})
            self.assertEqual(failed.status_code, 500)
            self.assertIn("controlled Windows picker failure", failed.get_json()["error"])

    @unittest.skipUnless(web_app.os.name == "nt", "Windows picker routing")
    def test_windows_picker_runs_tk_on_worker_main_thread(self) -> None:
        selected = str(self.input_dir / "a.clip")
        completed = types.SimpleNamespace(returncode=0, stdout=json_dumps({"paths": [selected]}), stderr="")
        with patch("web_app.subprocess.run", return_value=completed) as run, patch(
            "web_app._browse_path_tk", side_effect=AssertionError("request-thread Tk")
        ), patch("web_app._browse_paths_windows_dialog_input_files", side_effect=AssertionError("unexpected fallback")):
            response = self.client.post("/api/browse/input", json={"kind": "file", "multiple": True})
            self.assertEqual(response.get_json()["paths"], [selected])
            command = run.call_args.args[0]
            self.assertEqual(Path(command[1]).name, "native_picker.py")
            self.assertEqual(command[0], getattr(web_app.sys, "_base_executable", web_app.sys.executable))
            self.assertTrue(json.loads(command[-1])["multiple"])
            completed.stdout = json_dumps({"paths": []})
            self.assertTrue(self.client.post("/api/browse/input", json={"kind": "folder"}).get_json()["canceled"])
            completed.stdout = json_dumps({"error": "controlled worker error"})
            self.assertEqual(self.client.post("/api/browse/output", json={"kind": "folder"}).status_code, 500)

    @unittest.skipUnless(web_app.os.name == "nt", "Windows picker routing")
    def test_picker_timeout_does_not_open_a_fallback_dialog(self) -> None:
        with patch("web_app.subprocess.run", side_effect=web_app.subprocess.TimeoutExpired("controlled picker", 300)), patch(
            "web_app._browse_path_windows_dialog", side_effect=AssertionError("must not open another picker")
        ):
            response = self.client.post("/api/browse/input", json={"kind": "folder"})
            self.assertEqual(response.status_code, 500)
            self.assertIn("Existing paths were kept", response.get_json()["error"])

    @unittest.skipUnless(web_app.os.name == "nt", "Windows picker routing")
    def test_picker_falls_back_only_when_tk_cannot_import(self) -> None:
        completed = types.SimpleNamespace(returncode=0, stdout=json_dumps({"unavailable": True}), stderr="")
        with patch("web_app.subprocess.run", return_value=completed), patch(
            "web_app._browse_path_windows_dialog", return_value=str(self.output_dir)
        ) as fallback:
            response = self.client.post("/api/browse/output", json={"kind": "folder"})
            self.assertEqual(response.get_json()["path"], str(self.output_dir))
            fallback.assert_called_once_with("output", "folder", initial_dir=None)

    def test_browse_api_rejects_invalid_kind(self) -> None:
        res = self.client.post(
            "/api/browse/input",
            data=json_dumps({"kind": "invalid"}),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 400)

    def test_browse_api_rejects_output_file_kind(self) -> None:
        res = self.client.post(
            "/api/browse/output",
            data=json_dumps({"kind": "file"}),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("output kind must be 'folder'", res.get_json().get("error", ""))

    def test_index_includes_progress_bar(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        page = res.get_data(as_text=True)
        self.assertIn('<main class="shell" id="home">', page)
        self.assertIn('<section class="hero-row row-split">', page)
        self.assertIn('<button class="primary" type="button" id="start_btn">Start export</button>', page)
        self.assertIn('href="/static/darkroom.css"', page)
        css = self.client.get("/static/darkroom.css").get_data(as_text=True)
        self.assertIn('id="progress_fill"', page)
        self.assertIn('id="progress_label"', page)
        self.assertIn('id="heartbeat_label"', page)
        self.assertNotIn('id="layered_psd"', page)
        self.assertIn("white-space: pre-wrap", css)
        self.assertIn("overflow-wrap: anywhere", css)
        self.assertIn("stopPollingWithMessage", page)
        self.assertIn("appendErrorOnce", page)
        self.assertIn("WATCHDOG_HEARTBEAT_STALL_MS", page)
        self.assertIn("syncDpiControl", page)
        self.assertIn("applyPresetToForm", page)
        self.assertIn('id="preset_save_btn"', page)
        self.assertIn('id="preset_edit_btn"', page)
        self.assertIn('id="preset_duplicate_btn"', page)
        self.assertIn('id="preset_delete_btn"', page)
        self.assertIn('id="preset_reset_btn"', page)
        self.assertIn("function renderPresetWarnings()", page)
        self.assertIn("settings differ from the selected preset", page.lower())
        self.assertIn("formatStatusLine", page)
        self.assertIn('id="allow_large_file_parallelism"', page)
        self.assertIn("psb", page)
        self.assertIn("flat_psd", page)
        self.assertIn('id="failure_panel"', page)
        self.assertIn('id="failure_list"', page)
        self.assertIn('id="failure_count"', page)
        self.assertIn("function renderFailures()", page)
        self.assertIn("function createOpenActionFeedback(parent)", page)
        self.assertIn("Opened in the default application.", page)
        self.assertIn("Sent a request to open the containing folder in File Explorer.", page)
        self.assertIn("Could not open ${targetName}", page)
        self.assertNotIn(">Local Mode<", page)
        self.assertIn('class="brand page-title">Multi-Exporter for Clip Studio Paint</div>', page)
        self.assertNotIn('class="top-links"', page)
        self.assertNotIn('href="#home"', page)
        self.assertLess(page.index('id="create-job"'), page.index('id="job-status"'))
        self.assertGreater(page.index('id="features"'), page.index('id="log-retention"'))
        self.assertIn('id="event-stream"', page)
        self.assertIn('id="result_counts"', page)
        for counter in ("succeeded_count", "failed_count", "skipped_count", "canceled_count"):
            self.assertIn(f'id="{counter}"', page)
            self.assertIn(f'$id("{counter}").textContent', page)
        self.assertIn(".result-count.succeeded", css)
        self.assertIn(".result-count.failed", css)
        self.assertIn(".result-count.skipped", css)
        self.assertIn(".result-count.canceled", css)
        for element_id in (
            "preview_btn", "preflight_result", "retry_failed_btn", "job-history", "history_search",
            "diagnostics", "diagnostics_btn", "log-retention", "retention_preview_btn", "retention_delete_btn",
            "finished_file_list", "finished_file_count",
        ):
            self.assertIn(f'id="{element_id}"', page)
        self.assertIn("function retryFailed", page)
        self.assertIn("function renderHistory", page)
        self.assertIn("function renderPreflight", page)
        self.assertIn('id="finished_filter"', page)
        self.assertIn('id="copy_failure_report_btn"', page)
        self.assertIn('id="reconnect_panel"', page)
        self.assertIn("function copyFailureReport()", page)
        self.assertIn("function loadRecoverableJobs()", page)
        self.assertIn("function reuseJobSettings(job, includePaths = false)", page)
        self.assertIn('runAgain.textContent = "Run again"', page)
        self.assertIn("eventsData.next_byte_offset", page)
        self.assertIn("data.memory_note", page)
        self.assertIn("Large-file safeguard reduced workers", page)
        self.assertIn("selectedReplacements", page)
        self.assertIn("finishedFiles.push(payload)", page)
        self.assertIn("renderFinishedFiles(data.results || [], jobId)", page)
        self.assertIn('appendActionButton(actions, "Open file"', page)
        self.assertIn('appendActionButton(actions, "Open containing folder"', page)

    def test_darkroom_theme_assets_are_self_hosted(self) -> None:
        page = self.client.get("/").get_data(as_text=True)
        self.assertNotIn("fonts.googleapis.com", page)
        css_res = self.client.get("/static/darkroom.css")
        self.assertEqual(css_res.status_code, 200)
        css = css_res.get_data(as_text=True)
        self.assertNotIn("gradient", css)
        self.assertIn("--accent:", css)
        for font in ("archivo-400", "archivo-800", "jetbrains-mono-400"):
            self.assertIn(f"fonts/{font}.woff2", css)
            font_res = self.client.get(f"/static/fonts/{font}.woff2")
            self.assertEqual(font_res.status_code, 200)
            self.assertEqual(font_res.data[:4], b"wOF2")
            font_res.close()
        css_res.close()

    def test_failed_files_have_a_prominent_accessible_summary(self) -> None:
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn('class="panel failure-panel" id="failure_panel" role="alert"', page)
        css = self.client.get("/static/darkroom.css").get_data(as_text=True)
        self.assertIn(".failure-panel { border-color: var(--fail); }", css)
        self.assertIn('if (ev.type === "file_failed")', page)
        self.assertIn('reason.textContent = failure.error', page)
        self.assertIn('file.textContent = basename(failure.input_path)', page)

    def test_preflight_reports_output_paths_without_starting_a_job(self) -> None:
        response = self.client.post(
            "/api/jobs/preflight",
            data=json_dumps({"input_path": str(self.input_dir), "output_path": str(self.output_dir), "formats": ["psd", "jpeg"]}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["file_count"], 1)
        self.assertEqual([item["path"] for item in payload["files"][0]["outputs"]], [
            str(self.output_dir / "a.psd"), str(self.output_dir / "a.jpeg")
        ])
        self.assertFalse((self.output_dir / "a.psd").exists())
        self.assertFalse(payload["has_collisions"])
        self.assertIn("effective_workers", payload)
        self.assertIn("memory", payload)

    def test_preflight_and_runner_share_160_mib_boundary(self) -> None:
        from clip_converter.job_manager import LARGE_CLIP_THRESHOLD_BYTES
        self.assertEqual(LARGE_CLIP_THRESHOLD_BYTES, 160 * 1024 * 1024)
        (self.input_dir / "b.clip").write_bytes(b"fixture")
        source = self.input_dir / "a.clip"
        # Sparse controlled fixture; never parse or convert it.
        with source.open("wb") as handle:
            handle.truncate(LARGE_CLIP_THRESHOLD_BYTES)
        payload = {"input_path": str(self.input_dir), "output_path": str(self.output_dir),
                   "formats": ["psd"], "workers": 2}
        with patch("clip_converter.planning.available_memory_bytes", return_value=2 * 1024 ** 3):
            guarded = self.client.post("/api/jobs/preflight", json=payload).get_json()
        self.assertEqual(guarded["large_clip_threshold_bytes"], LARGE_CLIP_THRESHOLD_BYTES)
        self.assertEqual(guarded["effective_workers"], 1)
        self.assertTrue(guarded["large_file_safeguard_enabled"])
        with patch("clip_converter.planning.available_memory_bytes", return_value=64 * 1024 ** 3):
            roomy = self.client.post("/api/jobs/preflight", json=payload).get_json()
        self.assertEqual(roomy["effective_workers"], 2)
        self.assertFalse(roomy["large_file_safeguard_enabled"])
        payload["allow_large_file_parallelism"] = True
        override = self.client.post("/api/jobs/preflight", json=payload).get_json()
        self.assertEqual(override["effective_workers"], 2)
        self.assertFalse(override["large_file_safeguard_enabled"])
        self.assertGreaterEqual(override["largest_input_bytes"], override["large_clip_threshold_bytes"])

    def test_evicted_jobs_keep_history_results_events_and_failed_file_retry(self) -> None:
        from clip_converter.models import ConversionRequest, FileTaskResult
        web_app.manager = web_app.ConversionJobManager(max_completed_jobs=1)
        def fail_file(task, *_args):
            return FileTaskResult(input_path=task.input_path, status="failed", duration_ms=1, error="fixture failure")
        req = ConversionRequest(input_path=str(self.input_dir), output_path=str(self.output_dir),
                                formats=["psd"], workers=1, log_dir=str(self.log_dir))
        with patch.object(web_app.manager.runner, "_process_file_task", side_effect=fail_file), patch.object(
            web_app.manager.runner, "_new_job_id", side_effect=["job-evict-first", "job-evict-second"]
        ):
            for _ in range(2):
                summary = web_app.manager.create_job(req)
                web_app.manager._jobs[summary.job_id].thread.join(2)
        self.assertIsNone(web_app.manager.get_job("job-evict-first"))
        detail = self.client.get("/api/jobs/job-evict-first").get_json()
        self.assertEqual(detail["summary"]["status"], "completed_with_errors")
        self.assertEqual(detail["results"][0]["error"], "fixture failure")
        history = self.client.get("/api/jobs?search=job-evict").get_json()
        self.assertEqual(len(history["jobs"]), 2)
        events = self.client.get("/api/jobs/job-evict-first/events?byte_offset=0&limit=2").get_json()
        self.assertEqual(len(events["events"]), 2)
        self.assertGreater(events["next_byte_offset"], 0)
        with patch.object(web_app.manager, "create_job", return_value=summary) as create:
            self.assertEqual(self.client.post("/api/jobs/job-evict-first/retry-failed").status_code, 201)
            self.assertFalse(create.call_args.args[0].overwrite)

    def test_preflight_rejects_output_decisions_for_unplanned_paths(self) -> None:
        response = self.client.post("/api/jobs/preflight", json={
            "input_path": str(self.input_dir), "output_path": str(self.output_dir),
            "formats": ["psd"], "output_actions": {str(self.root / "outside.psd"): "replace"},
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("not planned", response.get_json()["error"])

    def test_preflight_detects_cross_format_path_collisions_and_blocks_job(self) -> None:
        (self.input_dir / "a_flat.clip").write_bytes(b"data")
        payload = {"input_path": str(self.input_dir), "output_path": str(self.output_dir), "mirror_tree": False, "formats": ["psd", "flat_psd"]}
        response = self.client.post("/api/jobs/preflight", data=json_dumps(payload), content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["has_collisions"])
        start = self.client.post("/api/jobs", data=json_dumps(payload), content_type="application/json")
        self.assertEqual(start.status_code, 409)

    def test_job_history_search_and_archived_file_results(self) -> None:
        job_id = "job-history-example"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        summary = {
            "job_id": job_id, "status": "completed_with_errors", "created_at": "2026-09-01T00:00:00+00:00",
            "started_at": "2026-09-01T00:00:00+00:00", "finished_at": "2026-09-01T00:01:00+00:00",
            "total_files": 1, "completed_files": 0, "failed_files": 1, "skipped_files": 0, "canceled_files": 0,
            "warning_count": 0, "error_count": 1,
            "request": {"input_path": "C:/art", "output_path": "C:/exports", "formats": ["jpeg"]},
        }
        result = {"input_path": "C:/art/flower.clip", "status": "failed", "duration_ms": 3,
                  "outputs": [{"format": "jpeg", "path": "C:/exports/flower.jpeg", "status": "failed", "error": "gradient"}],
                  "warnings": [], "warning_details": [], "error": "JPEG compositing failed"}
        (job_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (job_dir / "events.jsonl").write_text(json.dumps({"type": "file_failed", "payload": result}) + "\n", encoding="utf-8")
        listing = self.client.get("/api/jobs?search=flower")
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.get_json()["jobs"][0]["job_id"], job_id)
        detail = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(detail.get_json()["results"][0]["outputs"][0]["format"], "jpeg")

    def test_retry_failed_uses_original_settings_and_disables_overwrite(self) -> None:
        job_id = "job-retry-example"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        summary = {
            "job_id": job_id, "status": "completed_with_errors", "request": {
                "input_path": str(self.input_dir), "output_path": str(self.output_dir), "formats": ["psd", "jpeg"],
                "workers": 1, "overwrite": True, "jpeg_quality": 88, "dpi": 300, "use_source_dpi": False,
                "blank_psd_preview": False, "layered_psd": True, "continue_on_error": True,
                "allow_large_file_parallelism": False, "recursive": True, "mirror_tree": True,
                "log_dir": str(self.log_dir), "preset_name": "print_bundle",
            }
        }
        (job_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        failed = {"input_path": str(self.input_dir / "a.clip"), "status": "failed", "outputs": []}
        (job_dir / "events.jsonl").write_text(json.dumps({"type": "file_failed", "payload": failed}) + "\n", encoding="utf-8")
        captured = {}
        from clip_converter.models import JobSummary
        def capture(req):
            captured["request"] = req
            return JobSummary(job_id="job-retried", status="queued")
        with patch.object(web_app.manager, "create_job", side_effect=capture):
            response = self.client.post(f"/api/jobs/{job_id}/retry-failed")
        self.assertEqual(response.status_code, 201)
        retry = captured["request"]
        self.assertEqual(retry.input_paths, [str(self.input_dir / "a.clip")])
        self.assertEqual(retry.formats, ["psd", "jpeg"])
        self.assertEqual(retry.jpeg_quality, 88)
        self.assertFalse(retry.overwrite)
        self.assertFalse(retry.recursive)
        self.assertEqual(retry.source_folders, [str(self.input_dir)])
        self.assertIsNone(retry.output_actions)

    def test_exports_folder_inside_the_source_needs_no_output_path(self) -> None:
        other = self.root / "other"
        other.mkdir()
        (other / "b.clip").write_bytes(b"data")
        payload = {"input_path": str(self.input_dir), "input_paths": [str(self.input_dir), str(other / "b.clip")],
                   "formats": ["png"], "exports_in_source": True}
        response = self.client.post("/api/jobs/preflight", json=payload)
        data = response.get_json()
        self.assertEqual(response.status_code, 200, data)
        self.assertEqual(data["output_roots"], [str(self.input_dir / "Exports"), str(other / "Exports")])
        self.assertTrue(data["can_start"])
        self.assertFalse((self.input_dir / "Exports").exists())
        request = web_app._build_request_from_payload(payload)
        from clip_converter import job_manager
        claimed = job_manager._claim_output_roots(request, "job-one")
        try:
            busy = self.client.post("/api/jobs/preflight", json={**payload, "input_paths": None,
                                                                 "input_path": str(other / "b.clip")}).get_json()
            self.assertTrue(busy["output_root_busy"])
        finally:
            job_manager._release_output_roots(claimed)
        self.assertEqual(self.client.post("/api/jobs/preflight", json={**payload, "exports_in_source": False}).status_code, 400)

    def test_every_exports_folder_of_a_job_can_be_opened(self) -> None:
        from dataclasses import asdict
        other = self.root / "other"
        (other / "Exports").mkdir(parents=True)
        exported = other / "Exports" / "b.png"
        exported.write_bytes(b"x")
        request = web_app._build_request_from_payload({
            "input_path": str(self.input_dir), "input_paths": [str(self.input_dir), str(other / "b.clip")],
            "formats": ["png"], "exports_in_source": True})
        job_dir = self.log_dir / "job-exports"
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({"job_id": "job-exports", "request": asdict(request)}), encoding="utf-8")
        with patch.object(web_app.os, "startfile", create=True) as start:
            url = "/api/jobs/job-exports/open-location"
            self.assertEqual(self.client.post(url, json={"path": str(exported), "action": "file"}).status_code, 200)
            outside = self.client.post(url, json={"path": str(self.input_dir / "a.clip"), "action": "file"})
        self.assertEqual(outside.status_code, 400)
        start.assert_called_once_with(str(exported))

    def test_inspect_counts_dropped_folders_and_files(self) -> None:
        other = self.root / "b.clip"
        other.write_bytes(b"data")
        data = self.client.post("/api/inspect-input", json={"paths": [str(self.input_dir), str(other)]}).get_json()
        self.assertEqual((data["count"], data["unsupported"], data["missing"]), (2, [], []))

    def test_retention_preview_is_read_only_and_delete_is_confirmed(self) -> None:
        job_id = "job-old-log"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        old = "2020-01-01T00:00:00+00:00"
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "status": "completed", "created_at": old, "finished_at": old,
            "request": {"input_path": "C:/in", "output_path": "C:/out"},
        }), encoding="utf-8")
        artifact = self.output_dir / "keep.jpeg"
        artifact.write_bytes(b"user export")
        preview = self.client.post("/api/jobs/retention/preview", json={"retention_days": 30})
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.get_json()["count"], 1)
        self.assertTrue((job_dir / "summary.json").exists())
        self.assertTrue(artifact.exists())
        denied = self.client.post("/api/jobs/retention/delete", json={"retention_days": 30, "job_ids": [job_id]})
        self.assertEqual(denied.status_code, 400)
        deleted = self.client.post("/api/jobs/retention/delete", json={"confirm": True, "retention_days": 30, "job_ids": [job_id]})
        self.assertEqual(deleted.get_json()["deleted"], [job_id])
        self.assertFalse(job_dir.exists())
        self.assertTrue(artifact.exists())

    def test_open_location_rejects_paths_outside_the_job(self) -> None:
        job_id = "job-open-example"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({"job_id": job_id, "request": {"output_path": str(self.output_dir)}}), encoding="utf-8")
        outside = self.root / "outside.txt"
        outside.write_text("x", encoding="utf-8")
        response = self.client.post(f"/api/jobs/{job_id}/open-location", json={"path": str(outside)})
        self.assertEqual(response.status_code, 400)

    def test_open_location_opens_valid_job_output_folder(self) -> None:
        job_id = "job-open-valid"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "request": {"output_path": str(self.output_dir)},
        }), encoding="utf-8")
        output = self.output_dir / "a.jpeg"
        output.write_bytes(b"existing output")
        with patch.object(web_app.os, "startfile", create=True) as startfile:
            response = self.client.post(
                f"/api/jobs/{job_id}/open-location", json={"path": str(output)},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["path"], str(self.output_dir))
        startfile.assert_called_once_with(str(self.output_dir))

    def test_open_location_falls_back_to_explorer_when_startfile_is_denied(self) -> None:
        job_id = "job-open-explorer-fallback"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "request": {"output_path": str(self.output_dir)},
        }), encoding="utf-8")
        output = self.output_dir / "a.jpeg"
        output.write_bytes(b"existing output")
        with patch.object(web_app.os, "startfile", side_effect=PermissionError("Access is denied."), create=True) as startfile:
            with patch.object(web_app.subprocess, "Popen") as popen, patch.object(
                web_app.subprocess, "STARTUPINFO", create=True
            ), patch.object(web_app.subprocess, "STARTF_USESHOWWINDOW", 1, create=True):
                response = self.client.post(
                    f"/api/jobs/{job_id}/open-location", json={"path": str(output)},
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["action"], "folder")
        startfile.assert_called_once_with(str(self.output_dir))
        popen_args = popen.call_args.args[0]
        self.assertEqual(popen_args[1:], ["/n,", "/e,", str(self.output_dir)])
        startupinfo = popen.call_args.kwargs["startupinfo"]
        self.assertEqual(startupinfo.wShowWindow, 1)

    def test_open_location_opens_exported_file_with_associated_application(self) -> None:
        job_id = "job-open-file"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "request": {"output_path": str(self.output_dir)},
        }), encoding="utf-8")
        output = self.output_dir / "a.psd"
        output.write_bytes(b"exported psd")
        with patch.object(web_app.os, "startfile", create=True) as startfile:
            response = self.client.post(
                f"/api/jobs/{job_id}/open-location", json={"path": str(output), "action": "file"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["action"], "file")
        startfile.assert_called_once_with(str(output))

    def test_open_location_rejects_log_files_as_open_file_action(self) -> None:
        job_id = "job-open-log-as-file"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        log_path = job_dir / "events.jsonl"
        log_path.write_text("{}\n", encoding="utf-8")
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "request": {"output_path": str(self.output_dir)},
        }), encoding="utf-8")
        response = self.client.post(
            f"/api/jobs/{job_id}/open-location", json={"path": str(log_path), "action": "file"},
        )
        self.assertEqual(response.status_code, 400)

    def test_diagnostics_checks_dependencies_paths_and_disk(self) -> None:
        response = self.client.get(f"/api/diagnostics?input_path={self.input_dir / 'a.clip'}&output_path={self.output_dir}")
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertTrue(result["paths"]["input"]["readable"])
        self.assertTrue(result["paths"]["output"]["writable"])
        self.assertIn("psd-tools", result["packages"])
        self.assertIn("free_bytes", result["disk"])

    def test_diagnostics_checks_each_multiline_input_path(self) -> None:
        missing = self.root / "missing.clip"
        response = self.client.get(
            f"/api/diagnostics?input_path={self.input_dir / 'a.clip'}%0A{missing}&output_path={self.output_dir}"
        )
        self.assertEqual(response.status_code, 200)
        input_check = response.get_json()["paths"]["input"]
        self.assertFalse(input_check["ok"])
        self.assertEqual(len(input_check["paths"]), 2)
        self.assertTrue(input_check["paths"][0]["readable"])
        self.assertFalse(input_check["paths"][1]["readable"])

    def test_retention_setting_is_persistent_and_bounded(self) -> None:
        saved = self.client.put("/api/settings", json={"retention_days": 45})
        self.assertEqual(saved.get_json()["retention_days"], 45)
        self.assertEqual(self.client.get("/api/settings").get_json()["retention_days"], 45)
        invalid = self.client.put("/api/settings", json={"retention_days": 0})
        self.assertEqual(invalid.status_code, 400)

    def test_create_job_rejects_non_layered_psd(self) -> None:
        res = self.client.post(
            "/api/jobs",
            data=json_dumps(
                {
                    "input_path": str(self.input_dir),
                    "output_path": str(self.output_dir),
                    "formats": ["psd"],
                    "layered_psd": False,
                    "log_dir": str(self.log_dir),
                }
            ),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 400)
        self.assertIn("Flattened PSD export is not supported", res.get_json().get("error", ""))

    def test_create_job_defaults_continue_on_error_true(self) -> None:
        res = self.client.post(
            "/api/jobs",
            data=json_dumps(
                {
                    "input_path": str(self.input_dir),
                    "output_path": str(self.output_dir),
                    "formats": ["psd"],
                    "log_dir": str(self.log_dir),
                }
            ),
            content_type="application/json",
        )
        self.assertEqual(res.status_code, 201)
        payload = res.get_json()["job"]
        request_payload = payload["request"]
        self.assertTrue(bool(request_payload.get("continue_on_error")))

        job_id = payload["job_id"]
        for _ in range(30):
            time.sleep(0.05)
            status = self.client.get(f"/api/jobs/{job_id}").get_json()["summary"]["status"]
            if status in {"completed", "completed_with_errors", "failed", "canceled", "interrupted"}:
                break

    def test_create_job_accepts_multiple_input_paths(self) -> None:
        input_dir_two = self.root / "in-two"
        input_dir_two.mkdir(parents=True)
        second_file = input_dir_two / "b.clip"
        second_file.write_bytes(b"data")

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(b"psd")

            class R:
                warnings = []

            return R()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            res = self.client.post(
                "/api/jobs",
                data=json_dumps(
                    {
                        "input_path": str(self.input_dir / "a.clip"),
                        "input_paths": [str(self.input_dir / "a.clip"), str(second_file)],
                        "output_path": str(self.output_dir),
                        "formats": ["psd"],
                        "log_dir": str(self.log_dir),
                    }
                ),
                content_type="application/json",
            )

            self.assertEqual(res.status_code, 201)
            job_id = res.get_json()["job"]["job_id"]

            for _ in range(50):
                time.sleep(0.05)
                status_res = self.client.get(f"/api/jobs/{job_id}")
                self.assertEqual(status_res.status_code, 200)
                summary = status_res.get_json()["summary"]
                if summary["status"] in {"completed", "completed_with_errors", "failed", "canceled"}:
                    break

        final_summary = self.client.get(f"/api/jobs/{job_id}").get_json()["summary"]
        self.assertIn(final_summary["status"], {"completed", "completed_with_errors"})
        self.assertEqual(final_summary["total_files"], 2)

    def test_job_lifecycle(self) -> None:
        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            time.sleep(0.06)
            output_psd.write_bytes(b"psd")

            class R:
                warnings = []

            return R()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            create_res = self.client.post(
                "/api/jobs",
                data=json_dumps(
                    {
                        "input_path": str(self.input_dir),
                        "output_path": str(self.output_dir),
                        "formats": ["psd"],
                        "log_dir": str(self.log_dir),
                    }
                ),
                content_type="application/json",
            )
            self.assertEqual(create_res.status_code, 201)
            job_id = create_res.get_json()["job"]["job_id"]

            final_status = None
            for _ in range(30):
                time.sleep(0.1)
                status_res = self.client.get(f"/api/jobs/{job_id}")
                self.assertEqual(status_res.status_code, 200)
                final_status = status_res.get_json()["summary"]["status"]
                if final_status in {"completed", "completed_with_errors", "failed", "canceled"}:
                    break

            self.assertIn(final_status, {"completed", "completed_with_errors"})

            events_res = self.client.get(f"/api/jobs/{job_id}/events")
            self.assertEqual(events_res.status_code, 200)
            events = events_res.get_json().get("events", [])
            self.assertTrue(any(ev.get("type") == "heartbeat" for ev in events))

    def test_job_lookup_falls_back_to_archived_summary(self) -> None:
        job_id = "job-archived-summary"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        summary = {
            "job_id": job_id,
            "status": "completed",
            "created_at": "2026-03-03T00:00:00+00:00",
            "started_at": "2026-03-03T00:00:01+00:00",
            "finished_at": "2026-03-03T00:00:10+00:00",
            "total_files": 1,
            "completed_files": 1,
            "failed_files": 0,
            "skipped_files": 0,
            "canceled_files": 0,
            "warning_count": 0,
            "error_count": 0,
            "request": {"input_path": "C:/in.clip", "output_path": "C:/out"},
            "summary_path": str(job_dir / "summary.json"),
            "events_path": str(job_dir / "events.jsonl"),
        }
        (job_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (job_dir / "events.jsonl").write_text("", encoding="utf-8")

        status_res = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(status_res.status_code, 200)
        self.assertEqual(status_res.get_json()["summary"]["status"], "completed")

    def test_job_lookup_derived_from_events_when_summary_missing(self) -> None:
        job_id = "job-archived-events"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)

        events = [
            {
                "timestamp": "2026-03-03T02:48:16+00:00",
                "type": "job_started",
                "payload": {"job_id": job_id, "request": {"formats": ["jpeg", "tiff"]}},
            },
            {
                "timestamp": "2026-03-03T02:48:16+00:00",
                "type": "heartbeat",
                "payload": {
                    "job_id": job_id,
                    "sequence": 1,
                    "status": "running",
                    "total_files": 3,
                    "completed_files": 0,
                    "failed_files": 0,
                    "skipped_files": 0,
                    "canceled_files": 0,
                    "pending_files": 3,
                },
            },
            {
                "timestamp": "2026-03-03T02:48:16+00:00",
                "type": "file_started",
                "payload": {"input_path": "D:/sample.clip", "output_base_path": "D:/out/sample"},
            },
        ]
        with (job_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")

        status_res = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(status_res.status_code, 200)
        summary = status_res.get_json()["summary"]
        self.assertEqual(summary["status"], "interrupted")
        self.assertEqual(summary["total_files"], 3)

        events_res = self.client.get(f"/api/jobs/{job_id}/events")
        self.assertEqual(events_res.status_code, 200)
        self.assertEqual(len(events_res.get_json()["events"]), 3)

    def test_checkpointed_running_summary_is_reported_as_interrupted(self) -> None:
        job_id = "job-interrupted-checkpoint"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        result = {"input_path": "C:/art/a.clip", "status": "completed", "outputs": []}
        (job_dir / "summary.json").write_text(json.dumps({
            "job_id": job_id, "status": "running", "total_files": 3,
            "completed_files": 0, "failed_files": 0, "skipped_files": 0, "canceled_files": 0,
            "request": {"input_path": "C:/art", "output_path": "C:/out"},
        }), encoding="utf-8")
        (job_dir / "events.jsonl").write_text(json.dumps({
            "type": "file_completed", "payload": result,
        }) + "\n", encoding="utf-8")
        response = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(response.get_json()["summary"]["status"], "interrupted")
        self.assertEqual(response.get_json()["summary"]["completed_files"], 1)
        self.assertEqual(response.get_json()["results"], [result])

    def test_archived_event_byte_paging_returns_incremental_offsets(self) -> None:
        job_id = "job-event-byte-pages"
        job_dir = self.log_dir / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(json.dumps({"job_id": job_id, "status": "completed"}), encoding="utf-8")
        events = [
            {"timestamp": "one", "type": "file_completed", "payload": {"input_path": "one.clip"}},
            {"timestamp": "two", "type": "file_failed", "payload": {"input_path": "two.clip"}},
        ]
        (job_dir / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        first = self.client.get(f"/api/jobs/{job_id}/events?byte_offset=0&limit=1")
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.get_json()["events"], [events[0]])
        second = self.client.get(f"/api/jobs/{job_id}/events?byte_offset={first.get_json()['next_byte_offset']}&limit=1")
        self.assertEqual(second.get_json()["events"], [events[1]])

    def test_active_job_endpoint_lists_active_jobs(self) -> None:
        from clip_converter.models import JobSummary
        active = JobSummary(job_id="job-live", status="running")
        with patch.object(web_app.manager, "list_active_jobs", return_value=[active]):
            response = self.client.get("/api/jobs/active")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["jobs"][0]["job_id"], "job-live")


def json_dumps(obj):
    return json.dumps(obj)


if __name__ == "__main__":
    unittest.main()
