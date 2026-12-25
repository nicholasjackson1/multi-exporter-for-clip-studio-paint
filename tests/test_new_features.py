"""Source inspection, preflight readiness, diagnostics checks and app settings."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import web_app
from clip_converter import job_manager, planning, request_builder
from clip_converter.app_settings import AppSettingsStore, SETTINGS_DEFAULTS
from clip_converter.input_inspect import inspect_input


class NewFeatureApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input_dir = self.root / "[02] Work" / "Set 1"
        (self.input_dir / "sub").mkdir(parents=True)
        self.output_dir = self.root / "out"
        self.output_dir.mkdir()
        (self.input_dir / "a b.clip").write_bytes(b"x" * 10)
        (self.input_dir / "sub" / "c.clip").write_bytes(b"x" * 5)
        (self.input_dir / "notes.txt").write_text("skip me")
        self._saved = (web_app.DEFAULT_LOG_DIR, web_app.app_settings, web_app.preset_store,
                       planning.LARGE_CLIP_THRESHOLD_BYTES, job_manager.LARGE_CLIP_THRESHOLD_BYTES,
                       request_builder.DEFAULT_WORKERS_OVERRIDE, web_app.startup_settings_error, web_app.BUILTIN_LOG_DIR)
        web_app.DEFAULT_LOG_DIR = web_app.BUILTIN_LOG_DIR = self.root / "logs"
        web_app.app_settings = AppSettingsStore(self.root / "settings.json")
        web_app.preset_store = web_app.PresetStore(self.root / "presets.json")
        self.client = web_app.create_app().test_client()

    def tearDown(self) -> None:
        (web_app.DEFAULT_LOG_DIR, web_app.app_settings, web_app.preset_store,
         planning.LARGE_CLIP_THRESHOLD_BYTES, job_manager.LARGE_CLIP_THRESHOLD_BYTES,
         request_builder.DEFAULT_WORKERS_OVERRIDE, web_app.startup_settings_error, web_app.BUILTIN_LOG_DIR) = self._saved
        self.tmp.cleanup()

    # -- inspect-input
    def test_folder_count_respects_recursive_and_brackets(self) -> None:
        deep = self.client.post("/api/inspect-input", json={"paths": [str(self.input_dir)], "recursive": True}).get_json()
        self.assertEqual((deep["kind"], deep["count"], deep["by_type"]), ("folder", 2, {".clip": 2}))
        flat = self.client.post("/api/inspect-input", json={"paths": [str(self.input_dir)], "recursive": False}).get_json()
        self.assertEqual(flat["count"], 1)
        self.assertFalse(flat["capped"])

    def test_single_and_multiple_files_and_missing(self) -> None:
        one = self.client.post("/api/inspect-input", json={"paths": [str(self.input_dir / "a b.clip")]}).get_json()
        self.assertEqual((one["kind"], one["count"], one["total_bytes"]), ("file", 1, 10))
        many = self.client.post("/api/inspect-input", json={"paths": [
            str(self.input_dir / "a b.clip"), str(self.input_dir / "sub" / "c.clip"), str(self.root / "gone.clip"),
        ]}).get_json()
        self.assertEqual((many["kind"], many["count"], many["total_bytes"]), ("files", 2, 15))
        self.assertEqual(many["missing"], [str(self.root / "gone.clip")])
        missing = self.client.post("/api/inspect-input", json={"paths": [str(self.root / "nope")]}).get_json()
        self.assertEqual(missing["missing"], [str(self.root / "nope")])
        txt = self.client.post("/api/inspect-input", json={"paths": [str(self.input_dir / "notes.txt")]}).get_json()
        self.assertEqual((txt["count"], txt["unsupported"]), (0, [str(self.input_dir / "notes.txt")]))

    def test_empty_folder_cap_and_time_budget(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(inspect_input([str(empty)], True)["count"], 0)
        for index in range(12):
            (empty / f"{index}.clip").write_bytes(b"")
        capped = inspect_input([str(empty)], True, cap=5)
        self.assertEqual((capped["count"], capped["capped"]), (5, True))
        out_of_time = inspect_input([str(empty)], True, time_budget_sec=-1)
        self.assertTrue(out_of_time["timed_out"])

    def test_inspect_input_validates_payload(self) -> None:
        self.assertEqual(self.client.post("/api/inspect-input", json={"paths": 5}).status_code, 400)
        self.assertEqual(self.client.post("/api/inspect-input", json={"paths": ["a"], "recursive": "yes"}).status_code, 400)
        self.assertEqual(self.client.post("/api/inspect-input", json={"paths": ["a"] * 1001}).status_code, 400)
        none = self.client.post("/api/inspect-input", json={"paths": ["  "]}).get_json()
        self.assertEqual(none["kind"], "none")

    # -- preflight readiness
    def _preflight(self, **extra):
        payload = {"input_path": str(self.input_dir), "output_path": str(self.output_dir), "formats": ["psd"], **extra}
        response = self.client.post("/api/jobs/preflight", json=payload)
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()

    def test_preflight_ready_warnings_and_blocked(self) -> None:
        ready = self._preflight()
        self.assertEqual((ready["status"], ready["issues"]), ("ready", []))
        existing = self.output_dir / "a b.psd"
        existing.write_bytes(b"not a psd")
        warned = self._preflight()
        self.assertEqual(warned["status"], "warnings")
        self.assertTrue(any("already exist" in issue["message"] for issue in warned["issues"]))
        self.assertTrue(any("unreadable" in issue["message"] for issue in warned["issues"]))
        replacing = self._preflight(overwrite=True)
        self.assertTrue(any("will be replaced" in issue["message"] for issue in replacing["issues"]))
        existing.unlink()
        (self.input_dir / "a b_flat.clip").write_bytes(b"x")
        blocked = self._preflight(mirror_tree=False, recursive=False, formats=["psd", "flat_psd"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertFalse(blocked["can_start"])
        self.assertEqual(blocked["issues"][0]["level"], "error")

    def test_safeguard_is_info_and_override_is_warning(self) -> None:
        result = {"large_file_safeguard_enabled": True, "effective_workers": 1, "largest_input_bytes": 2 ** 30, "files": []}
        self.assertEqual(planning.preflight_readiness(result)["status"], "ready")
        result = {"allow_large_file_parallelism": True, "largest_input_bytes": 2 ** 30,
                  "large_clip_threshold_bytes": 2 ** 20, "requested_workers": 2, "files": []}
        self.assertEqual(planning.preflight_readiness(result)["status"], "warnings")

    # -- diagnostics
    def test_diagnostics_checks_field(self) -> None:
        data = self.client.get("/api/diagnostics").get_json()
        self.assertEqual([check["id"] for check in data["checks"]], ["packages", "converter", "paths", "space"])
        self.assertEqual(data["checks"][2]["status"], "warn")
        self.assertIn("packages", data)  # existing detail output kept
        paths = self.client.get("/api/diagnostics", query_string={
            "input_path": str(self.root / "missing.clip"), "output_path": str(self.output_dir)}).get_json()
        self.assertEqual(paths["checks"][2]["status"], "fail")
        good = self.client.get("/api/diagnostics", query_string={
            "input_path": str(self.input_dir), "output_path": str(self.output_dir)}).get_json()
        self.assertEqual(good["checks"][2]["status"], "pass")
        self.assertEqual(good["checks"][3]["status"], "pass")

    # -- app settings
    def test_app_settings_defaults_save_and_validation(self) -> None:
        initial = self.client.get("/api/app-settings").get_json()
        self.assertEqual(initial["settings"], SETTINGS_DEFAULTS)
        self.assertEqual(initial["restart_pending"], [])
        saved = self.client.put("/api/app-settings", json={
            "default_output_path": str(self.output_dir), "default_preset": "print_bundle",
            "default_jpeg_quality": 85, "notify_on_finish": True, "large_file_threshold_mb": 400,
            "default_workers": 3, "log_dir": str(self.root / "elsewhere"),
        })
        self.assertEqual(saved.status_code, 200, saved.get_json())
        body = saved.get_json()
        self.assertEqual(body["settings"]["default_jpeg_quality"], 85)
        self.assertEqual(sorted(body["restart_pending"]), ["default_workers", "large_file_threshold_mb", "log_dir"])
        self.assertEqual(self.client.get("/api/app-settings").get_json()["settings"]["default_preset"], "print_bundle")
        # Partial updates keep other fields.
        partial = self.client.put("/api/app-settings", json={"notify_on_finish": False}).get_json()
        self.assertEqual(partial["settings"]["default_workers"], 3)
        for bad in ({"default_jpeg_quality": 0}, {"default_dpi": "x"}, {"log_dir": "relative/path"},
                    {"default_preset": "no-such"}, {"surprise": 1}, {"notify_on_finish": "yes"},
                    {"large_file_threshold_mb": 1}):
            self.assertEqual(self.client.put("/api/app-settings", json=bad).status_code, 400, bad)
        # The legacy retention endpoint is unchanged.
        self.assertIn("retention_days", self.client.get("/api/settings").get_json())

    def test_damaged_settings_file_falls_back_per_field(self) -> None:
        path = self.root / "settings.json"
        path.write_text('{"default_dpi": 600, "default_workers": -4, "unknown": 1}', encoding="utf-8")
        loaded = AppSettingsStore(path).load()
        self.assertEqual((loaded["default_dpi"], loaded["default_workers"]), (600, None))
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(AppSettingsStore(path).load(), SETTINGS_DEFAULTS)

    def test_startup_settings_apply_limits_and_log_folder(self) -> None:
        log_dir = self.root / "custom logs"
        web_app.app_settings.save({"large_file_threshold_mb": 300, "default_workers": 2, "log_dir": str(log_dir)})
        web_app.apply_startup_settings()
        self.assertEqual(planning.LARGE_CLIP_THRESHOLD_BYTES, 300 * 1024 * 1024)
        self.assertEqual(job_manager.LARGE_CLIP_THRESHOLD_BYTES, 300 * 1024 * 1024)
        self.assertEqual(request_builder.default_worker_count(), 2)
        self.assertEqual(web_app.DEFAULT_LOG_DIR, log_dir.resolve())
        self.assertTrue(log_dir.is_dir())
        self.assertEqual(self.client.get("/api/app-settings").get_json()["restart_pending"], [])
        preflight = self._preflight()
        self.assertEqual(preflight["large_clip_threshold_bytes"], 300 * 1024 * 1024)

    def test_page_has_new_controls(self) -> None:
        page = self.client.get("/").get_data(as_text=True)
        for element_id in ("source_chip", "preflight_badge", "preflight_issues", "events_follow", "events_new_pill",
                           "copy_log_btn", "open_log_folder_btn", "event_job_id", "diag_check_packages",
                           "diagnostics_details", "settings_btn", "settings_drawer", "settings_save"):
            self.assertIn(f'id="{element_id}"', page)
        self.assertIn('aria-label="Close settings"', page)
        self.assertIn("Applies after restart", page)


if __name__ == "__main__":
    unittest.main()
