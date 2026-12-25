"""Local-only request checks, packaged-app paths and helper commands."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import desktop
import run
import web_app
from clip_converter import runtime


class RequestOriginTests(unittest.TestCase):
    def setUp(self):
        self.client = web_app.create_app().test_client()

    def test_other_sites_cannot_start_jobs(self):
        with patch.object(web_app.manager, "create_job") as create_job:
            for origin in ("https://example.com", "http://127.0.0.1:9999", "null"):
                response = self.client.post("/api/jobs", data='{"input_path": "a", "output_path": "b"}',
                                            content_type="text/plain", headers={"Origin": origin},
                                            base_url="http://127.0.0.1:8135")
                self.assertEqual(response.status_code, 403, origin)
        create_job.assert_not_called()

    def test_unknown_host_names_are_rejected(self):
        self.assertEqual(self.client.get("/api/jobs", base_url="http://evil.example:8135").status_code, 403)

    def test_own_page_and_local_names_work(self):
        for base in ("http://127.0.0.1:8135", "http://localhost:8135", "http://[::1]:8135"):
            response = self.client.get("/api/health", base_url=base, headers={"Origin": base})
            self.assertEqual(response.status_code, 200, base)

    def test_explicit_host_option_is_allowed(self):
        client = web_app.create_app(allowed_hosts=["studio-pc"]).test_client()
        self.assertEqual(client.get("/api/health", base_url="http://studio-pc:8135").status_code, 200)


class RuntimeTests(unittest.TestCase):
    def test_source_run_uses_python_and_project_folder(self):
        command = runtime.helper_command("fast_vendor")
        self.assertEqual(command[0], sys.executable)
        self.assertTrue(Path(command[1]).is_file())
        self.assertEqual(runtime.data_dir(Path("project")), Path("project"))

    def test_packaged_run_uses_console_program_and_user_profile(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "executable", str(Path(folder) / "Multi-Exporter for Clip Studio Paint.exe")), \
                patch.dict("os.environ", {"LOCALAPPDATA": folder}):
            self.assertEqual(runtime.helper_command("native_picker"),
                             [str(Path(folder) / "clip-exporter-cli.exe"), "--clip-helper", "native_picker"])
            self.assertEqual(runtime.data_dir(Path("app")), Path(folder) / "ClipStudioMultiExporter")

    def test_unknown_helpers_are_refused(self):
        with self.assertRaises(ValueError):
            runtime.helper_command("other")
        with self.assertRaises(SystemExit):
            runtime.run_helper(["other"])


class DesktopTests(unittest.TestCase):
    def test_second_launch_shows_the_running_app(self):
        with patch.object(run, "_is_web_server_running", return_value=True), \
                patch.object(desktop, "start_server") as start, patch.object(desktop.webbrowser, "open") as browser:
            self.assertEqual(desktop.main([]), 0)
        start.assert_not_called()
        browser.assert_called_once_with("http://127.0.0.1:8135")

    def test_missing_window_support_falls_back_to_browser_and_stops_cleanly(self):
        server = types.SimpleNamespace(server_port=4321, shutdown=unittest.mock.Mock())
        with patch.object(run, "_is_web_server_running", return_value=False), \
                patch.object(desktop, "start_server", return_value=server), \
                patch.object(desktop, "show_window", side_effect=RuntimeError("no WebView2")), \
                patch.object(desktop, "_message") as message, patch.object(desktop.webbrowser, "open") as browser:
            self.assertEqual(desktop.main([]), 0)
        browser.assert_called_once_with("http://127.0.0.1:4321")
        self.assertIn("no WebView2", message.call_args.args[0])
        server.shutdown.assert_called_once()

    def test_dropped_files_reach_the_page_with_full_paths(self):
        event = {"dataTransfer": {"files": [{"name": "a.clip", "pywebviewFullPath": "C:\\Art\\a.clip"}, {"name": "b"}]}}
        self.assertEqual(desktop.dropped_paths(event), ["C:\\Art\\a.clip"])
        self.assertEqual(desktop.dropped_paths({}), [])

    def test_port_used_by_another_program_is_reported(self):
        args = run.build_parser().parse_args(["web"])
        with patch.object(run, "_is_port_open", return_value=True), \
                patch.object(run, "urlopen", side_effect=OSError("not ours")), patch("builtins.print") as output:
            self.assertEqual(run.run_web(args), 1)
        self.assertIn("another program", output.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
