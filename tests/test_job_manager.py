from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter.job_manager import LARGE_CLIP_THRESHOLD_BYTES, ConversionJobManager, ConversionRunner, OutputRootConflictError, _read_clip_source_dpi, run_conversion_sync
from clip_converter.flatten_outputs import FlattenExportError, FlattenCanceledError
from photoshop_fixtures import photoshop_bytes
from clip_converter.logging_io import JobLogWriter
from clip_converter import provenance
from clip_converter.engine_upstream import default_vendor_script
from clip_converter.models import ConversionRequest, FileTaskResult, FormatResult


class JobManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.input_dir = self.root / "in"
        self.output_dir = self.root / "out"
        self.log_dir = self.root / "logs"
        self.input_dir.mkdir(parents=True)
        self.output_dir.mkdir(parents=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _request(self, formats):
        return ConversionRequest(
            input_path=str(self.input_dir),
            output_path=str(self.output_dir),
            formats=formats,
            workers=2,
            log_dir=str(self.log_dir),
        )

    def test_sync_conversion_with_mocked_engine(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))

            class R:
                warnings = []

            return R()

        def fake_flatten(psd_path, output_base, formats, **kwargs):
            output = output_base.with_suffix(".png")
            output.write_bytes(b"png")
            return [FormatResult(format="png", path=str(output), status="written")], []

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd), patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=fake_flatten
        ):
            result = run_conversion_sync(self._request(["psd", "png"]))

        self.assertIn(result.summary.status, {"completed", "completed_with_errors"})
        self.assertEqual(result.summary.failed_files, 0)
        self.assertTrue((self.output_dir / "a.psd").exists())

    @unittest.skipUnless(os.name == "nt", "Windows sharing semantics")
    def test_psd_commit_waits_for_sync_client_holding_temporary_file(self) -> None:
        # Google Drive opens a fresh temp PSD without FILE_SHARE_DELETE; the rename must wait, not fail.
        (self.input_dir / "a.clip").write_bytes(b"data")
        held = []

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))
            handle = output_psd.open("rb")
            held.append(handle)
            threading.Timer(0.8, handle.close).start()
            return type("R", (), {"warnings": []})()

        try:
            with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
                result = run_conversion_sync(self._request(["psd"]))
        finally:
            for handle in held:
                handle.close()
        self.assertEqual(result.summary.failed_files, 0)
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue((self.output_dir / "a.psd").read_bytes().startswith(b"8BPS"))
        self.assertEqual(list(self.output_dir.glob(".*.tmp.psd")), [])

    def test_skip_when_outputs_exist_and_overwrite_false(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        (self.output_dir / "a.psd").write_bytes(photoshop_bytes())

        with patch("clip_converter.job_manager.run_clip_to_psd") as mocked_run:
            result = run_conversion_sync(self._request(["psd"]))

        mocked_run.assert_not_called()
        self.assertEqual(result.summary.skipped_files, 1)

    def test_corrupt_existing_psd_is_regenerated_without_overwrite_flag(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        destination = self.output_dir / "a.psd"
        destination.write_bytes(photoshop_bytes()[:-1])

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes())
            return type("R", (), {"warnings": []})()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            result = run_conversion_sync(self._request(["psd"]))
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue(destination.read_bytes().startswith(b"8BPS\x00\x01"))
        self.assertTrue(any("invalid existing psd" in item.lower() for item in result.results[0].warnings))

    def test_manager_rejects_overlapping_active_output_jobs(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        manager = ConversionJobManager(heartbeat_interval_sec=0.05)
        started, release = threading.Event(), threading.Event()

        def blocked_run(**kwargs):
            started.set()
            release.wait(timeout=2)
            req = kwargs["request"]
            from clip_converter.models import ConversionJob, JobSummary
            summary = JobSummary(job_id=kwargs["job_id"], status="completed", request={})
            return ConversionJob(summary=summary, results=[])

        with patch.object(manager.runner, "_run_impl", side_effect=blocked_run):
            first = manager.create_job(self._request(["psd"]))
            self.assertTrue(started.wait(timeout=1))
            with self.assertRaises(OutputRootConflictError):
                manager.create_job(self._request(["jpeg"]))
            release.set()
            manager._jobs[first.job_id].thread.join(timeout=2)

    def test_completed_metadata_is_bounded_results_are_disk_loaded_and_active_job_survives(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"fixture")
        manager = ConversionJobManager(max_completed_jobs=2)
        active_started, release = threading.Event(), threading.Event()
        def process(task, request, *args):
            if request.output_path.endswith("active"):
                active_started.set()
                release.wait(5)
            return FileTaskResult(input_path=task.input_path, status="completed", duration_ms=1)
        request = self._request(["psd"])
        request.output_path = str(self.root / "active")
        with patch.object(manager.runner, "_process_file_task", side_effect=process), patch.object(
            manager.runner, "_new_job_id", side_effect=[f"job-bound-{i}" for i in range(6)]
        ):
            active = manager.create_job(request)
            active_thread = manager._jobs[active.job_id].thread
            try:
                self.assertTrue(active_started.wait(1))
                for index in range(5):
                    done = manager.create_job(self._request(["psd"]))
                    manager._jobs[done.job_id].thread.join(2)
                    self.assertIn(active.job_id, manager._jobs)
                    self.assertLessEqual(len(manager._jobs), 3)
                    self.assertFalse(hasattr(manager._jobs[done.job_id], "results"))
                    loaded = manager.get_job(done.job_id)
                    self.assertEqual(len(loaded.results), 1)
                    loaded.results.clear()
                    self.assertEqual(len(manager.get_job(done.job_id).results), 1)
                self.assertIsNone(manager.get_job("job-bound-1"))
                self.assertTrue((self.log_dir / "job-bound-1" / "events.jsonl").is_file())
                self.assertEqual([job.job_id for job in manager.list_active_jobs()], [active.job_id])
            finally:
                release.set()
                active_thread.join(2)

    def test_flatten_cancellation_preserves_partial_results_without_retry_or_failure_event(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"fixture")
        (self.output_dir / "a.psd").write_bytes(photoshop_bytes())
        identity = provenance.conversion_identity(self.input_dir / "a.clip", default_vendor_script(), False, threading.Event())
        provenance.record(self.output_dir / "a.psd", identity, threading.Event())
        partial = FormatResult(format="png", path=str(self.output_dir / "a.png"), status="written")
        def canceled_export(**kwargs):
            kwargs["cancel_event"].set()
            raise FlattenCanceledError([partial], ["fixture warning"])
        with patch("clip_converter.job_manager.run_clip_to_psd") as engine, patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=canceled_export
        ):
            result = run_conversion_sync(self._request(["psd", "png", "jpeg"]))
        engine.assert_not_called()
        self.assertEqual(result.results[0].status, "canceled")
        self.assertEqual(result.summary.status, "canceled")
        self.assertEqual([out.format for out in result.results[0].outputs], ["psd", "png"])
        self.assertIn("fixture warning", result.results[0].warnings)
        self.assertNotIn('"type": "flatten_failed"', Path(result.summary.events_path).read_text())

    def test_large_batch_keeps_executor_submission_window_bounded(self) -> None:
        from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor
        from clip_converter.models import FileTaskResult

        for index in range(12):
            (self.input_dir / f"{index:02}.clip").write_bytes(b"x")
        metrics = {"outstanding": 0, "maximum": 0}
        metrics_lock = threading.Lock()

        class TrackingExecutor:
            def __init__(self, max_workers):
                self.pool = RealThreadPoolExecutor(max_workers=max_workers)

            def __enter__(self):
                self.pool.__enter__()
                return self

            def __exit__(self, *args):
                return self.pool.__exit__(*args)

            def submit(self, callback, *args):
                with metrics_lock:
                    metrics["outstanding"] += 1
                    metrics["maximum"] = max(metrics["maximum"], metrics["outstanding"])

                def run():
                    try:
                        return callback(*args)
                    finally:
                        with metrics_lock:
                            metrics["outstanding"] -= 1

                return self.pool.submit(run)

        def fake_file(task, request, cancel_event, logger, index, total):
            time.sleep(0.01)
            return FileTaskResult(input_path=task.input_path, status="completed", duration_ms=1)

        manager = ConversionJobManager()
        with patch("clip_converter.job_manager.ThreadPoolExecutor", TrackingExecutor), patch.object(
            manager.runner, "_process_file_task", side_effect=fake_file
        ):
            summary = manager.create_job(self._request(["psd"]))
            manager._jobs[summary.job_id].thread.join(timeout=5)
            result = manager.get_job(summary.job_id)

        self.assertEqual(result.summary.completed_files, 12)
        self.assertLessEqual(metrics["maximum"], 2)

    def test_cancel_marks_unsubmitted_batch_files_canceled(self) -> None:
        from clip_converter.models import FileTaskResult

        for index in range(12):
            (self.input_dir / f"{index:02}.clip").write_bytes(b"x")
        first_workers_started = threading.Event()
        started_count = 0
        started_lock = threading.Lock()

        def wait_until_cancelled(task, request, cancel_event, logger, index, total):
            nonlocal started_count
            with started_lock:
                started_count += 1
                if started_count >= 2:
                    first_workers_started.set()
            cancel_event.wait(timeout=3)
            return FileTaskResult(input_path=task.input_path, status="canceled", duration_ms=1)

        manager = ConversionJobManager()
        with patch.object(manager.runner, "_process_file_task", side_effect=wait_until_cancelled):
            summary = manager.create_job(self._request(["psd"]))
            self.assertTrue(first_workers_started.wait(timeout=2))
            self.assertTrue(manager.cancel_job(summary.job_id))
            manager._jobs[summary.job_id].thread.join(timeout=5)
            result = manager.get_job(summary.job_id)

        self.assertEqual(result.summary.total_files, 12)
        self.assertEqual(result.summary.canceled_files, 12)
        self.assertEqual(result.summary.status, "canceled")

    def test_explicit_output_replace_decision_overrides_safe_skip_default(self) -> None:
        source = self.input_dir / "a.clip"
        source.write_bytes(b"data")
        destination = self.output_dir / "a.psd"
        destination.write_bytes(b"8BPS\x00\x01previous-valid-content")
        request = self._request(["psd"])
        request.output_actions = {str(destination): "replace"}

        def write_replacement(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes() + b"new-content")
            return type("R", (), {"warnings": []})()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=write_replacement) as convert:
            result = run_conversion_sync(request)
        convert.assert_called_once()
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue(destination.read_bytes().endswith(b"new-content"))

    def test_checkpoint_write_failure_preserves_previous_summary_and_results(self) -> None:
        log = JobLogWriter(self.log_dir, "job-checkpoint")
        from clip_converter.models import JobSummary
        result = FileTaskResult(input_path="a.clip", status="completed", duration_ms=4)
        first = JobSummary(job_id="job-checkpoint", status="running", completed_files=1, total_files=2)
        log.write_summary(first, results=[result])
        before = log.summary_path.read_bytes()
        second = JobSummary(job_id="job-checkpoint", status="completed", completed_files=2, total_files=2)
        with patch("clip_converter.logging_io.os.replace", side_effect=OSError("simulated checkpoint failure")):
            with self.assertRaisesRegex(OSError, "simulated checkpoint failure"):
                log.write_summary(second)
        self.assertEqual(log.summary_path.read_bytes(), before)
        payload = json.loads(log.summary_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["results"][0]["input_path"], "a.clip")
        self.assertEqual(list(self.log_dir.joinpath("job-checkpoint").glob(".summary.*.tmp")), [])

    def test_failed_photoshop_attempt_preserves_existing_destination(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        destination = self.output_dir / "a.psd"
        destination.write_bytes(b"8BPS\x00\x01previous-valid-psd")

        def partial_failure(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(b"partial-psd")
            raise RuntimeError("simulated converter failure")

        request = self._request(["psd"])
        request.overwrite = True
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=partial_failure):
            result = run_conversion_sync(request)

        self.assertEqual(result.summary.failed_files, 1)
        self.assertEqual(destination.read_bytes(), b"8BPS\x00\x01previous-valid-psd")
        self.assertEqual(list(self.output_dir.glob(".a.*.tmp.psd")), [])

    def test_partial_flatten_results_are_attached_to_failed_file(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))

            class R:
                warnings = []

            return R()

        partial = FormatResult(format="png", path=str(self.output_dir / "a.png"), status="written")
        failure = FlattenExportError(
            "jpeg failed", [partial], [], failed_stage="image_encode_or_output_write"
        )
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd), patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=failure
        ):
            result = run_conversion_sync(self._request(["psd", "png", "jpeg"]))

        self.assertEqual(result.summary.failed_files, 1)
        formats = {item.format for item in result.results[0].outputs}
        self.assertEqual(formats, {"psd", "png"})
        event_rows = [
            json.loads(line)
            for line in Path(result.summary.events_path).read_text(encoding="utf-8").splitlines()
        ]
        flatten_failure = next(row for row in event_rows if row["type"] == "flatten_failed")
        self.assertEqual(flatten_failure["payload"]["stage"], "image_encode_or_output_write")
        self.assertEqual(flatten_failure["payload"]["exception_type"], "FlattenExportError")
        self.assertIn("Traceback", flatten_failure["payload"]["traceback"])

    def test_background_runner_exception_sets_failed_terminal_status(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        manager = ConversionJobManager(heartbeat_interval_sec=0.05)
        with patch.object(manager.runner, "_run_impl", side_effect=RuntimeError("runner exploded")):
            summary = manager.create_job(self._request(["psd"]))
            manager._jobs[summary.job_id].thread.join(timeout=2)
            for _ in range(40):
                job = manager.get_job(summary.job_id)
                if job and job.summary.status == "failed":
                    break
                time.sleep(0.025)

        final_job = manager.get_job(summary.job_id)
        self.assertIsNotNone(final_job)
        self.assertEqual(final_job.summary.status, "failed")
        self.assertGreaterEqual(final_job.summary.error_count, 1)

    def test_reuses_existing_psd_for_flatten_only_when_overwrite_off(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        (self.output_dir / "a.psd").write_bytes(photoshop_bytes())
        identity = provenance.conversion_identity(self.input_dir / "a.clip", default_vendor_script(), False, threading.Event())
        provenance.record(self.output_dir / "a.psd", identity, threading.Event())

        def fake_flatten(psd_path, output_base, formats, **kwargs):
            output = output_base.with_suffix(".jpeg")
            output.write_bytes(b"jpeg")
            return [FormatResult(format="jpeg", path=str(output), status="written")], []

        with patch("clip_converter.job_manager.run_clip_to_psd") as mocked_run, patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=fake_flatten
        ):
            result = run_conversion_sync(self._request(["jpeg"]))

        mocked_run.assert_not_called()
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue((self.output_dir / "a.jpeg").exists())

    def test_flattened_formats_render_from_clip_without_psd_intermediate(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        calls = []

        def fake_flatten(psd_path, output_base, formats, **kwargs):
            calls.append((psd_path, kwargs.get("source_clip")))
            output = output_base.with_suffix(".jpeg")
            output.write_bytes(b"jpeg")
            return [FormatResult(format="jpeg", path=str(output), status="written")], []

        with patch("clip_converter.job_manager.run_clip_to_psd") as mocked_run, patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=fake_flatten
        ):
            result = run_conversion_sync(self._request(["jpeg"]))

        self.assertEqual(result.summary.completed_files, 1)
        mocked_run.assert_not_called()
        self.assertEqual(calls, [(None, self.input_dir / "a.clip")])
        self.assertFalse((self.output_dir / "a.psd").exists())

    def test_falls_back_to_temporary_psd_when_direct_render_unavailable(self) -> None:
        from clip_converter.clip_render import ClipRenderError
        (self.input_dir / "a.clip").write_bytes(b"data")
        calls = []

        def fake_flatten(psd_path, output_base, formats, **kwargs):
            calls.append(psd_path)
            if psd_path is None:
                raise ClipRenderError("unsupported structure")
            self.assertTrue(psd_path.exists())
            output = output_base.with_suffix(".jpeg")
            output.write_bytes(b"jpeg")
            return [FormatResult(format="jpeg", path=str(output), status="written")], []

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))
            return type("R", (), {"warnings": []})()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd) as mocked_run, patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=fake_flatten
        ):
            result = run_conversion_sync(self._request(["jpeg"]))

        self.assertEqual(result.summary.completed_files, 1)
        self.assertEqual(mocked_run.call_count, 1)
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1].exists())  # temporary intermediate removed
        self.assertFalse((self.output_dir / "a.psd").exists())
        self.assertTrue(any("legacy psd-based renderer" in w.lower() for w in result.results[0].warnings))

    def test_failed_fallback_reports_requested_formats_not_the_intermediate_psd(self) -> None:
        from clip_converter.clip_render import ClipRenderError
        (self.input_dir / "a.clip").write_bytes(b"data")

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=RuntimeError("bad container")), patch(
            "clip_converter.job_manager.export_flattened_formats", side_effect=ClipRenderError("unsupported structure")
        ):
            result = run_conversion_sync(self._request(["png", "jpeg"]))

        self.assertEqual(result.summary.failed_files, 1)
        outputs = result.results[0].outputs
        self.assertEqual([(item.format, item.status) for item in outputs], [("png", "failed"), ("jpeg", "failed")])
        self.assertTrue(all("bad container" in item.error for item in outputs))

    def test_heartbeat_events_written(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")

        def slow_run_clip_to_psd(input_clip, output_psd, **kwargs):
            time.sleep(0.08)
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))

            class R:
                warnings = []

            return R()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=slow_run_clip_to_psd):
            result = run_conversion_sync(self._request(["psd"]), heartbeat_interval_sec=0.02)

        events_path = Path(result.summary.events_path)
        self.assertTrue(events_path.exists())

        events = []
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))

        heartbeat_events = [event for event in events if event.get("type") == "heartbeat"]
        self.assertGreaterEqual(len(heartbeat_events), 2)
        self.assertTrue(any(bool(event.get("payload", {}).get("final")) for event in heartbeat_events))

    def test_cancel_request_sets_canceling_state(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")

        from clip_converter.engine_upstream import ConversionCanceledError

        def cancelable_run_clip_to_psd(input_clip, output_psd, **kwargs):
            cancel_event = kwargs.get("cancel_event")
            for _ in range(80):
                if cancel_event is not None and cancel_event.is_set():
                    raise ConversionCanceledError("Conversion canceled by user.")
                time.sleep(0.02)

            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))

            class R:
                warnings = []

            return R()

        manager = ConversionJobManager()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=cancelable_run_clip_to_psd):
            summary = manager.create_job(self._request(["psd"]))
            canceled = manager.cancel_job(summary.job_id)
            self.assertTrue(canceled)

            deadline = time.time() + 5.0
            job = None
            while time.time() < deadline:
                job = manager.get_job(summary.job_id)
                if job and job.summary.status in {"canceled", "failed", "completed", "completed_with_errors"}:
                    break
                time.sleep(0.05)

        self.assertIsNotNone(job)
        self.assertEqual(job.summary.status, "canceled")

    def test_read_clip_source_dpi_from_canvas_table(self) -> None:
        clip_path = self.input_dir / "dpi.clip"
        conn = sqlite3.connect(str(clip_path))
        try:
            conn.execute("CREATE TABLE Canvas (CanvasResolution REAL)")
            conn.execute("INSERT INTO Canvas (CanvasResolution) VALUES (?)", (900,))
            conn.commit()
        finally:
            conn.close()

        self.assertEqual(_read_clip_source_dpi(clip_path), 900)

    def test_read_clip_source_dpi_from_clip_container_chunk(self) -> None:
        sqlite_payload = self.root / "payload.sqlite"
        conn = sqlite3.connect(str(sqlite_payload))
        try:
            conn.execute("CREATE TABLE Canvas (CanvasResolution REAL)")
            conn.execute("INSERT INTO Canvas (CanvasResolution) VALUES (?)", (1200,))
            conn.commit()
        finally:
            conn.close()

        sqlite_bytes = sqlite_payload.read_bytes()
        clip_path = self.input_dir / "container.clip"
        clip_bytes = b"CSFCHUNK" + (b"\x00" * 16)
        clip_bytes += b"CHNK" + b"SQLi" + (b"\x00" * 4) + len(sqlite_bytes).to_bytes(4, "big") + sqlite_bytes
        clip_path.write_bytes(clip_bytes)

        self.assertEqual(_read_clip_source_dpi(clip_path), 1200)

    def test_large_file_safeguard_reduces_parallelism(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"a")
        (self.input_dir / "b.clip").write_bytes(b"b")

        active = 0
        max_active = 0
        lock = threading.Lock()

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))
            with lock:
                active -= 1

            class R:
                warnings = []

            return R()

        # The smallest failed input in the 2026-10-09 batch was 199,138,645 bytes;
        # 2 GiB of free memory cannot hold two of its conversions.
        with patch("clip_converter.job_manager._task_input_size_bytes", return_value=199_138_645), patch(
            "clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd
        ), patch("clip_converter.planning.available_memory_bytes", return_value=2 * 1024 ** 3):
            result = run_conversion_sync(self._request(["psd"]))

        self.assertIn(result.summary.status, {"completed", "completed_with_errors"})
        self.assertEqual(max_active, 1)

        events = [
            json.loads(line)
            for line in Path(result.summary.events_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        warning_messages = [
            event.get("payload", {}).get("message", "")
            for event in events
            if event.get("type") == "warning"
        ]
        self.assertTrue(any("Large-file safeguard enabled" in message for message in warning_messages))
        preflight = [event for event in events if event.get("type") == "preflight"]
        self.assertTrue(preflight)
        self.assertTrue(bool(preflight[-1].get("payload", {}).get("large_file_safeguard_enabled")))

    def test_large_file_safeguard_allows_parallelism_that_fits_free_memory(self) -> None:
        runner = ConversionRunner()
        tasks = [object()] * 3
        with patch("clip_converter.job_manager._task_input_size_bytes", return_value=500 * 1024 ** 2):
            with patch("clip_converter.planning.available_memory_bytes", return_value=64 * 1024 ** 3):
                workers, warning, _largest, enabled, mode = runner._effective_worker_count(8, tasks)
            # 48 GiB budget - one 9.4 GB render = 42 GB for 7.3 GB layered conversions.
            self.assertEqual((workers, enabled, mode), (5, True, "parallel"))
            self.assertIn("Workers reduced from 8 to 5", warning)
            with patch("clip_converter.planning.available_memory_bytes", return_value=256 * 1024 ** 3):
                self.assertEqual(runner._effective_worker_count(4, tasks), (4, None, 500 * 1024 ** 2, False, "parallel"))
            with patch("clip_converter.planning.available_memory_bytes", return_value=None):
                workers, warning, _largest, enabled, mode = runner._effective_worker_count(4, tasks)
            self.assertEqual((workers, enabled, mode), (1, True, "serial"))
            self.assertIn("free memory could not be read", warning)

    def test_large_file_safeguard_override_keeps_parallelism(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"a")
        (self.input_dir / "b.clip").write_bytes(b"b")

        request = self._request(["psd"])
        request.allow_large_file_parallelism = True

        active = 0
        max_active = 0
        lock = threading.Lock()

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))
            with lock:
                active -= 1

            class R:
                warnings = []

            return R()

        with patch("clip_converter.job_manager._task_input_size_bytes", return_value=LARGE_CLIP_THRESHOLD_BYTES + 1), patch(
            "clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd
        ):
            result = run_conversion_sync(request)

        self.assertIn(result.summary.status, {"completed", "completed_with_errors"})
        self.assertGreaterEqual(max_active, 2)

        events = [
            json.loads(line)
            for line in Path(result.summary.events_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        warning_messages = [
            event.get("payload", {}).get("message", "")
            for event in events
            if event.get("type") == "warning"
        ]
        self.assertTrue(any("safeguard override active" in message.lower() for message in warning_messages))

    def test_large_file_uses_scaled_timeout(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"x")
        observed_timeout = {"value": None}

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            observed_timeout["value"] = kwargs.get("timeout_seconds")
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))

            class R:
                warnings = []

            return R()

        with patch("clip_converter.job_manager._task_input_size_bytes", return_value=2 * 1024 * 1024 * 1024), patch(
            "clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd
        ):
            run_conversion_sync(self._request(["psd"]))

        self.assertIsNotNone(observed_timeout["value"])
        self.assertGreater(observed_timeout["value"], 3600)

    def test_retries_psb_after_recoverable_psd_failure(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"a")
        attempts = {"count": 0}

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("AssertionError: assert packing_type == (1, 4)")
            output_psd.write_bytes(photoshop_bytes(version=2))

            class R:
                warnings = []
                elapsed_ms = 123
                sqlite_file = str(self.root / "temp.sqlite")
                command = ["python", "clip_to_psd.py"]

            return R()

        request = self._request(["psd"])
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            result = run_conversion_sync(request)

        self.assertEqual(result.summary.failed_files, 0)
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue(any(output.format == "psb" for output in result.results[0].outputs))
        self.assertTrue(any("psd_auto_upgraded_to_psb" in warning for warning in result.results[0].warnings))

    def test_psd_over_photoshop_size_limit_is_written_as_psb(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"data")
        formats = []

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            formats.append(output_psd.suffix)
            output_psd.write_bytes(photoshop_bytes(version=kwargs.get("psd_version", 1)))
            return type("R", (), {"warnings": []})()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd), patch(
                "clip_converter.job_manager.PSD_MAX_FILE_BYTES", 10):
            result = run_conversion_sync(self._request(["psd"]))
        self.assertEqual(formats, [".psd", ".psb"])
        self.assertEqual(result.summary.completed_files, 1)
        self.assertTrue((self.output_dir / "a.psb").exists())
        self.assertFalse((self.output_dir / "a.psd").exists())
        self.assertTrue(any("psd_auto_upgraded_to_psb" in warning for warning in result.results[0].warnings))

    def test_bitmap_empty_fallback_is_never_attempted(self) -> None:
        (self.input_dir / "a.clip").write_bytes(b"a")
        attempts = {"count": 0}

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise RuntimeError("AssertionError: assert packing_type == (1, 4)")
            output_psd.write_bytes(b"psb-fallback")

            class R:
                warnings = []
                elapsed_ms = 77
                sqlite_file = str(self.root / "temp2.sqlite")
                command = ["python", "clip_to_psd.py"]

            return R()

        request = self._request(["psd"])
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            result = run_conversion_sync(request)

        self.assertEqual(result.summary.failed_files, 1)
        self.assertEqual(attempts["count"], 2)
        self.assertFalse((self.output_dir / "a.psb").exists())

    def test_existing_psd_is_kept_and_never_used_for_flattened_exports(self):
        source = self.input_dir / "a.clip"
        source.write_bytes(b"controlled")
        existing = self.output_dir / "a.psd"
        previous = photoshop_bytes() + b"unrelated"
        existing.write_bytes(previous)

        def flatten(psd_path, **kwargs):
            self.assertIsNone(psd_path)
            self.assertEqual(kwargs["source_clip"], source)
            return [FormatResult(format="png", path=str(self.output_dir / "a.png"), status="written")], []

        with patch("clip_converter.job_manager.run_clip_to_psd") as engine, patch(
                "clip_converter.job_manager.export_flattened_formats", side_effect=flatten):
            result = run_conversion_sync(self._request(["psd", "png"]))
        self.assertEqual(result.summary.completed_files, 1)
        engine.assert_not_called()
        self.assertEqual(existing.read_bytes(), previous)
        self.assertEqual(result.results[0].outputs[0].status, "skipped")

    def test_generated_output_records_provenance_and_allows_verified_resume(self):
        source = self.input_dir / "a.clip"
        source.write_bytes(b"controlled")
        def convert(input_clip, output_psd, **kwargs):
            output_psd.write_bytes(photoshop_bytes())
            return type("R", (), {"warnings": []})()
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=convert):
            first = run_conversion_sync(self._request(["psd"]))
        self.assertEqual(first.summary.completed_files, 1)
        with patch("clip_converter.job_manager.run_clip_to_psd") as engine, patch(
                "clip_converter.job_manager.export_flattened_formats", return_value=([], [])):
            resumed = run_conversion_sync(self._request(["png"]))
        engine.assert_not_called()
        self.assertEqual(resumed.summary.failed_files, 0)

    def test_invalid_or_canceled_or_changed_generation_preserves_destination(self):
        for mode in ("invalid", "cancel", "source_changed", "destination_appeared"):
            with self.subTest(mode=mode):
                source = self.input_dir / "a.clip"
                source.write_bytes(b"controlled")
                destination = self.output_dir / "a.psd"
                previous = photoshop_bytes() + b"previous"
                destination.write_bytes(previous)
                request = self._request(["psd"])
                request.overwrite = mode != "destination_appeared"
                if mode == "destination_appeared":
                    destination.unlink()
                def convert(input_clip, output_psd, **kwargs):
                    output_psd.write_bytes(b"8BPS" if mode == "invalid" else photoshop_bytes())
                    if mode == "cancel":
                        kwargs["cancel_event"].set()
                    if mode == "source_changed":
                        source.write_bytes(b"modified")
                    if mode == "destination_appeared":
                        destination.write_bytes(previous)
                    return type("R", (), {"warnings": []})()
                with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=convert):
                    result = run_conversion_sync(request)
                self.assertEqual(destination.read_bytes(), previous)
                self.assertEqual(result.results[0].status, "canceled" if mode == "cancel" else "failed")
                self.assertEqual(list(self.output_dir.glob(".*.tmp.psd")), [])

    def test_psb_recovery_cannot_overwrite_a_protected_alternate_output(self):
        (self.input_dir / "a.clip").write_bytes(b"controlled")
        existing = self.output_dir / "a.psb"
        previous = photoshop_bytes(version=2)
        existing.write_bytes(previous)
        request = self._request(["psd"])
        request.output_actions = {str(self.output_dir / "a.psd"): "replace"}
        # Explicit PSD replacement must not authorize replacement of PSB.
        (self.output_dir / "a.psd").write_bytes(photoshop_bytes())
        def convert(**kwargs):
            raise RuntimeError("size is too large for 32-bit psd")
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=convert) as engine:
            result = run_conversion_sync(request)
        self.assertEqual(existing.read_bytes(), previous)
        self.assertEqual(engine.call_count, 1)
        self.assertEqual(result.summary.failed_files, 1)

    def test_seventeen_file_batch_isolates_one_invalid_intermediate(self):
        for index in range(17):
            (self.input_dir / f"{index:02}.clip").write_bytes(b"controlled")
        called = []
        def convert(input_clip, output_psd, **kwargs):
            called.append(input_clip.name)
            output_psd.write_bytes(b"truncated" if input_clip.stem == "04" else photoshop_bytes())
            return type("R", (), {"warnings": []})()
        request = self._request(["psd"])
        request.workers = 1
        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=convert):
            result = run_conversion_sync(request)
        self.assertEqual(len(called), 17)
        self.assertEqual(len(set(called)), 17)
        self.assertEqual(result.summary.completed_files, 16)
        self.assertEqual(result.summary.failed_files, 1)
        self.assertEqual(len(result.results), 17)
        self.assertFalse((self.output_dir / "04.psd").exists())


if __name__ == "__main__":
    unittest.main()
