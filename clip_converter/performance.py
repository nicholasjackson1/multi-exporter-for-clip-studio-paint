"""Opt-in, bounded timing diagnostics. Never attach paths or exception messages.

Inclusive spans overlap; exclusive spans subtract nested spans on the same thread.
Thread totals are not wall time. Child-process reports remain separate.
"""
from __future__ import annotations

import contextvars
import functools
import json
import itertools
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

_current = contextvars.ContextVar("export_performance", default=None)
_stack = contextvars.ContextVar("export_performance_stack", default=())
_events = {}
_event_lock = threading.Lock()
_sampled_stages = {"source_file_read", "sqlite_extraction_write", "sqlite_parsing",
    "layer_channel_generation", "canvas_preview", "intermediate_serialization",
    "intermediate_loading_parsing", "layer_compositing", "adjustment_processing",
    "alpha_matting_and_rgb_conversion", "encoder_png", "encoder_tiff", "encoder_jpeg",
    "encoder_pdf", "encoder_flat_psd", "converter_subprocess", "flatten_lock_wait"}


def current():
    return _current.get()


@contextmanager
def bind(recorder):
    token = _current.set(recorder)
    stack_token = _stack.set(())
    try:
        yield recorder
    finally:
        _stack.reset(stack_token)
        _current.reset(token)


@contextmanager
def stage(name, category="active"):
    recorder = current()
    if recorder is None:
        yield
        return
    frame = [time.perf_counter_ns(), 0]
    parents = _stack.get()
    token = _stack.set(parents + (frame,))
    previous_stage = recorder.sample_stage
    if name in _sampled_stages:
        recorder.publish_stage(name)
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        elapsed = time.perf_counter_ns() - frame[0]
        _stack.reset(token)
        if parents:
            parents[-1][1] += elapsed
        recorder.add(name, category, elapsed, max(0, elapsed - frame[1]), failed)
        if name in _sampled_stages:
            recorder.publish_stage(previous_stage)


def timed(name, category="active"):
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if current() is None:
                return function(*args, **kwargs)
            with stage(name, category):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def call(name, function, *args, **kwargs):
    with stage(name):
        return function(*args, **kwargs)


def cancellation(event, boundary, requested=False):
    if event is None:
        return
    with _event_lock:
        recorder = _events.get(id(event))
    if recorder is not None and (requested or event.is_set()):
        recorder.boundary("cancellation_requested" if requested else boundary)


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stages = {}
        self.boundaries = {}
        self.started = time.perf_counter_ns()
        self.lock = threading.Lock()
        self.resources = None
        self.child_reports = []
        self.child_reports_omitted = 0
        self.first_output_ns = None
        self.sampler = None
        self.sampler_startup_ns = 0
        self.state_path = self.directory / ("state-" + uuid.uuid4().hex + ".json")
        self.state_publication_enabled = len(list(itertools.islice(self.directory.glob("state-*.json"), 128))) < 128
        self.sample_stage = None

    def publish_stage(self, name):
        self.sample_stage = name
        if not self.state_publication_enabled:
            return
        # Coarse stages only: never publish per-scanline/RLE calls to disk.
        try:
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"pid": os.getpid(), "stage": name}), encoding="utf-8")
            os.replace(temporary, self.state_path)
        except OSError:
            pass

    def add(self, name, category, inclusive, exclusive, failed=False):
        # Names are internal constants, never caller paths or artwork metadata.
        if not name.replace("_", "").isalnum() or category not in {"active", "waiting", "cleanup", "container"}:
            raise ValueError("Invalid diagnostic stage")
        with self.lock:
            if name not in self.stages and len(self.stages) >= 128:
                return
            row = self.stages.setdefault(name, {"category": category, "calls": 0,
                "inclusive_ns": 0, "exclusive_ns": 0, "worst_ns": 0, "failed_calls": 0})
            row["calls"] += 1
            row["inclusive_ns"] += inclusive
            row["exclusive_ns"] += exclusive
            row["worst_ns"] = max(row["worst_ns"], inclusive)
            row["failed_calls"] += int(failed)

    def boundary(self, name):
        with self.lock:
            if name not in self.boundaries and len(self.boundaries) >= 32:
                return
            self.boundaries.setdefault(name, time.perf_counter_ns() - self.started)

    def committed(self):
        with self.lock:
            if self.first_output_ns is None:
                self.first_output_ns = time.perf_counter_ns() - self.started

    def child_report(self):
        if len(self.child_reports) >= 128:
            self.child_reports_omitted += 1
            return self.directory / "child-overflow.json"
        path = self.directory / ("child-" + uuid.uuid4().hex + ".json")
        self.child_reports.append(path)
        return path

    def start_resources(self, temp_roots=(), interval=0.2, output_roots=()):
        started = time.perf_counter_ns()
        try:
            self._start_resources(temp_roots, interval, output_roots)
        except (OSError, subprocess.SubprocessError):
            if self.sampler is not None:
                try:
                    self.sampler.kill()
                    self.sampler.communicate(timeout=1)
                except (OSError, subprocess.SubprocessError):
                    pass
            self.sampler = None
            self.resources = {"available": False, "reason": "sampler_startup_failed"}
        finally:
            self.sampler_startup_ns = time.perf_counter_ns() - started

    def _start_resources(self, temp_roots=(), interval=0.2, output_roots=()):
        # The venv's Windows redirector may launch another process. Use the real
        # interpreter for this stdlib-only helper so Popen owns the sampler PID.
        command = [getattr(sys, "_base_executable", sys.executable),
                   str(Path(__file__).with_name("resource_sampler.py"))]
        self.sampler = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.sampler.stdin.write(json.dumps({"pid": os.getpid(), "interval": interval,
            "sampler_pid": self.sampler.pid, "state_dir": str(self.directory),
            "output_roots": [str(p) for p in output_roots],
            "temp_roots": [str(p) for p in temp_roots]}) + "\n")
        self.sampler.stdin.flush()
        # Bounded startup: optional diagnostics must never hang a conversion.
        ready = []
        reader = threading.Thread(target=lambda: ready.append(self.sampler.stdout.readline()), daemon=True)
        reader.start()
        reader.join(timeout=5)
        if reader.is_alive() or not ready or ready[0].strip() != "ready":
            self.sampler.kill()
            reader.join(timeout=1)
            self.sampler.communicate()
            self.sampler = None
            self.resources = {"available": False, "reason": "sampler_startup_failed"}

    def finish(self, destination, cancel_event=None):
        wall_ns = time.perf_counter_ns() - self.started
        if self.sampler:
            try:
                output, _ = self.sampler.communicate("stop\n", timeout=10)
                self.resources = json.loads(output)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.sampler.kill()
                self.sampler.communicate()
                self.resources = {"available": False, "reason": "sampler_failed"}
        if cancel_event is not None:
            with _event_lock:
                _events.pop(id(cancel_event), None)
        children = []
        for path in self.child_reports:
            try:
                children.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                children.append({"available": False, "reason": "child_interrupted_or_report_missing"})
        report = {"schema_version": 1, "wall_ns": wall_ns,
            "sampler_startup_ns": self.sampler_startup_ns,
            "stage_snapshot_available": self.state_publication_enabled,
            "first_output_ns": self.first_output_ns, "stages": self.stages,
            "boundaries_ns": self.boundaries, "resources": self.resources, "children": children,
            "child_reports_omitted": self.child_reports_omitted,
            "notes": ["inclusive spans overlap; exclusive totals are thread time, not wall time",
                      "sampling may miss brief peaks; page faults include soft faults",
                      "encoder time includes nested write time; writes may be buffered",
                      "native encoder writes may bypass the Python write proxy; write timings are partial",
                      "aggregate counters are bounded; no per-pixel or per-layer trace is retained"]}
        try:
            Path(destination).write_text(json.dumps(report, indent=2), encoding="utf-8")
        finally:
            try:
                self.state_path.unlink(missing_ok=True)
            except OSError:
                pass
        return report

    def watch_cancellation(self, event):
        with _event_lock:
            _events[id(event)] = self


class TimedWriter:
    """File proxy used only with profiling enabled; retain filename metadata."""
    def __init__(self, handle):
        self.handle = handle

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def write(self, data):
        with stage("temporary_output_write"):
            return self.handle.write(data)

    def flush(self):
        with stage("temporary_output_write"):
            return self.handle.flush()


def save_image(image, path, **kwargs):
    if current() is None:
        return image.save(str(path), **kwargs)
    with open(path, "wb") as handle:
        result = image.save(TimedWriter(handle), **kwargs)
        with stage("temporary_output_write"):
            handle.flush()
        return result
