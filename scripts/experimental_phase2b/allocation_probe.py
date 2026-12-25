"""Opt-in generated-fixture diagnostics; never imported by the exporter.

Named ndarray snapshots are lower bounds: C-level expression temporaries and
arrays hidden in containers are not comprehensively observed. Line tracing and
tracemalloc distort timing; do not use these runs for performance acceptance.
Only shapes/dtypes/byte counts and code locations are recorded, never pixels.
"""
import sys
import time
import tracemalloc
import weakref
from pathlib import Path

import numpy as np


class AllocationProbe:
    def __init__(self, directory, limit=4096):
        self.directory = Path(directory).resolve()
        self.limit = limit
        self.rows = []
        self.live = {}
        self.peaks = {}
        self.events = 0
        self.dropped = 0

    def included(self, filename):
        return self.directory in Path(filename).parents or filename == "<phase2b-owned-division-clip>"

    def trace(self, frame, event, arg):
        filename = Path(frame.f_code.co_filename)
        if not self.included(frame.f_code.co_filename):
            return None
        if event not in {"line", "return"}:
            return self.trace
        self.events += 1
        arrays = {}
        current = frame
        while current is not None:
            if self.included(current.f_code.co_filename):
                for name, value in list(current.f_locals.items()):
                    candidates = [(name, value)]
                    if name == "self" and type(value).__name__ == "Compositor":
                        candidates = list(vars(value).items())
                    for label, array in candidates:
                        if not isinstance(array, np.ndarray):
                            continue
                        owner = array
                        while isinstance(owner.base, np.ndarray):
                            owner = owner.base
                        key = id(owner)
                        arrays[key] = owner.nbytes
                        previous = self.live.get(key)
                        if previous is not None and previous[0]() is owner:
                            continue
                        if len(self.rows) >= self.limit:
                            self.dropped += 1
                            continue
                        row = {"shape": list(owner.shape), "dtype": str(owner.dtype),
                            "bytes": owner.nbytes, "owns_data": bool(owner.flags.owndata),
                            "first_event": self.events, "last_event": None,
                            "location": filename.name + ":" + str(frame.f_lineno),
                            "function": frame.f_code.co_name, "binding": label,
                            "first_ns": time.perf_counter_ns() - self.started}
                        self.rows.append(row)
                        def released(ref, row=row, key=key):
                            row["last_event"] = self.events
                            row["last_ns"] = time.perf_counter_ns() - self.started
                            if self.live.get(key, (None,))[0] is ref:
                                self.live.pop(key, None)
                        self.live[key] = (weakref.ref(owner, released), row)
            current = current.f_back
        label = frame.f_code.co_name
        size = sum(arrays.values())
        if size > self.peaks.get(label, {}).get("named_live_bytes", -1):
            self.peaks[label] = {"named_live_bytes": size, "unique_buffers": len(arrays),
                "line": frame.f_lineno, "largest_buffer_bytes": max(arrays.values(), default=0)}
        return self.trace

    def __enter__(self):
        if sys.gettrace() is not None or tracemalloc.is_tracing():
            raise RuntimeError("Refuse to replace existing tracing")
        self.started = time.perf_counter_ns()
        tracemalloc.start(1)
        sys.settrace(self.trace)
        return self

    def __exit__(self, *args):
        sys.settrace(None)
        self.python_current, self.python_peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
        self.top = [{"location": str(s.traceback[0]), "bytes": s.size, "count": s.count}
            for s in snapshot.statistics("lineno")[:20]]
        tracemalloc.stop()

    def result(self):
        return {"events": self.events, "tracked_buffers": len(self.rows),
            "dropped_observations": self.dropped, "bounded_limit": self.limit,
            "named_live_peaks": self.peaks, "buffers": self.rows,
            "tracemalloc_current_bytes": self.python_current, "tracemalloc_peak_bytes": self.python_peak,
            "remaining_allocations_top20": self.top,
            "limitations": ["named arrays only; expression temporaries can escape observation",
                "root ndarray deduplication does not prove exclusive ownership",
                "tracing/frame-local synchronization may extend lifetimes and slows execution",
                "tracemalloc includes observable NumPy allocations but not every native allocator",
                "last_event null means not observed released before measurement ended"]}
