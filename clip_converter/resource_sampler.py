"""External Windows sampler: fixed-size aggregates only, no paths in output.

Configuration arrives on stdin, not a saved config/command line. The sampler
excludes itself and its descendants. No process is terminated by this module.
"""
import ctypes as C
from ctypes import wintypes as W
import json
import itertools
import os
from pathlib import Path
import sys
import threading
import time


def windows_snapshot():
    kernel = C.WinDLL("kernel32", use_last_error=True)
    psapi = C.WinDLL("psapi", use_last_error=True)
    class Entry(C.Structure):
        _fields_ = [("size", W.DWORD), ("usage", W.DWORD), ("pid", W.DWORD),
            ("heap", C.c_size_t), ("module", W.DWORD), ("threads", W.DWORD),
            ("parent", W.DWORD), ("priority", W.LONG), ("flags", W.DWORD), ("exe", W.WCHAR * 260)]
    class Memory(C.Structure):
        _fields_ = [("size", W.DWORD), ("faults", W.DWORD)] + [
            (name, C.c_size_t) for name in ("peak_ws", "ws", "peak_pool_paged", "pool_paged",
                "peak_pool_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile", "private")]
    class IO(C.Structure):
        _fields_ = [(name, C.c_ulonglong) for name in ("read_ops", "write_ops", "other_ops", "read", "write", "other")]
    kernel.CreateToolhelp32Snapshot.argtypes = [W.DWORD, W.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = W.HANDLE
    kernel.Process32FirstW.argtypes = [W.HANDLE, C.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [W.HANDLE, C.POINTER(Entry)]
    kernel.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
    kernel.OpenProcess.restype = W.HANDLE
    kernel.CloseHandle.argtypes = [W.HANDLE]
    kernel.GetProcessTimes.argtypes = [W.HANDLE] + [C.POINTER(W.FILETIME)] * 4
    kernel.GetProcessIoCounters.argtypes = [W.HANDLE, C.POINTER(IO)]
    psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, C.POINTER(Memory), W.DWORD]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == W.HANDLE(-1).value:
        raise OSError("snapshot unavailable")
    entry = Entry()
    entry.size = C.sizeof(entry)
    parents = {}
    try:
        valid = kernel.Process32FirstW(snapshot, C.byref(entry))
        while valid:
            parents[int(entry.pid)] = int(entry.parent)
            valid = kernel.Process32NextW(snapshot, C.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)

    def metrics(pid):
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            return None
        try:
            memory, io = Memory(), IO()
            memory.size = C.sizeof(memory)
            times = [W.FILETIME() for _ in range(4)]
            if not psapi.GetProcessMemoryInfo(handle, C.byref(memory), memory.size):
                return None
            if not kernel.GetProcessTimes(handle, *(C.byref(t) for t in times)):
                return None
            io_ok = kernel.GetProcessIoCounters(handle, C.byref(io))
            integers = [(int(t.dwHighDateTime) << 32) | int(t.dwLowDateTime) for t in times]
            return {"identity": (pid, integers[0]), "working_set": int(memory.ws),
                "private": int(memory.private), "faults": int(memory.faults),
                "cpu_seconds": (integers[2] + integers[3]) / 10000000,
                "read_bytes": int(io.read) if io_ok else None,
                "write_bytes": int(io.write) if io_ok else None}
        finally:
            kernel.CloseHandle(handle)
    return parents, metrics


def descendants(parents, root, excluded):
    selected = {root}
    for _ in range(len(parents)):
        extra = {pid for pid, parent in parents.items() if parent in selected and pid != excluded}
        if extra <= selected:
            break
        selected |= extra
    return selected - {excluded}


def disk_bytes(roots, limit=10000, output_roots=()):
    total, entries, truncated = 0, 0, False
    output_roots = {os.path.normcase(os.path.abspath(root)) for root in output_roots}
    for root in roots:
        outputs_only = os.path.normcase(os.path.abspath(root)) in output_roots or (
            not output_roots and os.path.basename(root) == "outputs")
        for directory, folders, files in os.walk(root):
            normalized_directory = os.path.normcase(os.path.abspath(directory))
            directory_is_output = outputs_only or any(normalized_directory == output or
                normalized_directory.startswith(output.rstrip(os.sep) + os.sep) for output in output_roots)
            entries += len(files) + len(folders)
            if entries > limit:
                return total, True
            for name in files:
                # Output-directory probes count only owned atomic temporary files.
                if directory_is_output and not (name.startswith(".") and ".tmp" in name):
                    continue
                try:
                    total += os.stat(os.path.join(directory, name)).st_size
                except OSError:
                    pass
    return total, truncated


def sample(config, stop):
    if os.name != "nt":
        print("ready", flush=True)
        return {"available": False, "reason": "Windows counters unavailable on this platform"}
    interval = min(0.25, max(0.1, float(config.get("interval", 0.2))))
    peaks = {kind: {"working_set": 0, "private": 0} for kind in ("main", "children", "tree")}
    totals = {"cpu_seconds": 0.0, "read_bytes": 0, "write_bytes": 0, "faults": 0}
    previous = {}
    samples = errors = 0
    disk_peak = 0
    disk_truncated = False
    next_disk = 0
    max_cpu = 0.0
    last_sample = time.monotonic()
    started = last_sample
    ready = False
    stage_peaks = {}
    while True:
        now = time.monotonic()
        try:
            parents, read = windows_snapshot()
            pids = descendants(parents, config["pid"], config.get("sampler_pid", os.getpid()))
            if len(pids) > 128:
                errors += 1
                pids = set(sorted(pids)[:128])
            groups = {kind: {"working_set": 0, "private": 0} for kind in peaks}
            cpu_delta = 0.0
            identities = set()
            metrics_by_pid = {}
            for pid in pids:
                row = read(pid)
                if row is None:
                    errors += 1
                    continue
                identity = row["identity"]
                metrics_by_pid[pid] = row
                identities.add(identity)
                old = previous.get(identity)
                for metric in totals:
                    if old is not None and row[metric] is not None and old[metric] is not None:
                        delta = max(0, row[metric] - old[metric])
                        totals[metric] += delta
                        if metric == "cpu_seconds":
                            cpu_delta += delta
                previous[identity] = row
                kind = "main" if pid == config["pid"] else "children"
                for metric in groups[kind]:
                    groups[kind][metric] += row[metric]
                    groups["tree"][metric] += row[metric]
            previous = {key: value for key, value in previous.items() if key in identities}
            for kind in peaks:
                for metric in peaks[kind]:
                    peaks[kind][metric] = max(peaks[kind][metric], groups[kind][metric])
            if config.get("state_dir"):
                for state_file in itertools.islice(Path(config["state_dir"]).glob("state-*.json"), 128):
                    try:
                        state = json.loads(state_file.read_text(encoding="utf-8"))
                        label = state.get("stage")
                        row = metrics_by_pid.get(state.get("pid"))
                        if row and label and label.replace("_", "").isalnum() and (label in stage_peaks or len(stage_peaks) < 128):
                            peak = stage_peaks.setdefault(label, {"working_set": 0, "private": 0, "samples": 0})
                            peak["samples"] += 1
                            for metric in ("working_set", "private"):
                                peak[metric] = max(peak[metric], row[metric])
                    except (OSError, ValueError):
                        pass
            max_cpu = max(max_cpu, 100 * cpu_delta / max(0.001, now - last_sample))
            samples += 1
        except (OSError, ValueError):
            errors += 1
        if now >= next_disk or stop.is_set():
            size, truncated = disk_bytes(config.get("temp_roots", []), output_roots=config.get("output_roots", []))
            disk_peak = max(disk_peak, size)
            disk_truncated |= truncated
            next_disk = now + 1.0
        last_sample = now
        if not ready:
            print("ready", flush=True)
            ready = True
        if stop.is_set():
            break
        stop.wait(interval)
    return {"available": samples > 0, "samples": samples, "sample_errors": errors,
        "interval_seconds": interval, "sampled_peak_bytes": peaks, "observed_deltas": totals,
        "max_cpu_percent_one_core_basis": max_cpu, "elapsed_seconds": time.monotonic() - started,
        "temporary_disk_peak_bytes": disk_peak, "disk_scan_truncated": disk_truncated,
        "stage_process_sampled_peak_bytes": stage_peaks,
        "limitations": ["short-lived children and brief peaks may be missed",
            "I/O and CPU deltas exclude work before first observation and after last observation",
            "page faults include soft faults; hard paging I/O unavailable",
            "working-set sums may double-count shared pages; disk scanned at 1 second intervals"]}


def main():
    config = json.loads(sys.stdin.readline())
    stop = threading.Event()
    def receive():
        sys.stdin.readline()
        stop.set()
    threading.Thread(target=receive, daemon=True).start()
    print(json.dumps(sample(config, stop)))


if __name__ == "__main__":
    main()
