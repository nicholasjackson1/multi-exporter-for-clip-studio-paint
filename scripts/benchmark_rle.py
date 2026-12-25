"""Measured vendored RLE microbenchmark; not an end-to-end .clip benchmark."""
import argparse
import ast
import json
from pathlib import Path
import random
import statistics
import sys
import time
import uuid

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from clip_converter import performance as perf
from clip_converter.profile_vendor import Instrument, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    root = args.destination / ("rle-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    source = (APP / "vendor/clip_to_psd/clip_to_psd.py").read_text(encoding="utf-8")
    plain = {"__name__": "benchmark_vendor"}
    exec(compile(source, "vendored_converter", "exec"), plain)
    measured = {"__name__": "benchmark_vendor", "_profile_timed": perf.timed,
        "_profile_call": perf.call, "_profile_write": write}
    exec(compile(ast.fix_missing_locations(Instrument().visit(ast.parse(source))), "vendored_converter", "exec"), measured)
    width, scanlines = 8192, 128
    rng = random.Random(20261009)
    fixtures = {"constant": bytes([73]) * width, "noise": rng.randbytes(width)}
    rows = []
    for name, line in fixtures.items():
        for repetition in range(6):
            for enabled in ([True, False] if repetition % 2 else [False, True]):
                recorder = perf.Recorder(root / "profiles" / uuid.uuid4().hex) if enabled else None
                output = bytearray(width * 2)
                function = measured["rle_compress"] if enabled else plain["rle_compress"]
                if recorder:
                    recorder.start_resources()
                started = time.perf_counter_ns()
                with perf.bind(recorder):
                    for _ in range(scanlines):
                        size = function(line, width, 128, output)
                duration = time.perf_counter_ns() - started
                expected = bytearray(width * 2)
                expected_size = plain["rle_compress"](line, width, 128, expected)
                if size != expected_size or output[:size] != expected[:expected_size]:
                    raise AssertionError("Instrumented RLE changed encoded bytes")
                if recorder:
                    recorder.finish(recorder.directory / "performance.json")
                rows.append({"fixture": name, "repetition": repetition, "warmup": repetition == 0,
                    "instrumented": enabled, "duration_ms": duration / 1e6,
                    "scanlines": scanlines, "width": width, "output_bytes_per_line": size,
                    "encoded_bytes_equal": True})
    summary = []
    for name in fixtures:
        for enabled in (False, True):
            values = [r["duration_ms"] for r in rows if r["fixture"] == name and r["instrumented"] == enabled and not r["warmup"]]
            summary.append({"fixture": name, "instrumented": enabled,
                "median_ms": statistics.median(values), "worst_ms": max(values)})
    (root / "results.json").write_text(json.dumps({"runs": rows, "summary": summary}, indent=2), encoding="utf-8")
    print(root)


if __name__ == "__main__":
    main()
