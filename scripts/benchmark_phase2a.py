"""Compare preserved Phase 1 code with Phase 2A using generated PSDs only.

Run serially; each matrix cell gets a fresh process, warmup and five repetitions.
Native .clip source conversion is deliberately outside this component benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import re
import struct
import zlib

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))


def output_hashes(directory):
    from PIL import Image
    hashes, raw = {}, {}
    for path in directory.iterdir():
        data = path.read_bytes()
        raw[path.name] = hashlib.sha256(data).hexdigest()
        if path.suffix == ".pdf":
            data = re.sub(rb"/(CreationDate|ModDate|Title)\s*\([^)]*\)", rb"/\1 (normalized)", data)
        elif path.suffix in {".png", ".tiff", ".jpeg"}:
            with Image.open(path) as image:
                profile = image.info.get("icc_profile")
            if profile:
                # LittleCMS regenerates an sRGB profile during ICC conversion.
                # Preserve every profile byte except its 12-byte creation time.
                normalized = profile[:24] + bytes(12) + profile[36:]
                if path.suffix == ".png":
                    chunks, offset = [data[:8]], 8
                    while offset < len(data):
                        size = int.from_bytes(data[offset:offset+4], "big")
                        kind = data[offset+4:offset+8]
                        payload = data[offset+8:offset+8+size]
                        if kind == b"iCCP":
                            prefix, compressed = payload.split(b"\0", 1)
                            assert compressed[0] == 0 and zlib.decompress(compressed[1:]) == profile
                            payload = prefix + b"\0\0" + zlib.compress(normalized)
                        chunks.append(struct.pack(">I", len(payload)) + kind + payload +
                            struct.pack(">I", zlib.crc32(kind + payload)))
                        offset += size + 12
                    data = b"".join(chunks)
                else:
                    assert data.count(profile) == 1
                    data = data.replace(profile, normalized, 1)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    return hashes, raw


def skip_worker(source, destination):
    from clip_converter import performance as perf
    from clip_converter.flatten_outputs import export_flattened_formats
    source, destination = Path(source), Path(destination)
    manifest = json.loads((source.parent / "manifest.json").read_text())
    expected = next(row for row in manifest["fixtures"] if row["id"] == source.stem)
    assert manifest["origin"] == "generated_psd_components_only"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected["sha256"]
    destination.mkdir(parents=True, exist_ok=False)
    base = destination / "outputs" / "generated"
    formats = ["png", "tiff", "jpeg", "pdf", "flat_psd"]
    export_flattened_formats(source, base, formats, 90, 300, False, False)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.parent.iterdir()}
    rows = []
    for repeat in range(6):
        recorder = perf.Recorder(destination / ("profile-" + str(repeat)))
        recorder.start_resources(output_roots=[base.parent])
        start = time.perf_counter_ns()
        recorder.started = start
        with perf.bind(recorder):
            results, warnings = export_flattened_formats(source, base, formats, 90, 300, False, False)
        duration = time.perf_counter_ns() - start
        recorder.finish(destination / ("performance-" + str(repeat) + ".json"))
        assert all(r.status == "skipped" for r in results)
        assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.parent.iterdir()}
        rows.append({"duration_ns": duration, "warmup": repeat == 0, "warnings": warnings})
    (destination / "result.json").write_text(json.dumps({"runs": rows}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--skip-worker", nargs=2)
    parser.add_argument("--component-worker", nargs=5)
    parser.add_argument("--final-guard-gate", action="store_true")
    parser.add_argument("--plain-gate", action="store_true")
    args = parser.parse_args()
    if args.skip_worker:
        skip_worker(*args.skip_worker)
        return
    if args.component_worker:
        from benchmark_worker import execute, validate_outputs
        source, target, formats, batch, instrumented = args.component_worker
        source, target = Path(source), Path(target)
        target.mkdir(parents=True, exist_ok=False)
        rows = []
        for repeat in range(6):
            destination = target / (str(repeat) + "-profile")
            result = execute(source, destination, formats.split(","), int(batch), instrumented == "1", validate=False)
            result.update({"warmup": repeat == 0, "repetition": repeat})
            rows.append(result)
        # Full decoded pixels, alpha, structures and metadata once after all timed
        # repetitions; every repetition additionally compares exact encoded bytes.
        validate_outputs(source, destination, rows[-1])
        for repeat, result in enumerate(rows):
            result["output_sha256"], result["raw_output_sha256"] = output_hashes(
                target / (str(repeat) + "-profile") / "outputs")
            (target / (str(repeat) + "-profile") / "result.json").write_text(json.dumps(result, indent=2))
        assert all(r["output_sha256"] == rows[0]["output_sha256"] for r in rows)
        (target / "result.json").write_text(json.dumps({"runs": rows}, indent=2))
        return
    from benchmark_exports import generate
    root = args.root.resolve()
    fixtures = root / "fixtures"
    if not fixtures.exists():
        generate(fixtures)
    baseline = root / "baseline"
    early = root / "early-skip"
    variants = {"baseline": baseline, "early": early, "final": APP}
    # Worker imports its own sibling package. Copy this driver to snapshot scripts
    # so isolated skip tests also import the preserved implementation.
    for path in (baseline, early):
        (path / "scripts" / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    combinations = [[fmt] for fmt in ["psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf"]] + [
        ["flat_psd", "png", "tiff", "jpeg", "pdf"],
        ["psd", "flat_psd", "png", "tiff", "jpeg", "pdf"],
        ["psb", "flat_psd", "png", "tiff", "jpeg", "pdf"]]
    tasks = []
    for case, batch in [("medium_flat", 1), ("transparency", 1), ("profile_dpi", 1),
                        ("masks_clipping", 1), ("small_flat", 17)]:
        for formats in combinations:
            for name in (["baseline", "final"] if len(tasks) % 4 else ["final", "baseline"]):
                tasks.append((case, batch, formats, name, False))
    for case in ("large_flat", "large_layered", "transparency"):
        for name in ("early", "final"):
            tasks.append((case, 1, ["jpeg", "pdf"], name, False))
        for name in ("baseline", "early", "final"):
            tasks.append((case, 1, ["skip"], name, True))
        if case != "transparency":
            for name in ("baseline", "final"):
                tasks.append((case, 1, ["flat_psd", "png", "tiff", "jpeg", "pdf"], name, False))
    index = []
    if args.final_guard_gate:
        tasks = [task for task in tasks if task[0] == "medium_flat" or
            (task[0] == "small_flat" and task[2] == ["flat_psd", "png", "tiff", "jpeg", "pdf"])]
    if args.plain_gate:
        tasks = [("large_flat", 1, ["jpeg", "pdf"], name, False) for name in ("early", "final")] + [
            ("small_flat", 17, ["flat_psd", "png", "tiff", "jpeg", "pdf"], name, False)
            for name in ("baseline", "final")]
    for case, batch, formats, name, skip in tasks:
        if (root / "STOP").exists():
            raise RuntimeError("Stopped safely between workers")
        ident = f"{case}-{batch}-{'_'.join(formats)}-{name}"
        target = root / "comparisons" / ident
        if target.exists():
            # Resume immutable measured outputs after harness-only normalization
            # fixes; retain original results, timings and error index untouched.
            if skip:
                assert (target / "result.json").is_file()
            else:
                runs = [json.loads((target / f"{i}-profile/result.json").read_text()) for i in range(6)]
                for i, result in enumerate(runs):
                    result["output_sha256"], result["raw_output_sha256"] = output_hashes(target / f"{i}-profile/outputs")
                assert all(r["output_sha256"] == runs[0]["output_sha256"] for r in runs)
                (target / "result-normalized.json").write_text(json.dumps({"runs": runs}, indent=2))
            index.append({"id": ident, "case": case, "batch": batch, "formats": formats,
                "variant": name, "returncode": 0, "resumed_measured_outputs": True})
            continue
        code = variants[name]
        worker = code / "scripts" / Path(__file__).name
        source = fixtures / (case + ".psd")
        command = [sys.executable, str(worker)]
        command += [str(root), "--skip-worker", str(source), str(target)] if skip else [
            str(root), "--component-worker", str(source), str(target), ",".join(formats), str(batch),
            "0" if args.plain_gate else "1"]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=1800,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        row = {"id": ident, "case": case, "batch": batch, "formats": formats,
            "variant": name, "returncode": completed.returncode, "instrumented": not args.plain_gate}
        if completed.returncode:
            row["error"] = completed.stderr[-2000:]
        index.append(row)
        (root / "comparison-index.json").write_text(json.dumps(index, indent=2))
        print(ident, completed.returncode, flush=True)
        if completed.returncode:
            raise RuntimeError("Worker failed; inspect comparison-index.json")


if __name__ == "__main__":
    main()
