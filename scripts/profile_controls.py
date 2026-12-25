"""Controlled runner safeguards. Source is a stub; no .clip-ingestion claim."""
import argparse
import json
import shutil
from pathlib import Path
import sys
import tempfile
import threading
import time
import uuid

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from clip_converter import performance as perf
from clip_converter import flatten_outputs
from clip_converter.job_manager import ConversionRunner
from clip_converter.models import ConversionRequest


def main():
    from PIL import Image
    from psd_tools import PSDImage
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    root = args.destination.resolve() / ("controls-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in ("healthy_skip", "invalid_regenerate", "explicit_skip", "explicit_replace", "failure", "cancel_lock_wait", "batch_17"):
        for repetition in range(6):
            target = root / case / str(repetition)
            target.mkdir(parents=True)
            source = target / "generated.clip"
            source.write_bytes(b"controlled stub; not a native Clip Studio document")
            outputs = target / "outputs"
            outputs.mkdir()
            PSDImage.frompil(Image.new("RGB", (16, 16), (37, 100, 170))).save(outputs / "generated.psd")
            png = outputs / "generated.png"
            if case in {"healthy_skip", "explicit_replace"}:
                Image.new("RGB", (16, 16), (0, 0, 0)).save(png)
            elif case in {"invalid_regenerate", "explicit_skip"}:
                png.write_bytes(b"controlled invalid PNG")
            actions = {str(png): "skip"} if case == "explicit_skip" else (
                {str(png): "replace"} if case == "explicit_replace" else {})
            if case == "batch_17":
                for index in range(1, 17):
                    shutil.copyfile(source, target / ("generated_" + str(index) + ".clip"))
                    shutil.copyfile(outputs / "generated.psd", outputs / ("generated_" + str(index) + ".psd"))
            request = ConversionRequest(str(target if case == "batch_17" else source), str(outputs),
                ["png", "tiff", "jpeg", "pdf", "flat_psd"] if case == "batch_17" else ["png"], workers=1,
                output_actions=actions, log_dir=str(target / "application_logs"))
            vendor = target / "generated_vendor.py"
            vendor.write_text('def extract_csp():\n    raise RuntimeError("controlled_failure")\nextract_csp()\n', encoding="utf-8")
            if case == "failure":
                (outputs / "generated.psd").unlink()
            event, done = threading.Event(), threading.Event()
            scratch = target / "temporary"
            scratch.mkdir()
            previous_temp = tempfile.tempdir
            tempfile.tempdir = str(scratch)
            cancel_thread = None
            if case == "cancel_lock_wait":
                flatten_outputs._FLATTEN_EXPORT_LOCK.acquire()
                def cancel_at_lock():
                    deadline = time.monotonic() + 10
                    while not done.wait(0.005):
                        with perf._event_lock:
                            recorder = perf._events.get(id(event))
                        if (recorder and recorder.sample_stage == "flatten_lock_wait") or time.monotonic() > deadline:
                            perf.cancellation(event, "request", requested=True)
                            event.set()
                            return
                cancel_thread = threading.Thread(target=cancel_at_lock, daemon=True)
                cancel_thread.start()
            try:
                result = ConversionRunner(vendor_script=vendor, profile_dir=target / "profile",
                    profile_temp_roots=[scratch, outputs]).run(request, cancel_event=event)
            finally:
                tempfile.tempdir = previous_temp
                done.set()
                if cancel_thread:
                    cancel_thread.join(timeout=2)
                    flatten_outputs._FLATTEN_EXPORT_LOCK.release()
            report = json.loads(next((target / "profile").rglob("performance.json")).read_text())
            expected_status = {"healthy_skip": "skipped", "explicit_skip": "skipped", "failure": "failed",
                "cancel_lock_wait": "canceled"}.get(case, "completed")
            actual = result.results[0].status
            verified = actual == expected_status
            if case == "batch_17":
                verified &= len(result.results) == 17 and all(row.status == "completed" for row in result.results)
                verified &= len(list(outputs.glob("*.png"))) == 17 and len(list(outputs.glob("*.pdf"))) == 17
                verified &= report["stages"].get("layer_compositing", {}).get("calls") == 17
            if case == "explicit_skip":
                verified &= png.read_bytes() == b"controlled invalid PNG"
            elif case in {"invalid_regenerate", "explicit_replace"}:
                with Image.open(png) as image:
                    verified &= image.size == (16, 16) and image.convert("RGBA").getpixel((0, 0)) == (37, 100, 170, 255)
            elif case == "cancel_lock_wait":
                verified &= not png.exists() and "layer_compositing" not in report["stages"]
            rows.append({"scenario": case, "repetition": repetition, "warmup": repetition == 0,
                "scope": "runner_with_generated_reused_PSD_or_controlled_failure_stub",
                "expected_file_status": expected_status, "file_status": actual,
                "file_count": len(result.results),
                "verified": bool(verified), "performance": report})
            (root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(root)
    return int(not all(row["verified"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
