"""Full pipeline gate for manifest-approved, generated native .clip fixtures.

No fixture discovery outside the supplied controlled directory. This command
does not create native fixtures, bypass CSP licensing, or accept artwork paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import threading
import uuid

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from clip_converter.job_manager import ConversionRunner
from clip_converter.models import ConversionRequest, SUPPORTED_FORMATS


def controlled_sources(directory):
    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("origin") != "generated_in_clip_studio" or manifest.get("production_artwork") is not False:
        raise ValueError("A generated native fixture manifest is required")
    sources = []
    for item in manifest["fixtures"]:
        filename = item["file"]
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".clip":
            raise ValueError("Fixture filenames must be local .clip basenames")
        path = directory / filename
        if path.is_symlink() or path.resolve().parent != directory:
            raise ValueError("Fixture links are forbidden")
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        if checksum != item["sha256"]:
            raise ValueError("Fixture hash mismatch")
        sources.append(path)
    if not sources:
        raise ValueError("No generated native fixtures")
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch", type=int, choices=(1, 17), default=1)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three measured repetitions required")
    sources = controlled_sources(args.fixtures)
    root = args.destination.resolve() / ("native-benchmark-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    flattened = ["flat_psd", "png", "tiff", "jpeg", "pdf"]
    combinations = [[fmt] for fmt in sorted(SUPPORTED_FORMATS)] + [flattened, ["psd"] + flattened, ["psb"] + flattened]
    rows = []
    for fixture_index, source in enumerate(sources):
        for formats in combinations:
            for repetition in range(args.repeats + 1):
                target = root / uuid.uuid4().hex
                inputs = target / "inputs"
                inputs.mkdir(parents=True)
                for index in range(args.batch):
                    shutil.copyfile(source, inputs / ("generated_" + str(index) + ".clip"))
                scratch = target / "temporary"
                scratch.mkdir()
                request = ConversionRequest(str(inputs), str(target / "outputs"), formats, workers=1,
                    log_dir=str(target / "application_logs"))
                previous_temp = tempfile.tempdir
                tempfile.tempdir = str(scratch)
                try:
                    result = ConversionRunner(profile_dir=target / "profiles",
                        profile_temp_roots=[scratch, target / "outputs"]).run(request, cancel_event=threading.Event())
                finally:
                    tempfile.tempdir = previous_temp
                report_path = next((target / "profiles").rglob("performance.json"))
                report = json.loads(report_path.read_text(encoding="utf-8"))
                rows.append({"fixture_index": fixture_index, "formats": formats,
                    "repetition": repetition, "warmup": repetition == 0,
                    "status": result.summary.status, "duration_ns": report["wall_ns"],
                    "first_output_ns": report["first_output_ns"], "performance": report,
                    "native_fidelity_verified": False})
                # Application logs retain their existing schema and may contain
                # controlled paths; portable diagnostic results below do not.
                (root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(root)


if __name__ == "__main__":
    main()
