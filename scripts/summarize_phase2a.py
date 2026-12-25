"""Aggregate controlled Phase 2A comparisons and check before/after equivalence."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys


def median(values):
    return statistics.median(values) if values else None


def main():
    root = Path(sys.argv[1]).resolve()
    index = json.loads((root / "comparison-index.json").read_text())
    rows, mismatches, reviews = [], [], []
    groups = {}
    for item in index:
        target = root / "comparisons" / item["id"]
        result_file = target / "result-normalized.json"
        runs = json.loads((result_file if result_file.exists() else target / "result.json").read_text())["runs"]
        measured = [r for r in runs if not r["warmup"]]
        assert len(measured) == 5, item["id"]
        profiles = [json.loads((target / (f"performance-{i}.json" if item["formats"] == ["skip"] else
            f"{i}-profile/performance.json")).read_text()) for i in range(1, 6)]
        durations = [r["duration_ns"] / 1e6 for r in measured]
        resources = [p["resources"] for p in profiles]
        row = dict(item, median_ms=median(durations), worst_ms=max(durations),
            first_output_median_ms=median([p["first_output_ns"] / 1e6 for p in profiles if p["first_output_ns"] is not None]),
            private_peak_bytes=max(r["sampled_peak_bytes"]["tree"]["private"] for r in resources),
            working_set_peak_bytes=max(r["sampled_peak_bytes"]["tree"]["working_set"] for r in resources),
            temporary_disk_peak_bytes=max(r["temporary_disk_peak_bytes"] for r in resources),
            stages={name: {"median_ms": median([p["stages"].get(name, {}).get("inclusive_ns", 0) / 1e6 for p in profiles]),
                "calls": [p["stages"].get(name, {}).get("calls", 0) for p in profiles]}
                for name in sorted(set().union(*(p["stages"] for p in profiles)))})
        for run in runs:
            if run.get("status", "completed") != "completed":
                reviews.append({"id": item["id"], "status": run["status"]})
        rows.append(row)
        groups.setdefault((item["case"], item["batch"], tuple(item["formats"])), {})[item["variant"]] = runs
    for key, variants in groups.items():
        if len(variants) < 2 or key[2] == ("skip",):
            continue
        reference = next(iter(variants.values()))[-1]
        for name, runs in variants.items():
            for run in runs:
                if run["output_sha256"] != reference["output_sha256"]:
                    mismatches.append({"case": key[0], "batch": key[1], "formats": key[2], "variant": name})
            # ICC creation time can change its compressed PNG chunk length.
            # Encoded equivalence above already checks every other byte; keep
            # raw sizes in evidence but compare semantic metadata without size.
            comparable = lambda outputs: [{k: v for k, v in row.items() if k != "size_bytes"} for row in outputs]
            if comparable(runs[-1]["outputs"]) != comparable(reference["outputs"]):
                mismatches.append({"case": key[0], "formats": key[2], "variant": name, "metadata_or_pixels": True})
    app = Path(__file__).resolve().parents[1]
    variants = {"baseline": root / "baseline", "early": root / "early-skip", "final": app}
    fingerprints = {name: hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in
        sorted((path / "clip_converter").glob("*.py")))).hexdigest() for name, path in variants.items()}
    fingerprint_file = root / "implementation-fingerprints.json"
    if fingerprint_file.exists():
        fingerprints = json.loads(fingerprint_file.read_text())
    else:
        fingerprint_file.write_text(json.dumps(fingerprints, indent=2))
    result = {"scope": "generated_PSD_components_not_native_clip", "warm_repetitions": 5,
        "fixture_manifest": json.loads((root / "fixtures/manifest.json").read_text()),
        "implementation_sha256": fingerprints,
        "packages": {name: importlib.metadata.version(name) for name in ("Pillow", "psd-tools", "numpy", "scipy")},
        "settings": {"workers": 1, "jpeg_quality": 90, "dpi": 300, "force": True, "ignore_preview": True},
        "comparisons": rows, "equivalence_mismatches": mismatches, "baseline_fidelity_reviews": reviews,
        "limitations": ["sampling may miss brief memory/disk peaks", "no native source conversion or native reference",
            "PDF dates/title and ICC creation time normalized for comparison; raw hashes retained", "OS cache uncontrolled", "diagnostics perturb tiny exports"]}
    (root / "aggregate.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"cells": len(rows), "mismatches": len(mismatches), "review_rows": len(reviews)}))
    return bool(mismatches)


if __name__ == "__main__":
    raise SystemExit(main())
