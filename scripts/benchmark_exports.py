"""Disposable component benchmarks; explicitly NOT proof of .clip ingestion.

Run from this directory's virtualenv. Outputs never leave a new run directory.
Native .clip/reference fixtures are a separate required end-to-end gate.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import uuid

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))


def generate(root):
    import struct
    from PIL import Image, ImageCms, ImageDraw, ImageFilter
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import BlendMode, Resource
    from psd_tools.psd.image_resources import ImageResource
    root.mkdir(parents=True, exist_ok=False)
    specs = {"small_flat": (128, 1), "medium_flat": (512, 1), "large_flat": (2048, 1),
        "large_layered": (1024, 12), "many_layers": (256, 64), "compressible": (1024, 1),
        "noise": (512, 1), "transparency": (512, 1), "masks_clipping": (512, 3),
        "blend_opacity": (512, 3), "profile_dpi": (256, 1)}
    manifest = {"origin": "generated_psd_components_only", "seed": 20261009, "fixtures": [],
        "unverified": ["genuine_clip_ingestion", "native_CSP_reference", "adjustment_layers",
            "incident_scale_stress", "independent_renderer_fidelity"]}
    for name, (size, count) in specs.items():
        image = Image.new("RGBA", (size, size), (37, 100, 170, 255))
        draw = ImageDraw.Draw(image)
        draw.rectangle((size // 4, size // 4, size * 3 // 4, size * 3 // 4), fill=(230, 40, 110, 255))
        if name == "noise":
            rng = random.Random(20261009)
            image = Image.frombytes("RGB", image.size, rng.randbytes(size * size * 3)).convert("RGBA")
        elif name == "compressible":
            image = Image.new("RGBA", image.size, (25, 90, 150, 255))
        elif name == "transparency":
            mask = Image.new("L", image.size)
            ImageDraw.Draw(mask).ellipse((size // 4, size // 4, size * 3 // 4, size * 3 // 4), fill=255)
            image.putalpha(mask.filter(ImageFilter.GaussianBlur(12)))
        psd = PSDImage.new("RGBA", image.size)
        for index in range(count):
            layer = PixelLayer.frompil(image, psd, name="generated")
            if name == "masks_clipping" and index == 0:
                mask = Image.new("L", image.size)
                ImageDraw.Draw(mask).rectangle((0, 0, size // 2, size), fill=255)
                layer.create_mask(mask)
            if name == "masks_clipping" and index == 1:
                layer.clipping = True
            if name == "blend_opacity" and index:
                layer.blend_mode = BlendMode.MULTIPLY if index == 1 else BlendMode.SCREEN
                layer.opacity = 128
        if name == "profile_dpi":
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            psd.image_resources[Resource.ICC_PROFILE] = ImageResource(key=Resource.ICC_PROFILE, data=profile)
            resolution = struct.pack(">IHHIHH", 300 << 16, 1, 1, 300 << 16, 1, 1)
            psd.image_resources[Resource.RESOLUTION_INFO] = ImageResource(key=Resource.RESOLUTION_INFO, data=resolution)
        path = root / (name + ".psd")
        psd.save(path)
        manifest["fixtures"].append({"id": name, "size": [size, size], "layers": count,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "truncated.psd").write_bytes(b"8BPS\0\1")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run(root, cases, repeats, instrumented=True, batch=1, overhead=False, only=None):
    from clip_converter.models import SUPPORTED_FORMATS
    rows = []
    combinations = [[fmt] for fmt in sorted(SUPPORTED_FORMATS)] + [
        ["flat_psd", "png", "tiff", "jpeg", "pdf"],
        ["psd", "png", "tiff", "jpeg", "pdf", "flat_psd"],
        ["psb", "png", "tiff", "jpeg", "pdf", "flat_psd"]]
    if only:
        combinations = [formats for formats in combinations if
            (formats[0] if len(formats) == 1 else formats[0] + "_flattened" if formats[0] in {"psd", "psb"} else "flattened") in only]
    for case in cases:
        if (root / "STOP").is_file():
            break
        for formats in combinations:
            if (root / "STOP").is_file():
                break
            target = root / "runs" / uuid.uuid4().hex
            command = [sys.executable, str(Path(__file__).with_name("benchmark_worker.py")),
                str(root / "fixtures" / (case + ".psd")), str(target), ",".join(formats),
                str(batch), "1" if instrumented else "0", str(repeats + 1), "1" if overhead else "0"]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=1800,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result_path = target / "result.json"
            if completed.returncode or not result_path.exists():
                new_rows = [{"status": "failed", "reason": "worker_failed", "returncode": completed.returncode}]
            else:
                new_rows = json.loads(result_path.read_text(encoding="utf-8"))["runs"]
            for row in new_rows:
                row.update({"fixture": case, "formats": formats, "batch_size": batch,
                    "cache_state": "first_run_library_cold_then_process_warm_OS_cache_uncontrolled"})
                rows.append(row)
            (root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = []
    for case in cases:
        for formats in combinations:
            for mode in ([False, True] if overhead else [instrumented]):
                selected = [r for r in rows if r["fixture"] == case and r["formats"] == formats and
                    not r.get("warmup", False) and r.get("instrumented") == mode]
                values = [r["duration_ns"] / 1e6 for r in selected if "duration_ns" in r]
                summary.append({"fixture": case, "formats": formats, "instrumented": mode,
                    "measured_runs": len(values), "review_or_failed_runs": sum(r["status"] != "completed" for r in selected),
                    "median_ms": statistics.median(values) if values else None,
                    "worst_ms": max(values) if values else None})
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--cases", default="small_flat,transparency,masks_clipping,blend_opacity,profile_dpi")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch", type=int, choices=(1, 17), default=1)
    parser.add_argument("--uninstrumented", action="store_true")
    parser.add_argument("--overhead", action="store_true", help="Alternate instrumented/uninstrumented runs")
    parser.add_argument("--only", nargs="+", choices=("psd", "psb", "flat_psd", "png", "tiff", "jpeg", "pdf", "flattened", "psd_flattened", "psb_flattened"))
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("At least three measured repetitions required")
    root = args.destination.resolve() / ("benchmark-" + uuid.uuid4().hex)
    root.mkdir(parents=True, exist_ok=False)
    manifest = generate(root / "fixtures")
    cases = args.cases.split(",")
    if not set(cases) <= {row["id"] for row in manifest["fixtures"]}:
        parser.error("Unknown generated fixture")
    environment = {name: importlib.metadata.version(name) for name in ("Pillow", "psd-tools", "numpy", "scipy")}
    implementation = sorted((APP / "clip_converter").glob("*.py")) + sorted((APP / "scripts").glob("benchmark*.py"))
    implementation_hash = hashlib.sha256(b"".join(path.name.encode() + path.read_bytes() for path in implementation)).hexdigest()
    (root / "environment.json").write_text(json.dumps({"packages": environment,
        "python": sys.version.split()[0], "platform": sys.platform, "workers": 1,
        "implementation_sha256": implementation_hash,
        "settings": {"jpeg_quality": 90, "dpi": 300, "force_composite": True, "ignore_preview": True},
        "scope": "PSD component benchmark; not full Clip Studio export"}, indent=2), encoding="utf-8")
    rows = run(root, cases, args.repeats, not args.uninstrumented, args.batch, args.overhead, args.only)
    print(root)
    return int((root / "STOP").is_file() or any(row["status"] != "completed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
