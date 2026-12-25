"""One-worker generated-only Phase 2B matrix; no native artwork or live server."""
import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

APP = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(APP), str(APP / "scripts")]
from prototype import activate


def add_fixtures(root):
    from PIL import Image, ImageDraw
    from psd_tools import PSDImage
    from psd_tools.api.layers import Group, PixelLayer
    from psd_tools.api.adjustments import HueSaturation
    from psd_tools.constants import BlendMode, Tag
    from psd_tools.psd.layer_and_mask import ChannelDataList, LayerRecord
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("origin") != "generated_psd_components_only":
        raise ValueError("Preparation requires a generated component corpus")
    for name in ["groups_adjustment", "staged_stress"]:
        if (root / (name + ".psd")).exists():
            raise FileExistsError("Refuse to overwrite an existing fixture")
    for name, size, layers in [("groups_adjustment", 256, 4), ("staged_stress", 1536, 8)]:
        document = PSDImage.new("RGBA", (size, size))
        image = Image.new("RGBA", (size, size), (40, 120, 180, 140))
        ImageDraw.Draw(image).ellipse((0, 0, size, size), fill=(210, 60, 90, 220))
        PixelLayer.frompil(image, document, name="generated backdrop")
        group = Group.new(document, name="generated pass-through")
        group.blend_mode = BlendMode.PASS_THROUGH
        isolated = Group.new(group, name="generated isolated")
        isolated.blend_mode = BlendMode.NORMAL
        for index in range(layers):
            target = isolated if index % 2 else group
            layer = PixelLayer.frompil(image, target, name="generated pixels", left=-size//8, top=size//10)
            layer.opacity = 100 + index * 10
            layer.blend_mode = BlendMode.MULTIPLY if index % 2 else BlendMode.SCREEN
            if index == 1:
                mask = Image.new("L", image.size, 0)
                ImageDraw.Draw(mask).rectangle((0, 0, size//2, size), fill=200)
                layer.create_mask(mask)
            if index == 3:
                layer.clipping = True
        record = LayerRecord(name="generated HSL adjustment")
        record.tagged_blocks.set_data(Tag.HUE_SATURATION, colorization=(0, 0, 0),
            master=(12, -45, 8), items=[[(0, 0, 0, 0), (0, 0, 0)] for _ in range(6)])
        group.append(HueSaturation(document, record, ChannelDataList()))
        source = root / (name + ".psd")
        document.save(source)
        manifest["fixtures"].append({"id": name, "size": [size, size],
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "features": ["groups", "pass_through", "masks", "clipping", "blend", "opacity", "HSL", "out_of_canvas"]})
    manifest_path.write_text(json.dumps(manifest, indent=2))


def worker(args):
    from benchmark_worker import execute, validate_outputs
    from benchmark_phase2a import output_hashes
    root = args.root.resolve()
    target = root / "runs" / args.ident
    target.mkdir(parents=True, exist_ok=False)
    source = root / "fixtures" / (args.case + ".psd")
    rows = []
    with activate(args.variant == "prototype") as state:
        if args.variant == "prototype" and not state["active"]:
            raise RuntimeError("Prototype pin rejected; do not benchmark silent fallback")
        for repeat in range(args.repeats + 1):
            destination = target / str(repeat)
            row = execute(source, destination, args.formats.split(","), args.batch, args.profile, validate=False)
            row["warmup"] = repeat == 0
            rows.append(row)
        # Outside all timing and resource windows; exact hash every repetition.
        validate_outputs(source, destination, rows[-1])
        for repeat, row in enumerate(rows):
            row["output_sha256"], row["raw_output_sha256"] = output_hashes(target / str(repeat) / "outputs")
        assert all(r["output_sha256"] == rows[0]["output_sha256"] for r in rows)
    (target / "result.json").write_text(json.dumps({"activation": state, "runs": rows}, indent=2))


def summarize(root):
    rows = json.loads((root / "index.json").read_text())
    results, signatures, mismatches = [], {}, []
    for cell in rows:
        target = root / "runs" / cell["ident"]
        runs = json.loads((target / "result.json").read_text())["runs"]
        measured = runs[1:]
        times = [r["duration_ns"] / 1e6 for r in measured]
        result = dict(cell, median_ms=statistics.median(times), worst_ms=max(times),
            first_output_median_ms=statistics.median([r["first_output_ns"]/1e6 for r in measured
                if r["first_output_ns"] is not None]) if measured[0]["first_output_ns"] is not None else None,
            baseline_fidelity_status=runs[-1]["status"])
        if cell["profile"]:
            profiles = [json.loads((target / str(i) / "performance.json").read_text()) for i in range(1,len(runs))]
            result["resources"] = {
                "private_peak_bytes": max(p["resources"]["sampled_peak_bytes"]["tree"]["private"] for p in profiles),
                "working_set_peak_bytes": max(p["resources"]["sampled_peak_bytes"]["tree"]["working_set"] for p in profiles),
                "temporary_disk_peak_bytes": max(p["resources"]["temporary_disk_peak_bytes"] for p in profiles),
                "cpu_seconds_median": statistics.median(p["resources"]["observed_deltas"]["cpu_seconds"] for p in profiles),
                "read_bytes_median": statistics.median(p["resources"]["observed_deltas"]["read_bytes"] for p in profiles),
                "write_bytes_median": statistics.median(p["resources"]["observed_deltas"]["write_bytes"] for p in profiles)}
        # Metadata comparison preserves every field except raw container size,
        # whose variation is already constrained by normalized encoded hashes.
        semantic = [{k:v for k,v in out.items() if k != "size_bytes"} for out in runs[-1]["outputs"]]
        key = (cell["case"], cell["formats"], cell["batch"], cell["profile"])
        signature = (runs[0]["output_sha256"], semantic)
        if key in signatures and signatures[key] != signature:
            mismatches.append(cell["ident"])
        signatures[key] = signature
        results.append(result)
    report = {"scope": "generated_PSD_components_only", "cells": results, "mismatches": mismatches,
        "native_fidelity": "unverified", "first_output_plain": "unavailable for flattened-only; do not substitute job completion",
        "resource_limits": "100-250ms samples and 1s disk scans miss brief peaks; deltas exclude sampler endpoints"}
    (root / "summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"cells":len(results),"mismatches":mismatches}))
    if mismatches:
        raise RuntimeError("Output equivalence failed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--ident")
    parser.add_argument("--case")
    parser.add_argument("--variant",choices=["baseline","prototype"])
    parser.add_argument("--formats",default="png,tiff,jpeg,pdf,flat_psd")
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--profile",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve()
    if args.prepare:
        add_fixtures(root/"fixtures")
        return
    if args.worker:
        worker(args)
        return
    index=[]
    jobs=[(case,"png,tiff,jpeg,pdf,flat_psd",1) for case in
        ["small_flat","large_flat","large_layered","transparency","masks_clipping","blend_opacity","profile_dpi","groups_adjustment","staged_stress"]]
    jobs += [("medium_flat","psd",1),("medium_flat","psb",1),("small_flat","png,tiff,jpeg,pdf,flat_psd",17)]
    for case,formats,batch in jobs:
        for profile in [True,False]:
            for variant in (["prototype","baseline"] if len(index)%8 else ["baseline","prototype"]):
                if (root/"STOP").exists():
                    raise RuntimeError("Stopped between owned workers")
                ident=f"{case}-{formats.replace(',', '_')}-{batch}-{int(profile)}-{variant}"
                repeats=3 if case=="staged_stress" else 5
                row=dict(ident=ident,case=case,formats=formats,batch=batch,profile=profile,variant=variant,repeats=repeats)
                if not (root/"runs"/ident/"result.json").exists():
                    command=[sys.executable,str(Path(__file__).resolve()),str(root),"--worker","--ident",ident,
                        "--case",case,"--formats",formats,"--batch",str(batch),"--variant",variant,"--repeats",str(repeats)]
                    if profile: command.append("--profile")
                    process=subprocess.run(command,capture_output=True,text=True,timeout=1800,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    if process.returncode:
                        (root/"failure.json").write_text(json.dumps(dict(row,error=process.stderr[-4000:]),indent=2))
                        raise RuntimeError("Worker failed; inspect failure.json")
                index.append(row)
                (root/"index.json").write_text(json.dumps(index,indent=2))
                print(ident,flush=True)
    summarize(root)


if __name__=="__main__":
    main()
