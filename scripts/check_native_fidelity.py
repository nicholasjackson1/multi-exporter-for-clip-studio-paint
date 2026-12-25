"""Compare the renderer with Clip Studio's own exports; run after any renderer change.

Pairs each .clip with a native Clip Studio export (.png/.jpg/.jpeg/.tif) of the same
name, renders six full-resolution crops and reports the mean absolute difference per
channel. Folders come from the git-ignored tests/local_samples.json:

    "native_fidelity": [{"clips": "C:/path/to/clip-folder", "natives": "C:/path/to/export-folder"}]

Usage:
    python scripts/check_native_fidelity.py [--save-baseline FILE] [--baseline FILE] [names...]

With --baseline, exits with status 1 if any file's channel error grows by more than
--tolerance (default 0.15 code values). Native JPEGs add about 0.5 of their own error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter import clip_render as cr  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
CONFIG = APP_DIR / "tests" / "local_samples.json"
NATIVE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
CROP_CENTERS = ((0.1, 0.15), (0.45, 0.45), (0.7, 0.7), (0.25, 0.8), (0.6, 0.25), (0.8, 0.5))


def find_pairs(config_path: Path):
    if not config_path.exists():
        raise SystemExit(f"{config_path} not found; add a \"native_fidelity\" entry (see this script's docstring).")
    entries = json.loads(config_path.read_text(encoding="utf-8")).get("native_fidelity") or []
    if not entries:
        raise SystemExit(f"No \"native_fidelity\" entries in {config_path}.")
    pairs = []
    for entry in entries:
        clips, natives = Path(entry["clips"]), Path(entry["natives"])
        for clip in sorted(clips.glob("*.clip")):
            native = next((natives / (clip.stem + s) for s in NATIVE_SUFFIXES if (natives / (clip.stem + s)).exists()), None)
            if native is not None:
                pairs.append((clip, native))
    return pairs


def measure(clip_path: Path, native_path: Path, size: int = 500):
    with Image.open(native_path) as im:
        native = im.convert("RGB")
    width, height = native.size
    diffs = []
    with cr.ClipFile(clip_path) as clip:
        renderer = cr.Renderer(clip)
        if (renderer.width, renderer.height) != (width, height):
            raise ValueError(f"size mismatch: .clip {renderer.width}x{renderer.height}, native {width}x{height}")
        for fx, fy in CROP_CENTERS:
            w, h = min(size, width), min(size, height)
            x, y = min(int(width * fx), width - w), min(int(height * fy), height - h)
            rgb, alpha = renderer.render_region(x, y, w, h)
            ours = cr.to_uint8(rgb).astype(np.float32)
            a = cr.to_uint8(alpha).astype(np.float32)[..., None] / 255
            ours = ours * a + 255 * (1 - a)  # flattened exports use a white matte
            ref = np.asarray(native.crop((x, y, x + w, y + h)), np.float32)
            diffs.append((ours - ref).reshape(-1, 3))
        warnings = list(renderer.warnings)
    d = np.concatenate(diffs)
    return {"mean_abs": [round(float(v), 2) for v in np.abs(d).mean(0)],
            "signed": [round(float(v), 2) for v in d.mean(0)],
            "native_older_than_clip": native_path.stat().st_mtime < clip_path.stat().st_mtime,
            "warnings": warnings}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="only check these .clip names (stems)")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--baseline", type=Path, help="compare with a saved baseline")
    parser.add_argument("--save-baseline", type=Path, help="write this run's results as a baseline")
    parser.add_argument("--tolerance", type=float, default=0.15)
    args = parser.parse_args(argv)

    pairs = [p for p in find_pairs(args.config) if not args.names or p[0].stem in args.names]
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else {}
    results, regressions = {}, []
    for clip_path, native_path in pairs:
        try:
            r = measure(clip_path, native_path)
        except Exception as exc:  # report and continue with the other files
            print(f"{clip_path.stem:40s} ERROR {exc}")
            regressions.append(clip_path.stem)
            continue
        results[clip_path.stem] = r
        note = "  (native export is older than the .clip)" if r["native_older_than_clip"] else ""
        line = f"{clip_path.stem:40s} mean|d| R/G/B {r['mean_abs']}  signed {r['signed']}{note}"
        old = baseline.get(clip_path.stem)
        if old:
            delta = np.subtract(r["mean_abs"], old["mean_abs"])
            line += f"  vs baseline {np.round(delta, 2).tolist()}"
            if (delta > args.tolerance).any():
                line += "  REGRESSION"
                regressions.append(clip_path.stem)
        print(line, flush=True)
    if args.save_baseline:
        args.save_baseline.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Baseline written to {args.save_baseline}")
    if regressions:
        print(f"{len(regressions)} file(s) regressed or failed: {', '.join(regressions)}")
        return 1
    print(f"{len(results)} file(s) checked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
