"""Generated adjustment PSD component benchmark; no native fidelity claim."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_exports import run, APP


def main():
    from PIL import Image
    from psd_tools import PSDImage
    from psd_tools.api.adjustments import HueSaturation
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Tag
    from psd_tools.psd.adjustments import HueSaturation as AdjustmentData
    from psd_tools.psd.layer_and_mask import ChannelDataList, LayerRecord
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    root = args.destination.resolve() / ("adjustments-" + uuid.uuid4().hex)
    fixtures = root / "fixtures"
    fixtures.mkdir(parents=True, exist_ok=False)
    document = PSDImage.new("RGB", (256, 256))
    PixelLayer.frompil(Image.new("RGB", document.size, (37, 100, 170)), document, name="generated")
    record = LayerRecord(name="generated adjustment")
    record.tagged_blocks.set_data(Tag.HUE_SATURATION, colorization=(0, 0, 0),
        master=(0, -100, 0), items=[[(0, 0, 0, 0), (0, 0, 0)] for _ in range(6)])
    assert isinstance(record.tagged_blocks.get_data(Tag.HUE_SATURATION), AdjustmentData)
    document.append(HueSaturation(document, record, ChannelDataList()))
    source = fixtures / "adjustment.psd"
    document.save(source)
    reopened = PSDImage.open(source)
    assert any(layer.kind == "huesaturation" for layer in reopened.descendants())
    (fixtures / "manifest.json").write_text(json.dumps({"origin": "generated_psd_components_only",
        "fixtures": [{"id": "adjustment", "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}],
        "unverified": ["native_CSP_reference", "genuine_clip_ingestion", "hue_shift_fidelity"]}, indent=2))
    implementation = sorted((APP / "clip_converter").glob("*.py")) + sorted((APP / "scripts").glob("benchmark*.py")) + [Path(__file__)]
    (root / "environment.json").write_text(json.dumps({"python": sys.version.split()[0],
        "platform": sys.platform, "workers": 1, "jpeg_quality": 90, "dpi": 300,
        "packages": {name: importlib.metadata.version(name) for name in ("Pillow", "psd-tools", "numpy", "scipy")},
        "implementation_sha256": hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in implementation)).hexdigest()}, indent=2))
    rows = run(root, ["adjustment"], 5)
    print(root)
    return int(any(row["status"] != "completed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
