"""Fresh-process PSD component worker. No public arbitrary-artwork CLI."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clip_converter import performance as perf
from clip_converter.flatten_outputs import export_flattened_formats, _load_flattened_image, _flatten_to_rgb
from clip_converter.output_validation import inspect_output


def pixel_metrics(reference, actual):
    import numpy as np
    from PIL import ImageFilter
    expected = np.asarray(reference.convert("RGBA"), dtype=np.int16)
    observed = np.asarray(actual.convert("RGBA"), dtype=np.int16)
    if expected.shape != observed.shape:
        return {"dimensions_equal": False}
    delta = expected - observed
    mse = float(np.mean(delta.astype(np.float64) ** 2))
    from skimage.metrics import structural_similarity
    ssim = structural_similarity(expected, observed, data_range=255, channel_axis=2)
    edge = np.asarray(reference.convert("L").filter(ImageFilter.FIND_EDGES)) > 32
    return {"dimensions_equal": True, "exact_pixels": bool(np.array_equal(expected, observed)),
        "max_channel_difference": int(np.max(np.abs(delta))), "mean_absolute_difference": float(np.mean(np.abs(delta))),
        "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None,
        "ssim": float(ssim), "edge_mean_absolute_difference": float(np.mean(np.abs(delta)[edge])) if edge.any() else 0,
        "alpha_exact": bool(np.array_equal(expected[:, :, 3], observed[:, :, 3])),
        "rgb_mean_absolute_difference": [float(value) for value in np.mean(np.abs(delta[:, :, :3]), axis=(0, 1))],
        "quadrant_max_channel_difference": [int(np.max(np.abs(part))) for part in
            (delta[:delta.shape[0]//2, :delta.shape[1]//2], delta[:delta.shape[0]//2, delta.shape[1]//2:],
             delta[delta.shape[0]//2:, :delta.shape[1]//2], delta[delta.shape[0]//2:, delta.shape[1]//2:])]}


def set_component_version(document, version):
    """Re-encode version-dependent RLE tables, including masks and merged data.

    This is benchmark fixture conversion, not the app's vendored PSB exporter.
    """
    from psd_tools.constants import ChannelID
    previous = document.version
    if previous == version:
        return
    merged = document._record.image_data.get_data(document._record.header)
    for layer in document.descendants():
        if layer.is_group():
            raise ValueError("Grouped fixture version conversion is not supported")
        for info, channel in zip(layer._record.channel_info, layer._channels):
            width, height = layer.size
            if info.id == ChannelID.USER_LAYER_MASK:
                width, height = layer.mask.data.width, layer.mask.data.height
            elif info.id == ChannelID.REAL_USER_LAYER_MASK:
                width, height = layer.mask.data.real_width, layer.mask.data.real_height
            if width and height and channel.data:
                raw = channel.get_data(width, height, document.depth, previous)
                channel.set_data(raw, width, height, document.depth, version)
                info.length = channel._length
    document._record.header.version = version
    document._record.image_data.set_data(merged, document._record.header)


def pdf_image_properties(data):
    import re
    properties = []
    for block in re.findall(rb"<<(.*?)>>", data, re.S):
        if not re.search(rb"/Subtype\s*/Image\b", block):
            continue
        row = {}
        for key in ("Width", "Height", "BitsPerComponent"):
            match = re.search(rb"/" + key.encode() + rb"\s+(\d+)", block)
            row[key] = int(match[1]) if match else None
        for key in ("ColorSpace", "Filter"):
            match = re.search(rb"/" + key.encode() + rb"\s*(/[A-Za-z0-9]+|\[[^\]]+\])", block)
            row[key] = match[1].decode("ascii") if match else None
        properties.append(row)
    return properties


def execute(source, root, formats, batch, instrumented, validate=True):
    from PIL import Image
    from psd_tools import PSDImage
    manifest = json.loads((source.parent / "manifest.json").read_text(encoding="utf-8"))
    expected = next(item for item in manifest["fixtures"] if item["id"] == source.stem)
    if manifest["origin"] != "generated_psd_components_only" or hashlib.sha256(source.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("Only unchanged generated component fixtures may be benchmarked")
    root.mkdir(parents=True, exist_ok=False)
    scratch = root / "temporary"
    scratch.mkdir()
    lifecycle_started = time.perf_counter_ns()
    recorder = perf.Recorder(root / "profile") if instrumented else None
    if recorder:
        recorder.start_resources([scratch, root / "outputs"], output_roots=[root / "outputs"])
    outputs = root / "outputs"
    outputs.mkdir()
    old_temp = tempfile.tempdir
    tempfile.tempdir = str(scratch)
    started = time.perf_counter_ns()
    if recorder:
        recorder.started = started
    first_output_ns = None
    try:
        with perf.bind(recorder):
            for index in range(batch):
                base = outputs / ("generated_" + str(index))
                for fmt in formats:
                    if fmt in {"psd", "psb"}:
                        with perf.stage("component_layered_load"):
                            document = PSDImage.open(source)
                        # Component serialization only, not the vendored .clip converter.
                        with perf.stage("component_layered_version_conversion"):
                            set_component_version(document, 2 if fmt == "psb" else 1)
                        with perf.stage("component_layered_save"):
                            document.save(base.with_suffix("." + fmt))
                        if recorder:
                            recorder.committed()
                        first_output_ns = first_output_ns or time.perf_counter_ns() - started
                flattened = [fmt for fmt in formats if fmt not in {"psd", "psb"}]
                if flattened:
                    results, _ = export_flattened_formats(source, base, flattened, 90, 300, False, False)
                    if results:
                        first_output_ns = first_output_ns or time.perf_counter_ns() - started
        duration_ns = time.perf_counter_ns() - started
    finally:
        tempfile.tempdir = old_temp
        if recorder:
            recorder.finish(root / "performance.json")
    result = {"status": "completed", "scope": "PSD_components_only", "duration_ns": duration_ns,
        "diagnostics_lifecycle_duration_ns": time.perf_counter_ns() - lifecycle_started,
        "first_output_ns": recorder.first_output_ns if recorder else
            (first_output_ns if any(fmt in {"psd", "psb"} for fmt in formats) else None),
        "fidelity_reference": "same_psd_tools_renderer_not_native"}
    return validate_outputs(source, root, result) if validate else result


def validate_outputs(source, root, result):
    # All repetitions finish before validation, so SSIM allocations cannot
    # contaminate subsequent measured process memory or cache state.
    from PIL import Image
    from psd_tools import PSDImage
    findings = []
    outputs = root / "outputs"
    reference, _, _, _ = _load_flattened_image(source)
    source_document = PSDImage.open(source)
    def structure(document):
        rows = []
        for layer in document.descendants():
            mask = layer.mask.topil() if layer.has_mask() else None
            rows.append({"kind": layer.kind, "visible": layer.visible, "opacity": layer.opacity,
                "blend": layer.blend_mode.value.decode("ascii"), "mask": layer.has_mask(),
                "mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest() if mask is not None else None,
                "mask_size": list(mask.size) if mask is not None else None,
                "clipping": layer.clipping, "bbox": list(layer.bbox)})
        return rows
    expected_structure = structure(source_document)
    layered_reference = source_document.composite(force=True, ignore_preview=True) if any(
        layer.kind == "huesaturation" for layer in source_document.descendants()) else reference
    for path in outputs.iterdir():
        fmt = "flat_psd" if path.stem.endswith("_flat") else path.suffix[1:]
        healthy, _ = inspect_output(path, fmt)
        row = {"format": fmt, "healthy": healthy, "size_bytes": path.stat().st_size}
        if fmt == "pdf":
            data = path.read_bytes()
            import re
            row["media_boxes"] = [match.decode("ascii") for match in re.findall(rb"/MediaBox\s*\[([^\]]+)\]", data)]
            row["jpeg_embedded"] = b"/DCTDecode" in data
            row["image_properties"] = pdf_image_properties(data)
            row["embedded_dimensions_equal"] = bool(row["image_properties"]) and all(
                (item["Width"], item["Height"]) == reference.size for item in row["image_properties"])
            row["independent_rasterization_verified"] = False
            rasterizer = shutil.which("pdftoppm")
            if rasterizer:
                prefix = root / "pdf_reference_check"
                check = subprocess.run([rasterizer, "-r", "300", "-singlefile", "-png", str(path), str(prefix)],
                    capture_output=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if check.returncode == 0:
                    with Image.open(prefix.with_suffix(".png")) as rendered:
                        rendered.load()
                        row["metrics"] = pixel_metrics(_flatten_to_rgb(reference), rendered)
                    row["independent_rasterization_verified"] = True
                    prefix.with_suffix(".png").unlink()
        elif fmt in {"psd", "psb", "flat_psd"}:
            document = PSDImage.open(path)
            from psd_tools.constants import Resource
            from clip_converter.flatten_outputs import _extract_dpi_from_psd_resources
            row["icc_present"] = bool(document.image_resources.get_data(Resource.ICC_PROFILE))
            row["dpi"] = _extract_dpi_from_psd_resources(document)
            row["layer_count"] = len(list(document.descendants()))
            decoded = document.topil() if fmt == "flat_psd" else document.composite(force=True, ignore_preview=True)
            row["metrics"] = pixel_metrics(reference if fmt == "flat_psd" else layered_reference, decoded)
            row["structure"] = structure(document)
            if fmt != "flat_psd":
                row["structure_equal"] = row["structure"] == expected_structure
        else:
            with Image.open(path) as image:
                image.load()
                row["dpi"] = [float(value) for value in image.info["dpi"]] if image.info.get("dpi") else None
                row["icc_present"] = bool(image.info.get("icc_profile"))
                if fmt == "jpeg":
                    from PIL.JpegImagePlugin import get_sampling
                    row["jpeg_subsampling"] = get_sampling(image)
                    row["jpeg_quantization_sha256"] = hashlib.sha256(json.dumps(image.quantization, sort_keys=True).encode()).hexdigest()
                row["metrics"] = pixel_metrics(_flatten_to_rgb(reference) if fmt == "jpeg" else reference, image)
        findings.append(row)
    lossless = [row for row in findings if row["format"] in {"png", "tiff", "flat_psd", "psd", "psb"}]
    result.update({"status": "completed" if all(row["healthy"] for row in findings) and
        all(row["metrics"].get("exact_pixels") for row in lossless) and
        all(row.get("structure_equal", True) and row.get("metrics", {}).get("dimensions_equal", True)
            and row.get("embedded_dimensions_equal", True) for row in findings) else "fidelity_review_required", "outputs": findings})
    return result


if __name__ == "__main__":
    source, root = Path(sys.argv[1]), Path(sys.argv[2])
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    repetitions = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    overhead = len(sys.argv) > 7 and sys.argv[7] == "1"
    targets = []
    for repetition in range(repetitions):
        if (root.parent.parent / "STOP").is_file():
            rows.append({"status": "canceled", "reason": "controlled_benchmark_stop", "repetition": repetition,
                "warmup": repetition == 0, "instrumented": sys.argv[5] == "1"})
            break
        modes = ([True, False] if repetition % 2 else [False, True]) if overhead else [sys.argv[5] == "1"]
        for mode in modes:
            target = root / (str(repetition) + ("-profile" if mode else "-plain"))
            try:
                result = execute(source, target, sys.argv[3].split(","), int(sys.argv[4]), mode, validate=False)
            except Exception as exc:
                # Diagnostic reports intentionally omit exception messages and paths.
                target.mkdir(parents=True, exist_ok=True)
                result = {"status": "failed", "exception_type": type(exc).__name__}
            result.update({"repetition": repetition, "warmup": repetition == 0, "instrumented": mode})
            rows.append(result)
            targets.append(target)
    for target, result in zip(targets, rows):
        if result["status"] == "completed":
            try:
                validate_outputs(source, target, result)
            except Exception as exc:
                result.update({"status": "validation_failed", "exception_type": type(exc).__name__})
        (target / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (root / "result.json").write_text(json.dumps({"runs": rows}, indent=2), encoding="utf-8")
