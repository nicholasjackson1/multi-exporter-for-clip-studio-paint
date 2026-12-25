"""Layered PSD from a .clip: full-resolution merged image and baked adjustment layers."""
from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter import clip_render as cr
from clip_converter import flatten_outputs, provenance
from clip_converter.job_manager import run_conversion_sync
from clip_converter.models import ConversionRequest
from clip_fixtures import L, border_effect, build_clip, gradient_map_info, solid
from photoshop_fixtures import photoshop_bytes

W, H = 300, 200


def hue_saturation_info(hue, saturation, luminosity) -> bytes:
    payload = struct.pack(">iii", hue, saturation, luminosity)
    return struct.pack(">II", 4, len(payload)) + payload


def _paper():
    rng = np.random.default_rng(3)
    paper = np.zeros((H, W, 4), np.uint8)
    paper[..., :3] = rng.integers(0, 256, (H, W, 3))
    paper[..., 3] = 255
    return paper


def _layers():
    blob = np.zeros((H, W, 4), np.uint8)
    blob[40:160, 60:240] = (200, 80, 30, 255)
    mask = np.zeros((H, W), np.uint8)
    mask[:, :150] = 255
    return [
        L("paper", pixels=_paper()),
        L("hsl", filter_info=hue_saturation_info(40, 30, -10), mask=mask, opacity=192),
        L("blob", pixels=blob),
        L("map", filter_info=gradient_map_info([(0, (0, 0, 80), []), (32768, (255, 230, 120), [])]), clip=True),
        L("hidden hsl", filter_info=hue_saturation_info(90, 0, 0), visible=False),
    ]


def _preview(pixels) -> bytes:
    data = io.BytesIO()
    Image.fromarray(pixels[::4, ::4, :3]).save(data, format="PNG")
    return data.getvalue()


class BakeCaptureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_capture_holds_adjusted_backdrop_and_leaves_the_render_unchanged(self):
        path = build_clip(self.dir / "doc.clip", W, H, _layers())
        with cr.ClipFile(path) as clip:
            plain = cr.Renderer(clip).render()
        with cr.ClipFile(path) as clip:
            renderer = cr.Renderer(clip, bake_dir=self.dir / "baked")
            self.assertEqual([layer.name for layer in renderer.bakeable_layers()], ["hsl", "map"])
            baked = renderer.render(threads=4)
        np.testing.assert_array_equal(baked.image, plain.image)
        self.assertEqual(baked.warnings, plain.warnings)
        records = {record["name"]: record for record in baked.baked}
        self.assertEqual(set(records), {"hsl", "map"})
        hsl = np.fromfile(self.dir / "baked" / records["hsl"]["file"], np.uint8).reshape(4, H, W)
        expected = cr.to_uint8(cr.HueSaturation(struct.pack(">iii", 40, 30, -10)).apply(
            _paper()[..., :3].astype(np.float32) / 255))
        np.testing.assert_array_equal(np.moveaxis(hsl[1:], 0, -1), expected)
        self.assertTrue((hsl[0] == 255).all())  # opaque backdrop; opacity and mask stay on the PSD layer
        self.assertEqual(records["hsl"]["box"], [0, 0, W, H])
        # Clipped: covers the base layer only.
        self.assertEqual(records["map"]["box"], [60, 40, 240, 160])
        on_disk = json.loads((self.dir / "baked" / f"{records['map']['id']}.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, records["map"])

    def test_no_capture_without_baked_layers(self):
        path = build_clip(self.dir / "doc.clip", W, H, [L("paper", pixels=_paper())])
        with cr.ClipFile(path) as clip:
            result = cr.Renderer(clip, bake_dir=self.dir / "baked").render()
        self.assertEqual(result.baked, [])
        self.assertFalse((self.dir / "baked").exists())


class LayeredPsdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "in").mkdir()
        self.clip = build_clip(self.root / "in" / "art.clip", W, H, _layers(), preview=_preview(_paper()))
        with cr.ClipFile(self.clip) as clip:
            self.reference = cr.Renderer(clip).render().image

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, formats, **extra):
        request = ConversionRequest(input_path=str(self.root / "in"), output_path=str(self.root / "out"),
                                    formats=formats, workers=1, log_dir=str(self.root / "logs"), **extra)
        result = run_conversion_sync(request, heartbeat_interval_sec=0.05).results[0]
        self.assertEqual(result.status, "completed", result.to_dict())
        return result

    def test_layered_psd_stores_the_render_and_baked_layers(self):
        from psd_tools import PSDImage

        result = self._run(["psd", "png"])
        psd = PSDImage.open(self.root / "out" / "art.psd")
        merged = np.asarray(psd.topil().convert("RGB"))
        np.testing.assert_array_equal(merged, self.reference[..., :3])  # opaque paper: render on white
        layers = {layer.name: layer for layer in psd.descendants()}
        self.assertEqual(set(layers), {"paper", "hsl (baked)", "blob", "map (baked)", "hidden hsl"})
        self.assertEqual(layers["hsl (baked)"].kind, "pixel")
        self.assertEqual(layers["hsl (baked)"].opacity, 191)
        self.assertTrue(layers["hsl (baked)"].has_mask())
        self.assertEqual(layers["map (baked)"].kind, "pixel")
        self.assertTrue(layers["map (baked)"].clipping)
        self.assertEqual(layers["hidden hsl"].kind, "huesaturation")  # hidden: left as before
        recomposited = np.asarray(psd.composite(force=True, ignore_preview=True).convert("RGB")).astype(int)
        self.assertLessEqual(np.abs(recomposited - self.reference[..., :3].astype(int)).max(), 1)
        self.assertTrue(any("2 Hue/Saturation/Luminosity or Gradient Map" in w and "'hsl', 'map'" in w
                            for w in result.warnings), result.warnings)
        sidecar = json.loads(provenance.metadata_path(self.root / "out" / "art.psd").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["merged_image"], "render")
        np.testing.assert_array_equal(np.asarray(Image.open(self.root / "out" / "art.png")), self.reference)

    def test_one_render_serves_layered_and_flattened_outputs(self):
        calls = []
        original = flatten_outputs._render_clip_image

        def counted(*args, **kwargs):
            calls.append(args[0])
            return original(*args, **kwargs)

        with patch.object(flatten_outputs, "_render_clip_image", side_effect=counted):
            self._run(["psd", "png", "jpeg"])
        self.assertEqual(len(calls), 1)

    def test_psd_only_job_reports_the_render_warnings(self):
        result = self._run(["psd"])
        self.assertTrue(any("'map' (Gradient map) is approximated" in w for w in result.warnings), result.warnings)

    def test_blank_preview_keeps_a_blank_merged_image_but_bakes(self):
        from psd_tools import PSDImage

        self._run(["psd"], blank_psd_preview=True)
        psd = PSDImage.open(self.root / "out" / "art.psd")
        self.assertEqual(psd.topil().convert("RGB").getextrema(), ((0, 0),) * 3)
        self.assertIn("hsl (baked)", [layer.name for layer in psd.descendants()])
        sidecar = json.loads(provenance.metadata_path(self.root / "out" / "art.psd").read_text(encoding="utf-8"))
        self.assertNotIn("merged_image", sidecar)

    def test_merged_image_without_baked_layers(self):
        from psd_tools import PSDImage

        build_clip(self.clip, W, H, [L("paper", pixels=_paper())], preview=_preview(_paper()))
        result = self._run(["psd"])
        psd = PSDImage.open(self.root / "out" / "art.psd")
        np.testing.assert_array_equal(np.asarray(psd.topil().convert("RGB")), _paper()[..., :3])
        self.assertFalse(any("(baked)" in w for w in result.warnings), result.warnings)

    def test_blank_preview_without_baked_layers_does_not_render(self):
        build_clip(self.clip, W, H, [L("paper", pixels=_paper())], preview=_preview(_paper()))
        with patch("clip_converter.job_manager.render_clip_for_layered") as render:
            self._run(["psd"], blank_psd_preview=True)
        render.assert_not_called()

    def test_render_failure_keeps_the_previous_layered_psd_visibly(self):
        self.clip.write_bytes(b"not a clip")
        seen = {}

        def fake_run_clip_to_psd(input_clip, output_psd, **kwargs):
            seen.update(kwargs)
            output_psd.write_bytes(photoshop_bytes())
            return type("R", (), {"warnings": []})()

        with patch("clip_converter.job_manager.run_clip_to_psd", side_effect=fake_run_clip_to_psd):
            result = self._run(["psd"])
        self.assertNotIn("merged_image", seen)
        self.assertNotIn("baked_layers", seen)
        self.assertTrue(any("could not use the direct render" in w for w in result.warnings), result.warnings)

    def test_saved_composite_of_a_rendered_psd_is_used_for_psd_inputs(self):
        self._run(["psd"])
        source = self.root / "out" / "art.psd"
        image = Image.fromarray(self.reference[..., :3])
        self.assertIsNone(flatten_outputs._merged_image_is_only_a_preview(source, image))
        # A sidecar that no longer describes the file is ignored.
        with source.open("ab") as handle:
            handle.write(b"\0")
        self.assertIn("exported by Multi-Exporter for Clip Studio Paint",
                      flatten_outputs._merged_image_is_only_a_preview(source, image))


class MaskedBorderTests(unittest.TestCase):
    def test_mask_hides_the_border_unless_the_border_follows_the_mask(self):
        from psd_tools import PSDImage
        mask = np.zeros((H, W), np.uint8)
        mask[50:150, 50:250] = 255
        paint = solid(W, H, (230, 170, 30, 255))
        with tempfile.TemporaryDirectory() as folder:
            source = build_clip(Path(folder) / "doc.clip", W, H, [
                L("cut", paint, mask=mask, effect=border_effect()),
                L("outlined", paint, mask=mask, effect=border_effect(), effect_range=1),
                L("unmasked", paint, effect=border_effect()),
            ], preview=_preview(paint))
            job = run_conversion_sync(ConversionRequest(
                input_path=str(source), output_path=str(Path(folder) / "out"), formats=["psd"], workers=1,
                log_dir=str(Path(folder) / "logs")))
            self.assertEqual(job.summary.status, "completed", job.results)
            layers = {layer.name: layer.tagged_blocks for layer in PSDImage.open(Path(folder) / "out" / "doc.psd")}
        hides = {name: bool(blocks.get_data(b"lmgm", False)) for name, blocks in layers.items()}
        self.assertEqual(hides, {"cut": True, "outlined": False, "unmasked": False})


if __name__ == "__main__":
    unittest.main()
