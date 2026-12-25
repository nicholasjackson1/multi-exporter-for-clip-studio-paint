from __future__ import annotations

import importlib.util
import random
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter import clip_render as cr
from clip_fixtures import L, border_effect, build_clip, color_balance_info, gradient_map_info, solid, tone_curve_info


def render(path):
    with cr.ClipFile(path) as clip:
        return cr.Renderer(clip).render()


class ClipRenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def clip(self, layers, width=300, height=270, **kwargs):
        return build_clip(self.dir / "doc.clip", width, height, layers, **kwargs)

    def test_normal_layers_opacity_and_multi_block_canvas(self):
        path = self.clip([
            L("bg", solid(300, 270, (200, 100, 50, 255))),
            L("top", solid(300, 270, (0, 0, 255, 255)), opacity=128),
        ])
        result = render(path)
        self.assertEqual(result.image.shape, (270, 300, 4))
        np.testing.assert_array_equal(result.image[0, 0], [100, 50, 152, 255])
        np.testing.assert_array_equal(result.image[269, 299], [100, 50, 152, 255])
        self.assertEqual(result.warnings, [])

    def test_transparent_areas_and_layer_offset(self):
        small = solid(10, 10, (255, 0, 0, 255))
        result = render(self.clip([L("dot", small, offset=(260, 5))]))
        np.testing.assert_array_equal(result.image[5, 260], [255, 0, 0, 255])
        np.testing.assert_array_equal(result.image[5, 259], [0, 0, 0, 0])
        np.testing.assert_array_equal(result.image[15, 260], [0, 0, 0, 0])

    def test_overlay_blend(self):
        result = render(self.clip([
            L("bg", solid(300, 270, (64, 192, 128, 255))),
            L("ov", solid(300, 270, (255, 0, 128, 255)), blend=14),
        ]))
        # overlay: b<=.5 -> 2bs ; else 1-2(1-b)(1-s)
        np.testing.assert_array_equal(result.image[1, 1], [128, 129, 128, 255])

    def test_mask_limits_layer(self):
        mask = np.zeros((270, 300), np.uint8)
        mask[:, :150] = 255
        result = render(self.clip([
            L("bg", solid(300, 270, (0, 0, 0, 255))),
            L("white", solid(300, 270, (255, 255, 255, 255)), mask=mask),
        ]))
        self.assertEqual(result.image[10, 10, 0], 255)
        self.assertEqual(result.image[10, 200, 0], 0)

    def test_clipping_layer_uses_base_alpha(self):
        base = np.zeros((270, 300, 4), np.uint8)
        base[:100, :100] = (0, 255, 0, 255)
        result = render(self.clip([
            L("base", base),
            L("clipped", solid(300, 270, (255, 0, 0, 255)), clip=True),
        ]))
        np.testing.assert_array_equal(result.image[50, 50], [255, 0, 0, 255])
        np.testing.assert_array_equal(result.image[150, 150], [0, 0, 0, 0])

    def test_pass_through_and_isolated_folder_adjustment_scope(self):
        invert = (6).to_bytes(4, "big") + (0).to_bytes(4, "big")
        below = L("bg", solid(300, 270, (10, 20, 30, 255)))
        passthrough = render(self.clip([below, L("f", children=[L("inv", filter_info=invert)], blend=30)]))
        np.testing.assert_array_equal(passthrough.image[0, 0], [245, 235, 225, 255])
        isolated = render(self.clip([below, L("f", children=[L("inv", filter_info=invert)], blend=0)]))
        np.testing.assert_array_equal(isolated.image[0, 0], [10, 20, 30, 255])

    def test_hidden_layers_and_solid_fill(self):
        result = render(self.clip([
            L("paper", fill=(250, 240, 230)),
            L("hidden", solid(300, 270, (0, 0, 0, 255)), visible=False),
        ]))
        np.testing.assert_array_equal(result.image[3, 3], [250, 240, 230, 255])

    def test_tone_curve_matches_vendor_reverse_engineered_tables(self):
        spec = importlib.util.spec_from_file_location(
            "vendor_clip_to_psd", APP_DIR / "vendor" / "clip_to_psd" / "clip_to_psd.py")
        vendor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vendor)
        rng = random.Random(7)
        for _ in range(40):
            xs = sorted(rng.sample(range(1, 65535), rng.randint(1, 5)))
            pts = [(0, rng.randint(0, 65535))] + [(x, rng.randint(0, 65535)) for x in xs] + [(65535, rng.randint(0, 65535))]
            expected = vendor.multi_bezier_interpolation_for_clip_curve_filter(list(pts))
            self.assertEqual(list(cr.curve_table(pts).astype(int)), expected, pts)

    def test_tone_curve_layer_applies_master_curve(self):
        info = tone_curve_info([(0, 0), (26907, 34793), (65535, 65535)])
        result = render(self.clip([L("bg", solid(300, 270, (128, 64, 200, 255))), L("curve", filter_info=info)]))
        table = cr.curve_table([(0, 0), (26907, 34793), (65535, 65535)])
        np.testing.assert_array_equal(result.image[0, 0, :3], [table[128], table[64], table[200]])
        self.assertGreater(result.image[0, 0, 0], 128)

    def test_color_balance_layer_is_exact_and_not_reported(self):
        # Native CSP 5.0.4 export: mid-gray with shadows R +21 and midtones (0, 3, -2),
        # preserve luminosity off (settings from a real document).
        info = color_balance_info(preserve=0, shadows=(21, 0, 0), midtones=(0, 3, -2))
        result = render(self.clip([L("bg", solid(300, 270, (128, 128, 128, 255))), L("cb", filter_info=info)]))
        np.testing.assert_allclose(result.image[0, 0, :3].astype(int), (132, 130, 127), atol=1)
        self.assertEqual(result.warnings, [])

    def test_color_balance_tables_match_native_export(self):
        # (preserve, shadows, midtones, highlights): {input gray: native CSP 5.0.4 RGB},
        # read from the gray ramps of the calibration exports.
        cases = [
            ((1, (50, 0, 0), (0, 0, 0), (0, 0, 0)), {64: (64, 17, 17), 128: (128, 97, 97), 192: (192, 177, 177)}),
            ((0, (-50, 0, 0), (0, 0, 0), (0, 0, 0)), {64: (12, 64, 64), 128: (82, 128, 128), 192: (166, 192, 192)}),
            ((0, (0, 0, 0), (0, 0, 0), (50, 0, 0)), {64: (94, 64, 64), 128: (170, 128, 128), 192: (239, 192, 192)}),
            ((1, (0, 0, 0), (0, 0, 0), (-50, 0, 0)), {64: (64, 79, 79), 128: (128, 159, 159), 192: (192, 239, 239)}),
            ((0, (0, 0, 0), (-100, 0, 0), (0, 0, 0)), {64: (17, 64, 64), 128: (67, 128, 128), 192: (147, 192, 192)}),
            ((1, (0, 0, 0), (100, 0, 0), (0, 0, 0)), {64: (102, 45, 45), 128: (162, 107, 107), 192: (212, 179, 179)}),
            ((0, (30, 0, 0), (30, 0, 0), (0, 0, 0)), {64: (85, 64, 64), 128: (148, 128, 128), 192: (204, 192, 192)}),
            ((1, (0, 0, 0), (20, -15, -30), (0, 0, 0)), {64: (80, 60, 51), 128: (143, 124, 115), 192: (201, 190, 184)}),
            ((1, (10, -10, 20), (15, 0, -20), (-10, 10, 0)), {64: (65, 43, 56), 128: (132, 123, 122), 192: (195, 202, 194)}),
            ((0, (10, -10, 20), (15, 0, -20), (-10, 10, 0)), {64: (71, 59, 58), 128: (135, 128, 122), 192: (197, 197, 188)}),
        ]
        for (preserve, sh, mid, hl), expected in cases:
            info = color_balance_info(preserve=preserve, shadows=sh, midtones=mid, highlights=hl)
            _, adj = cr.parse_filter(info)
            self.assertFalse(adj.approximate)
            for x, rgb in expected.items():
                got = [int(adj.tables[c][x]) for c in range(3)]
                np.testing.assert_allclose(got, rgb, atol=1, err_msg=f"{preserve, sh, mid, hl} at {x}")

    def test_color_balance_matches_vendor_psd_tables(self):
        spec = importlib.util.spec_from_file_location(
            "vendor_clip_to_psd", APP_DIR / "vendor" / "clip_to_psd" / "clip_to_psd.py")
        vendor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vendor)
        rng = random.Random(7)
        cases = [(1, 0, 0, 0, 9, -3, -11, 0, 0, 0), (1, 0, 0, 0, 14, 10, -32, 0, 0, 0), (0, 0, 0, 0, 23, 0, -27, 0, 0, 0)]
        cases += [tuple([rng.randint(0, 1)] + [rng.randint(-100, 100) for _ in range(9)]) for _ in range(40)]
        for values in cases:
            payload = b"".join(v.to_bytes(4, "big", signed=True) for v in values)
            ours = cr.ColorBalance(payload).tables.astype(int).tolist()
            self.assertEqual(ours, vendor.color_balance_tables_for_clip_filter(list(values)), values)

    def test_gradient_map_maps_luminance_through_stops(self):
        info = gradient_map_info([(0, (255, 0, 0), []), (32768, (0, 0, 255), [])])
        layers = [L("bg", solid(300, 270, (128, 128, 128, 255))), L("gmap", filter_info=info)]
        result = render(self.clip(layers))
        # Stops without curve points use CSP's default S curve; luminance 128 sits just
        # past the middle (native CSP export of a 2-stop map: f(0.502) = 0.506).
        f = float(cr.curve_eval(cr._GRADIENT_DEFAULT_CURVE, np.array([128 / 255.0]))[0])
        self.assertAlmostEqual(f, 0.5031, places=3)
        np.testing.assert_array_equal(result.image[0, 0], [round(255 * (1 - f)), 0, round(255 * f), 255])
        self.assertTrue(any("Gradient map" in w and "approximated" in w for w in result.warnings))

    def test_gradient_map_default_curve_matches_native_easing(self):
        # Segment easing measured on native CSP exports of PSD-imported gradients.
        measured = {0.05: 0.021, 0.25: 0.173, 0.45: 0.423, 0.75: 0.826, 0.95: 0.979}
        got = cr.curve_eval(cr._GRADIENT_DEFAULT_CURVE, np.array(list(measured)))
        np.testing.assert_allclose(got, list(measured.values()), atol=0.004)
        # Two points are a straight line.
        np.testing.assert_allclose(cr.curve_eval([(0, 0), (1, 1)], np.array([0.3])), [0.3])

    def test_gradient_map_segment_curve_and_opacity(self):
        # A curve that stays at 0 until x = 0.99 holds the first color for most of the segment.
        curve = [(0.0, 0.0), (0.99, 0.0), (1.0, 1.0)]
        info = gradient_map_info([(0, (0, 0, 0), curve), (32768, (255, 255, 255), [])])
        layer = L("gmap", filter_info=info)
        layer.opacity = 128
        result = render(self.clip([L("bg", solid(300, 270, (100, 100, 100, 255))), layer]))
        mapped = round(255 * float(cr.curve_eval(curve, np.array([100 / 255.0]))[0]))
        self.assertLess(mapped, 20)  # a straight line would give 100
        # Mapped close to black, blended at 50% opacity.
        expected = 100 + (mapped - 100) * 0.5
        np.testing.assert_allclose(result.image[0, 0, :3], [expected] * 3, atol=1)

    def test_hue_saturation_luminosity_matches_native_csp_values(self):
        # (input, (hue, saturation, luminosity), output of a native CSP 5 export).
        cases = [((255, 0, 0), (0, -65, 0), (173, 112, 112)),
                 ((197, 99, 49), (0, -65, 0), (149, 123, 109)),
                 ((197, 99, 49), (0, 40, 0), (216, 94, 32)),
                 ((197, 99, 49), (0, 100, 0), (246, 83, 0)),
                 ((99, 99, 197), (0, 100, 0), (53, 53, 255)),
                 ((182, 182, 182), (0, 40, 0), (182, 182, 182)),
                 ((123, 0, 0), (0, 0, 20), (149, 29, 29)),
                 ((255, 0, 0), (0, 0, -60), (103, 0, 0)),
                 ((197, 99, 49), (0, 0, 60), (231, 185, 161))]
        for rgb, (h, s, l), expected in cases:
            payload = b"".join(v.to_bytes(4, "big", signed=True) for v in (h, s, l))
            adj = cr.HueSaturation(payload)
            out = cr.to_uint8(adj.apply(np.array([[rgb]], np.float32) / 255.0))[0, 0]
            np.testing.assert_allclose(out, expected, atol=1, err_msg=f"{rgb} {(h, s, l)}")
        self.assertFalse(cr.HueSaturation(bytes(12)).approximate)

    def test_brightness_contrast_matches_native_csp_tables(self):
        def table(b, c):
            return cr.BrightnessContrast(b.to_bytes(4, "big", signed=True) + c.to_bytes(4, "big", signed=True)).tables[0]
        # Values read from native CSP 5 exports of a gray ramp.
        np.testing.assert_array_equal(table(50, 0)[[0, 152, 160, 200, 208]], [50, 202, 211, 251, 255])
        np.testing.assert_array_equal(table(-40, 0)[[40, 48, 72, 80, 255]], [0, 7, 31, 40, 215])
        np.testing.assert_array_equal(table(0, 50)[[64, 72, 96, 128, 160, 192]], [0, 16, 64, 129, 193, 255])
        np.testing.assert_array_equal(table(0, -50)[[0, 64, 128, 248]], [63, 96, 128, 188])
        np.testing.assert_array_equal(table(20, 20)[[16, 64, 127, 128, 192]], [13, 73, 152, 153, 234])
        np.testing.assert_array_equal(table(-20, -30)[[0, 64, 128, 255]], [18, 63, 108, 197])
        self.assertFalse(cr.BrightnessContrast(bytes(8)).approximate)

    def test_malformed_gradient_map_is_skipped_with_warning(self):
        gradient_map = (9).to_bytes(4, "big") + (4).to_bytes(4, "big") + b"\0" * 4
        result = render(self.clip([L("bg", solid(300, 270, (1, 2, 3, 255))), L("gmap", filter_info=gradient_map)]))
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("Gradient map", result.warnings[0])
        np.testing.assert_array_equal(result.image[0, 0], [1, 2, 3, 255])

    def test_unsupported_filter_is_reported_not_silent(self):
        posterize = (7).to_bytes(4, "big") + (4).to_bytes(4, "big") + (4).to_bytes(4, "big")
        result = render(self.clip([L("bg", solid(300, 270, (1, 2, 3, 255))), L("post", filter_info=posterize)]))
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("Posterization", result.warnings[0])
        np.testing.assert_array_equal(result.image[0, 0], [1, 2, 3, 255])

    def test_approximated_filter_is_reported(self):
        info = gradient_map_info([(0, (255, 0, 0), []), (32768, (0, 0, 255), [])])
        result = render(self.clip([L("bg", solid(300, 270, (30, 30, 30, 255))), L("gmap", filter_info=info)]))
        self.assertTrue(any("approximated" in w for w in result.warnings))

    def test_cancel_stops_render(self):
        path = self.clip([L("bg", solid(300, 270, (1, 2, 3, 255)))])
        event = threading.Event()
        event.set()
        with cr.ClipFile(path) as clip, self.assertRaises(cr.RenderCanceled):
            cr.Renderer(clip).render(cancel=event)

    def test_source_is_not_locked_after_render_or_error(self):
        path = self.clip([L("bg", solid(300, 270, (1, 2, 3, 255)))])
        render(path)
        path.unlink()
        bad = self.dir / "bad.clip"
        bad.write_bytes(b"CSFCHUNK" + b"\0" * 16 + b"CHNKSQLi" + b"\0" * 8)
        with self.assertRaises(cr.ClipRenderError):
            cr.ClipFile(bad)
        bad.unlink()

    def test_canvas_profile_and_dpi(self):
        from PIL import ImageCms
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.clip([L("bg", solid(300, 270, (1, 2, 3, 255)))], dpi=600, icc=icc)
        with cr.ClipFile(path) as clip:
            self.assertEqual(cr.canvas_icc_profile(clip), icc)
            self.assertEqual(cr.Renderer(clip).dpi, 600)

    def test_flattened_export_from_clip_embeds_profile_and_dpi(self):
        from PIL import Image, ImageCms
        from clip_converter.flatten_outputs import export_flattened_formats
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        layer = np.zeros((270, 300, 4), np.uint8)
        layer[:, :150] = (10, 200, 30, 255)
        path = self.clip([L("half", layer)], dpi=600, icc=icc)
        results, warnings = export_flattened_formats(
            psd_path=None, source_clip=path, output_base=self.dir / "out" / "doc",
            formats=["png", "jpeg", "tiff"], jpeg_quality=95, dpi=300, use_source_dpi=True, overwrite=False)
        self.assertEqual([r.status for r in results], ["written"] * 3)
        with Image.open(self.dir / "out" / "doc.png") as png:
            self.assertEqual(png.mode, "RGBA")
            self.assertEqual(png.getpixel((10, 10)), (10, 200, 30, 255))
            self.assertEqual(png.getpixel((200, 10))[3], 0)
            self.assertEqual(png.info.get("icc_profile"), icc)
            self.assertEqual(round(png.info["dpi"][0]), 600)
        with Image.open(self.dir / "out" / "doc.jpeg") as jpeg:
            self.assertEqual(jpeg.getpixel((250, 10)), (255, 255, 255))  # white matte
            self.assertEqual(jpeg.info.get("icc_profile"), icc)

    def test_display_profile_canvas_exports_are_tagged_srgb_with_unchanged_pixels(self):
        from PIL import Image, ImageCms
        from clip_converter.flatten_outputs import export_flattened_formats
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        old, new = "sRGB built-in".encode("utf-16-be"), "Monitor 1-low".encode("utf-16-be")
        self.assertEqual(srgb.count(old), 1)
        monitor = srgb.replace(old, new)
        self.assertEqual(cr.icc_profile_description(monitor), "Monitor 1-low")
        path = self.clip([L("bg", solid(300, 270, (12, 34, 56, 255)))], icc=monitor)
        with cr.ClipFile(path) as clip:
            self.assertEqual(cr.canvas_icc_profile(clip), monitor)
            chosen, warning = cr.export_icc_profile(clip)
        self.assertEqual(chosen, cr.srgb_profile())
        self.assertIn("Monitor 1-low", warning)
        self.assertEqual(cr.read_export_icc_profile(path), (chosen, warning))
        results, warnings = export_flattened_formats(
            psd_path=None, source_clip=path, output_base=self.dir / "out" / "doc",
            formats=["png", "jpeg"], jpeg_quality=95, dpi=300, use_source_dpi=True, overwrite=False)
        self.assertEqual([r.status for r in results], ["written"] * 2)
        self.assertIn(warning, warnings)
        with Image.open(self.dir / "out" / "doc.png") as png:
            self.assertEqual(png.info.get("icc_profile"), cr.srgb_profile())
            self.assertEqual(png.getpixel((5, 5)), (12, 34, 56, 255))
        with Image.open(self.dir / "out" / "doc.jpeg") as jpeg:
            self.assertEqual(jpeg.info.get("icc_profile"), cr.srgb_profile())

    def test_working_space_profiles_are_kept_and_missing_profile_stays_untagged(self):
        from PIL import ImageCms
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        adobe = srgb.replace("sRGB built-in".encode("utf-16-be"), "Adobe RGB 98 ".encode("utf-16-be"))
        self.assertEqual(cr.choose_export_profile(srgb), (srgb, None))
        self.assertEqual(cr.choose_export_profile(adobe), (adobe, None))
        self.assertEqual(cr.choose_export_profile(None), (None, None))
        path = self.clip([L("bg", solid(300, 270, (1, 2, 3, 255)))])
        self.assertEqual(cr.read_export_icc_profile(path), (None, None))

    def test_flat_psd_export_keeps_pixels_profile_and_dpi(self):
        from PIL import ImageCms
        from psd_tools import PSDImage
        from psd_tools.constants import Resource
        from clip_converter.flatten_outputs import export_flattened_formats
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        path = self.clip([L("bg", solid(300, 270, (12, 34, 56, 255)))], dpi=600, icc=icc)
        results, _ = export_flattened_formats(
            psd_path=None, source_clip=path, output_base=self.dir / "out" / "doc",
            formats=["flat_psd"], jpeg_quality=90, dpi=300, use_source_dpi=True, overwrite=False)
        self.assertEqual(results[0].status, "written")
        psd = PSDImage.open(self.dir / "out" / "doc_flat.psd")
        self.assertEqual(psd.channels, 3)  # opaque artwork: no stray alpha channel
        self.assertEqual(psd.image_resources.get_data(Resource.ICC_PROFILE), icc)
        res = psd.image_resources.get_data(Resource.RESOLUTION_INFO)
        self.assertEqual(round(res.horizontal / 65536), 600)
        self.assertEqual(psd.topil(apply_icc=False).convert("RGB").getpixel((5, 5)), (12, 34, 56))

    def test_jpeg_export_survives_incompressible_artwork(self):
        from PIL import Image
        from clip_converter.flatten_outputs import export_flattened_formats
        noise = np.random.default_rng(3).integers(0, 255, (270, 300, 4), dtype=np.uint8)
        noise[..., 3] = 255
        path = self.clip([L("noise", noise)])
        results, _ = export_flattened_formats(
            psd_path=None, source_clip=path, output_base=self.dir / "out" / "noise",
            formats=["jpeg"], jpeg_quality=95, dpi=300, use_source_dpi=False, overwrite=False)
        self.assertEqual(results[0].status, "written")
        with Image.open(self.dir / "out" / "noise.jpeg") as jpeg:
            self.assertEqual(jpeg.size, (300, 270))


class BorderTests(unittest.TestCase):
    """Expected values were read from Clip Studio Paint's own PNG exports (2026-12-24)."""
    ORANGE = (233, 129, 18)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def render(self, layers, width=40, height=40):
        return render(build_clip(Path(self.tmp.name) / "doc.clip", width, height, layers))

    def dot(self, alpha=255, at=(20, 20), size=(40, 40)):
        pixels = solid(size[0], size[1], (0, 0, 0, 0))
        pixels[at[1], at[0]] = (0, 0, 255, alpha)
        return pixels

    def test_antialiased_border_around_one_pixel(self):
        image = self.render([L("dot", self.dot(), effect=border_effect(3))]).image
        corner = [[0, 0, 7, 96, 127], [0, 65, 228, 255, 255], [7, 228, 255, 255, 255],
                  [96, 255, 255, 255, 255], [127, 255, 255, 255, 255]]
        for quarter in (image[16:21, 16:21, 3], image[24:19:-1, 16:21, 3], image[16:21, 24:19:-1, 3]):
            np.testing.assert_allclose(quarter.astype(int), corner, atol=1)
        self.assertEqual(int((image[..., 3] > 0).sum()), int((image[16:25, 16:25, 3] > 0).sum()))
        np.testing.assert_array_equal(image[20, 20], [0, 0, 255, 255])
        np.testing.assert_array_equal(image[20, 22], [*self.ORANGE, 255])

    def test_border_without_antialiasing(self):
        image = self.render([L("dot", self.dot(), effect=border_effect(5.5, antialias=False))]).image
        widths = [int((row > 0).sum()) for row in image[14:27, :, 3]]
        self.assertEqual(widths, [5, 9, 11, 11, 13, 13, 13, 13, 13, 11, 11, 9, 5])
        self.assertEqual(set(np.unique(image[..., 3])), {0, 255})

    def test_faint_paint_gets_a_smaller_opaque_border_that_shows_through(self):
        image = self.render([L("dot", self.dot(alpha=5), effect=border_effect(3))]).image
        self.assertEqual(int(image[20, 24, 3]), 2)
        self.assertAlmostEqual(int(image[20, 23, 3]), 129, delta=1)
        self.assertEqual(int(image[20, 20, 3]), 255)
        self.assertGreater(int(image[20, 20, 0]), 200)

    def test_border_continues_across_render_tiles(self):
        at = (cr.TILE - 1, 5)
        image = self.render([L("dot", self.dot(at=at, size=(1100, 12)), effect=border_effect(3))], 1100, 12).image
        np.testing.assert_array_equal(image[:, cr.TILE - 5:cr.TILE - 1, 3], image[:, cr.TILE + 3:cr.TILE - 1:-1, 3])
        self.assertEqual(int(image[5, cr.TILE + 2, 3]), 255)

    def test_mask_cuts_the_border_or_is_outlined_by_it(self):
        mask = np.zeros((40, 40), np.uint8)
        mask[:, :20] = 255
        full = solid(40, 40, (0, 0, 255, 255))
        cut = self.render([L("a", full, mask=mask, effect=border_effect(3))]).image
        self.assertEqual(int(cut[20, 20, 3]), 0)
        outlined = self.render([L("a", full, mask=mask, effect=border_effect(3), effect_range=1)]).image
        np.testing.assert_array_equal(outlined[20, 22], [*self.ORANGE, 255])

    def test_folder_border_surrounds_the_combined_layers(self):
        folder = L("group", children=[L("a", self.dot(at=(10, 20))), L("b", self.dot(at=(28, 20)))],
                   blend=30, effect=border_effect(3))
        image = self.render([folder]).image
        np.testing.assert_array_equal(image[20, 12], [*self.ORANGE, 255])
        np.testing.assert_array_equal(image[20, 26], [*self.ORANGE, 255])
        self.assertEqual(int(image[20, 19, 3]), 0)

    def test_disabled_border_changes_nothing(self):
        plain = self.render([L("dot", self.dot())]).image
        off = self.render([L("dot", self.dot(), effect=border_effect(3, enabled=False))])
        np.testing.assert_array_equal(off.image, plain)
        self.assertEqual(off.warnings, [])

    def test_watercolor_edge_is_reported(self):
        result = self.render([L("wash", self.dot(), effect=border_effect(enabled=False, watercolor=True))])
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("watercolor edge", result.warnings[0])


class ThreadedRenderTests(unittest.TestCase):
    """Tiles render on several threads; the result must equal a one-thread render."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(3)
        width, height = 2200, 1100  # 3 x 2 tiles
        noise = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        noise[..., 3] = 255
        overlay = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
        mask = np.zeros((height, width), np.uint8)
        mask[:, ::2] = 255
        self.path = build_clip(Path(self.tmp.name) / "doc.clip", width, height, [
            L("bg", noise),
            # Later tile, lower in the stack: its warning comes second in serial order.
            L("late", solid(50, 50, (0, 255, 0, 255)), offset=(2100, 1000), blend=98),
            L("overlay", overlay, blend=14, mask=mask),
            L("clipped", solid(width, height, (255, 0, 0, 128)), clip=True),
            L("early", solid(50, 50, (0, 0, 255, 255)), offset=(10, 10), blend=99),
        ])

    def tearDown(self):
        self.tmp.cleanup()

    def render(self, threads, **kwargs):
        with cr.ClipFile(self.path) as clip:
            return cr.Renderer(clip).render(threads=threads, **kwargs)

    def test_threaded_render_equals_serial_render(self):
        serial = self.render(1)
        progress = []
        threaded = self.render(4, progress=progress.append)
        np.testing.assert_array_equal(threaded.image, serial.image)
        self.assertEqual(len(serial.warnings), 2)
        self.assertIn("99", serial.warnings[0])
        self.assertEqual(threaded.warnings, serial.warnings)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1.0)

    def test_tile_error_is_raised_and_other_tiles_stop(self):
        original = cr.Renderer.render_region

        def failing(renderer, x0, y0, w, h, cancel=None, children=None):
            if (x0, y0) == (1024, 0):
                raise ValueError("controlled tile failure")
            return original(renderer, x0, y0, w, h, cancel, children)

        with unittest.mock.patch.object(cr.Renderer, "render_region", failing), \
                self.assertRaisesRegex(ValueError, "controlled tile failure"):
            self.render(4)

    def test_cancel_stops_threaded_render(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(cr.RenderCanceled):
            self.render(4, cancel=event)


if __name__ == "__main__":
    unittest.main()
