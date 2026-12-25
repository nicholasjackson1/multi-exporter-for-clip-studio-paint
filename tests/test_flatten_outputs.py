from __future__ import annotations

import struct
import sys
import tempfile
import threading
import types
import unittest
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from PIL import Image

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from clip_converter import flatten_outputs


class _FakeLayer:
    def __init__(self, bbox, visible=True):
        self.bbox = bbox
        self._visible = visible

    def is_visible(self):
        return self._visible


class _FakeAdjustmentLayer:
    kind = "huesaturation"

    def __init__(self, tag_key, master, visible=True):
        self._visible = visible
        self.tagged_blocks = {
            tag_key: types.SimpleNamespace(data=types.SimpleNamespace(master=master))
        }

    def is_visible(self):
        return self._visible


class _FakeImage:
    def __init__(self, mode="RGBA", info=None, size=(100, 100)):
        self.mode = mode
        self.info = info or {}
        self.size = size


class _FakeResources:
    def __init__(self, data=None):
        self.data = data

    def get_data(self, _resource_id):
        return self.data


class _FakePSD:
    def __init__(self, size=(100, 100), layers=None, resources=None, image=None):
        self.size = size
        self._layers = layers or []
        self.image_resources = resources or _FakeResources(None)
        self._image = image or _FakeImage(size=size)
        self.last_viewport = "not-called"
        self.composite_calls = 0

    def descendants(self):
        return list(self._layers)

    def composite(self, force=True, viewport=None, ignore_preview=False, apply_icc=True):
        self.last_viewport = viewport
        self.composite_calls += 1
        return self._image


class FlattenOutputTests(unittest.TestCase):
    def test_destination_created_during_encoding_is_preserved_without_replace(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            destination = root / "art.png"
            image = Image.new("RGB", (2, 2), "red")
            previous = Image.new("RGB", (2, 2), "blue")
            original_save = Image.Image.save
            def encode(self, path, **kwargs):
                original_save(self, path, **kwargs)
                original_save(previous, destination, format="PNG")
            with patch.object(flatten_outputs, "_load_flattened_image", return_value=(image, None, 300, [])), patch.object(
                    Image.Image, "save", encode):
                results, _ = flatten_outputs.export_flattened_formats(
                    root / "source.psd", root / "art", ["png"], 90, 300, False, False)
            self.assertEqual(results[0].status, "skipped")
            with Image.open(destination) as reopened:
                self.assertEqual(reopened.getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(list(root.glob(".*.tmp.png")), [])

    def _export(self, root, cancel, formats=("png", "jpeg")):
        return flatten_outputs.export_flattened_formats(
            psd_path=root / "source.psd", output_base=root / "art", formats=formats,
            jpeg_quality=90, dpi=300, use_source_dpi=False, overwrite=True, cancel_event=cancel,
        )

    def test_cancel_while_waiting_for_lock_does_not_wait_for_render(self) -> None:
        cancel = threading.Event()
        entered = threading.Event()
        with tempfile.TemporaryDirectory() as td, patch(
            "clip_converter.flatten_outputs._load_flattened_image"
        ) as load:
            real_lock = threading.Lock()
            class TrackedLock:
                def acquire(self, timeout):
                    entered.set()
                    return real_lock.acquire(timeout=timeout)
                def release(self):
                    real_lock.release()
            real_lock.acquire()
            try:
                with patch.object(flatten_outputs, "_FLATTEN_EXPORT_LOCK", TrackedLock()), ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(self._export, Path(td), cancel)
                    self.assertTrue(entered.wait(1))
                    cancel.set()
                    with self.assertRaises(flatten_outputs.FlattenCanceledError):
                        future.result(timeout=1)
                    load.assert_not_called()
                    self.assertTrue(real_lock.locked())
            finally:
                real_lock.release()

    def test_cancel_during_composite_waits_for_boundary_then_skips_encoding(self) -> None:
        cancel, rendering, release = threading.Event(), threading.Event(), threading.Event()
        image = Image.new("RGB", (2, 2), "blue")
        class BlockingPSD(_FakePSD):
            def composite(self, **kwargs):
                rendering.set()
                if not release.wait(2):
                    raise RuntimeError("test render was not released")
                return image
        fake_module = types.SimpleNamespace(PSDImage=types.SimpleNamespace(open=lambda _: BlockingPSD()))
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, {"psd_tools": fake_module}), patch.object(image, "save") as save:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(self._export, Path(td), cancel)
                try:
                    self.assertTrue(rendering.wait(1))
                    cancel.set()
                    self.assertFalse(future.done())
                finally:
                    release.set()
                with self.assertRaises(flatten_outputs.FlattenCanceledError):
                    future.result(timeout=1)
                save.assert_not_called()
            self.assertFalse(flatten_outputs._FLATTEN_EXPORT_LOCK.locked())

    def test_cancel_during_encoder_preserves_prior_output_and_completed_formats(self) -> None:
        cancel = threading.Event()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            previous = root / "art.jpeg"
            previous.write_bytes(b"previous-output")
            class CancelingImage:
                mode = "RGB"
                def save(self, path, format, **kwargs):
                    Path(path).write_bytes(b"new-" + format.encode())
                    if format == "JPEG":
                        cancel.set()
                        raise RuntimeError("encoder failed after cancellation")
            with patch("clip_converter.flatten_outputs._load_flattened_image", return_value=(CancelingImage(), None, None, [])):
                with self.assertRaises(flatten_outputs.FlattenCanceledError) as caught:
                    self._export(root, cancel, ("png", "jpeg", "pdf"))
            self.assertEqual([item.format for item in caught.exception.partial_results], ["png"])
            self.assertEqual(previous.read_bytes(), b"previous-output")
            self.assertTrue((root / "art.png").exists())
            self.assertFalse((root / "art.pdf").exists())
            self.assertEqual(list(root.glob(".*.tmp*")), [])

    def test_flatten_exports_are_serialized_across_threads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state = {"active": 0, "maximum": 0}
            state_lock = threading.Lock()

            def fake_load(*_args, **_kwargs):
                with state_lock:
                    state["active"] += 1
                    state["maximum"] = max(state["maximum"], state["active"])
                try:
                    time.sleep(0.05)
                    return Image.new("RGB", (2, 2), (10, 20, 30)), None, None, []
                finally:
                    with state_lock:
                        state["active"] -= 1

            def export(name: str):
                return flatten_outputs.export_flattened_formats(
                    psd_path=root / f"{name}.psd",
                    output_base=root / name,
                    formats=["jpeg"],
                    jpeg_quality=90,
                    dpi=300,
                    use_source_dpi=False,
                    overwrite=True,
                )

            with patch("clip_converter.flatten_outputs._load_flattened_image", side_effect=fake_load):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(export, ("first", "second")))

            self.assertEqual(state["maximum"], 1)
            self.assertEqual([len(items[0]) for items in results], [1, 1])

    def test_parse_resolution_info_resource_from_bytes(self) -> None:
        raw = struct.pack(">IHHIHH", int(900 * 65536), 1, 2, int(900 * 65536), 1, 2)
        self.assertEqual(flatten_outputs._parse_resolution_info_resource(raw), 900)

    def test_parse_real_resolution_info_fixed_point(self) -> None:
        from psd_tools.psd.image_resources import ResoulutionInfo

        for horizontal, vertical, expected in ((72, 72, 72), (300, 600, 300), (0, 144, 144)):
            with self.subTest(horizontal=horizontal, vertical=vertical):
                resource = ResoulutionInfo.frombytes(ResoulutionInfo(
                    horizontal=horizontal * 65536, vertical=vertical * 65536,
                    horizontal_unit=1, vertical_unit=1,
                ).tobytes())
                self.assertEqual(flatten_outputs._parse_resolution_info_resource(resource), expected)
                self.assertEqual(flatten_outputs._extract_dpi_from_psd_resources(
                    _FakePSD(resources=_FakeResources(resource))), expected)

    def test_parse_resolution_info_malformed_values(self) -> None:
        from psd_tools.psd.image_resources import ResoulutionInfo

        for value in (None, "bad", -1, 0, float("nan"), float("inf"), object()):
            with self.subTest(value=value):
                resource = ResoulutionInfo(horizontal=value, vertical=0)
                self.assertIsNone(flatten_outputs._parse_resolution_info_resource(resource))
                resource.vertical = 4718592
                self.assertEqual(flatten_outputs._parse_resolution_info_resource(resource), 72)
                self.assertIsNone(flatten_outputs._parse_resolution_info_resource([value]))
                self.assertIsNone(flatten_outputs._parse_resolution_info_resource(
                    types.SimpleNamespace(h_res=value)))
        for resource in (None, b"short", bytearray(), [], object()):
            self.assertIsNone(flatten_outputs._parse_resolution_info_resource(resource))

    def test_parse_resolution_info_legacy_representations(self) -> None:
        for attr in ("h_res", "hres", "horizontal_resolution", "x_resolution", "resolution"):
            with self.subTest(attr=attr):
                self.assertEqual(flatten_outputs._parse_resolution_info_resource(
                    types.SimpleNamespace(**{attr: 300})), 300)
        for resource in ([300, 600], (300, 600), bytearray(struct.pack(
                ">IHHIHH", 0, 1, 2, 144 * 65536, 1, 2))):
            self.assertEqual(flatten_outputs._parse_resolution_info_resource(resource),
                             144 if isinstance(resource, bytearray) else 300)

    def test_load_flattened_image_uses_source_dpi_hint_when_metadata_missing(self) -> None:
        fake_psd = _FakePSD(
            size=(100, 100),
            layers=[_FakeLayer((0, 0, 50, 50))],
            resources=_FakeResources(None),
            image=_FakeImage(info={}),
        )

        class _PSDImage:
            @staticmethod
            def open(_path):
                return fake_psd

        with patch.dict(sys.modules, {"psd_tools": types.SimpleNamespace(PSDImage=_PSDImage)}, clear=False):
            image, _icc, source_dpi, warnings = flatten_outputs._load_flattened_image(
                Path("dummy.psd"), source_dpi_hint=900
            )

        self.assertIs(image, fake_psd._image)
        self.assertEqual(source_dpi, 900)
        self.assertEqual(fake_psd.last_viewport, None)
        self.assertEqual(warnings, [])

    def test_psd_composite_errors_keep_their_stage_and_original_cause(self) -> None:
        class _FailingPSD(_FakePSD):
            def composite(self, **_kwargs):
                raise TypeError("int is not subscriptable")

        fake_psd = _FailingPSD()

        class _PSDImage:
            @staticmethod
            def open(_path):
                return fake_psd

        with patch.dict(sys.modules, {"psd_tools": types.SimpleNamespace(PSDImage=_PSDImage)}, clear=False):
            with self.assertRaises(flatten_outputs.FlattenExportError) as ctx:
                flatten_outputs._load_flattened_image(Path("dummy.psd"))

        self.assertEqual(ctx.exception.failed_stage, "psd_render")
        self.assertIsInstance(ctx.exception.__cause__, TypeError)
        self.assertEqual(str(ctx.exception), "int is not subscriptable")

    def test_load_flattened_image_applies_visible_hue_saturation_adjustment(self) -> None:
        tag_key = "hue2"
        color_image = Image.new("RGB", (8, 8), (255, 0, 0))
        color_image.info["dpi"] = (300, 300)
        fake_psd = _FakePSD(
            size=(8, 8),
            layers=[_FakeAdjustmentLayer(tag_key=tag_key, master=(0, -100, 0), visible=True)],
            resources=_FakeResources(None),
            image=color_image,
        )

        class _PSDImage:
            @staticmethod
            def open(_path):
                return fake_psd

        fake_tag_module = types.SimpleNamespace(Tag=types.SimpleNamespace(HUE_SATURATION=tag_key))

        with patch.dict(
            sys.modules,
            {
                "psd_tools": types.SimpleNamespace(PSDImage=_PSDImage),
                "psd_tools.constants": fake_tag_module,
            },
            clear=False,
        ):
            image, _icc, source_dpi, warnings = flatten_outputs._load_flattened_image(Path("dummy.psd"))

        r, g, b = image.convert("RGB").getpixel((0, 0))
        self.assertAlmostEqual(r, g, delta=1)
        self.assertAlmostEqual(g, b, delta=1)
        self.assertGreaterEqual(r, 126)
        self.assertLessEqual(r, 128)
        self.assertEqual(source_dpi, 300)
        self.assertTrue(any("hue/saturation" in msg.lower() for msg in warnings))
        self.assertTrue(any("hsl-style full desaturation" in msg.lower() for msg in warnings))

    def test_load_flattened_image_clamps_canvas_when_bounds_exceed_canvas(self) -> None:
        fake_psd = _FakePSD(
            size=(100, 100),
            layers=[_FakeLayer((0, 0, 140, 120))],
            resources=_FakeResources(None),
            image=_FakeImage(info={"dpi": (900, 900)}),
        )

        class _PSDImage:
            @staticmethod
            def open(_path):
                return fake_psd

        with patch.dict(sys.modules, {"psd_tools": types.SimpleNamespace(PSDImage=_PSDImage)}, clear=False):
            _image, _icc, source_dpi, warnings = flatten_outputs._load_flattened_image(Path("dummy.psd"))

        self.assertEqual(source_dpi, 900)
        self.assertEqual(fake_psd.last_viewport, None)
        self.assertTrue(any("clamped to canvas" in msg for msg in warnings))

    def test_export_flat_psd_uses_suffix_naming(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_base = root / "sample"
            source_image = Image.new("RGB", (8, 8), (10, 20, 30))
            source_image.info["dpi"] = (300, 300)

            captured = {"mode": None}

            class _FlatPsdDocument:
                def __init__(self, image):
                    captured["mode"] = image.mode
                    self._record = types.SimpleNamespace(image_resources={})

                def save(self, path):
                    Path(path).write_bytes(b"flatpsd")

            class _PSDImage:
                @staticmethod
                def frompil(image):
                    return _FlatPsdDocument(image)

            with patch("clip_converter.flatten_outputs._load_flattened_image", return_value=(source_image, None, 300, [])), patch.dict(
                sys.modules,
                {"psd_tools": types.SimpleNamespace(PSDImage=_PSDImage),
                 "psd_tools.constants": types.SimpleNamespace(
                     Resource=types.SimpleNamespace(ICC_PROFILE=1039, RESOLUTION_INFO=1005)),
                 "psd_tools.psd.image_resources": types.SimpleNamespace(
                     ImageResource=lambda **kwargs: kwargs)},
                clear=False,
            ):
                results, warnings = flatten_outputs.export_flattened_formats(
                    psd_path=Path("dummy.psd"),
                    output_base=output_base,
                    formats=["flat_psd"],
                    jpeg_quality=90,
                    dpi=300,
                    use_source_dpi=False,
                    overwrite=True,
                    source_dpi_hint=None,
                )

            self.assertEqual(warnings, [])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].format, "flat_psd")
            self.assertTrue(results[0].path.endswith("sample_flat.psd"))
            self.assertTrue(Path(results[0].path).exists())
            self.assertEqual(captured["mode"], "RGB")

    def test_flatten_failure_keeps_prior_output_and_reports_completed_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_base = root / "drawing.final"
            existing_jpeg = root / "drawing.final.jpeg"
            existing_jpeg.write_bytes(b"previous-good-file")

            class _Image:
                mode = "RGB"
                info = {}

                def save(self, path, format, **_kwargs):
                    if format == "JPEG":
                        raise RuntimeError("simulated JPEG encoder failure")
                    Path(path).write_bytes(b"new-png")

            with patch(
                "clip_converter.flatten_outputs._load_flattened_image",
                return_value=(_Image(), None, None, []),
            ):
                with self.assertRaises(flatten_outputs.FlattenExportError) as ctx:
                    flatten_outputs.export_flattened_formats(
                        psd_path=Path("dummy.psd"),
                        output_base=output_base,
                        formats=["png", "jpeg"],
                        jpeg_quality=90,
                        dpi=300,
                        use_source_dpi=False,
                        overwrite=True,
                    )

            self.assertEqual(ctx.exception.partial_results[0].format, "png")
            self.assertEqual((root / "drawing.final.png").read_bytes(), b"new-png")
            self.assertEqual(existing_jpeg.read_bytes(), b"previous-good-file")
            self.assertEqual(list(root.glob(".*.tmp.*")), [])

    def test_cleanup_failure_is_attached_to_format_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_base = root / "drawing"

            class _Image:
                mode = "RGB"
                info = {}

                def save(self, path, format, **_kwargs):
                    Path(path).write_bytes(b"partial")
                    raise RuntimeError("simulated encoder failure")

            with patch(
                "clip_converter.flatten_outputs._load_flattened_image",
                return_value=(_Image(), None, None, []),
            ), patch("clip_converter.flatten_outputs.Path.unlink", side_effect=PermissionError("locked")):
                with self.assertRaises(flatten_outputs.FlattenExportError) as ctx:
                    flatten_outputs.export_flattened_formats(
                        psd_path=Path("dummy.psd"), output_base=output_base, formats=["jpeg"],
                        jpeg_quality=90, dpi=300, use_source_dpi=False, overwrite=True,
                    )
            self.assertIn("could not be removed", ctx.exception.cleanup_error)
            self.assertTrue(any("could not be removed" in item for item in ctx.exception.warnings))


if __name__ == "__main__":
    unittest.main()
