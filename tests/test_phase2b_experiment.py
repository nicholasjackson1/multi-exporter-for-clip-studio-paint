"""Generated-only prototype isolation, numerical ownership and safety checks."""
import importlib
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / "scripts/experimental_phase2b")]
from prototype import activate
from clip_converter import flatten_outputs as exports


class Phase2BExperimentTests(unittest.TestCase):
    def test_activation_restores_after_exception_and_pin_mismatch_falls_back(self):
        module = importlib.import_module("psd_tools.composite.composite")
        original = module.Compositor._apply_source
        with self.assertRaisesRegex(RuntimeError, "controlled"):
            with activate() as state:
                self.assertTrue(state["active"])
                self.assertIsNot(module.Compositor._apply_source, original)
                raise RuntimeError("controlled")
        self.assertIs(module.Compositor._apply_source, original)
        with activate(expected_sha256="wrong") as state:
            self.assertFalse(state["active"])
            self.assertEqual(state["reason"], "pin_or_source_mismatch_fallback")
            self.assertIs(module.Compositor._apply_source, original)

    def test_owned_divide_clip_preserves_bits_and_inputs(self):
        from psd_tools.composite import utils
        a = np.array([[-2, -0., 0., .5, 1., 2., np.inf, -np.inf, np.nan]],dtype=np.float32)
        for divisor in [np.ones_like(a), np.zeros_like(a), np.full_like(a,.3)]:
            original = a.copy()
            expected = utils.clip(utils.divide(a, divisor))
            owned = utils.divide(a, divisor)
            self.assertTrue(owned.flags.owndata)
            self.assertFalse(np.shares_memory(owned,a))
            self.assertFalse(np.shares_memory(owned,divisor))
            np.clip(owned,0.0,1.0,out=owned)
            np.testing.assert_array_equal(owned.view(np.uint32),expected.view(np.uint32))
            np.testing.assert_array_equal(a.view(np.uint32),original.view(np.uint32))

    def test_compositor_shared_backdrop_inputs_unchanged(self):
        module = importlib.import_module("psd_tools.composite.composite")
        from psd_tools.constants import BlendMode
        for blend in [BlendMode.NORMAL, BlendMode.MULTIPLY, BlendMode.SCREEN]:
            baseline = None
            for enabled in [False,True]:
                color = np.full((8,8,3),.3,dtype=np.float32)
                alpha = np.full((8,8,1),.4,dtype=np.float32)
                saved_color, saved_alpha = color.copy(),alpha.copy()
                with activate(enabled):
                    compositor=module.Compositor((0,0,8,8),color,alpha)
                    compositor._apply_source(color,alpha,alpha,blend)
                    actual=tuple(a.copy() for a in compositor.finish())
                np.testing.assert_array_equal(color,saved_color)
                np.testing.assert_array_equal(alpha,saved_alpha)
                if baseline is None: baseline=actual
                else:
                    for expected,value in zip(baseline,actual):
                        np.testing.assert_array_equal(value.view(np.uint32),expected.view(np.uint32))

    def test_renderer_failure_and_supported_cancellation_preserve_outputs(self):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        module=importlib.import_module("psd_tools.composite.composite")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            source=root/"generated.psd"
            document=PSDImage.new("RGBA",(8,8))
            PixelLayer.frompil(Image.new("RGBA",(8,8),(40,80,120,100)),document,name="generated")
            document.save(source)
            target=root/"output.png"
            target.write_bytes(b"old destination")
            with activate(),patch.object(module.Compositor,"_apply_source",side_effect=RuntimeError("controlled render failure")):
                with self.assertRaises(exports.FlattenExportError):
                    exports.export_flattened_formats(source,root/"output",["png"],90,300,False,True)
            self.assertEqual(target.read_bytes(),b"old destination")
            self.assertEqual(list(root.glob(".*.tmp*")),[])
            event=threading.Event(); event.set()
            with activate():
                with self.assertRaises(exports.FlattenCanceledError):
                    exports.export_flattened_formats(source,root/"output",["png"],90,300,False,True,cancel_event=event)
            self.assertEqual(target.read_bytes(),b"old destination")

    def test_phase2a_safety_contract_with_experiment_active(self):
        from test_phase2a import Phase2ATests
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Phase2ATests)
        result=unittest.TestResult()
        with activate(): suite.run(result)
        self.assertEqual(result.testsRun,13)
        self.assertEqual(result.failures+result.errors,[])

    def test_cancellation_requested_during_render_discards_result(self):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        module=importlib.import_module("psd_tools.composite.composite")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/"generated.psd"
            document=PSDImage.new("RGBA",(8,8))
            PixelLayer.frompil(Image.new("RGBA",(8,8),(40,80,120,100)),document,name="generated")
            document.save(source)
            target=root/"output.png"; target.write_bytes(b"previous output")
            event=threading.Event()
            with activate():
                method=module.Compositor._apply_source
                def request_cancel(self,*args,**kwargs):
                    event.set()
                    return method(self,*args,**kwargs)
                with patch.object(module.Compositor,"_apply_source",request_cancel):
                    with self.assertRaises(exports.FlattenCanceledError):
                        exports.export_flattened_formats(source,root/"output",["png"],90,300,False,True,cancel_event=event)
            self.assertEqual(target.read_bytes(),b"previous output")
            self.assertEqual(list(root.glob(".*.tmp*")),[])

    def test_source_pin_fallback_can_complete_same_export(self):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/"generated.psd"
            document=PSDImage.new("RGBA",(8,8))
            PixelLayer.frompil(Image.new("RGBA",(8,8),(40,80,120,100)),document,name="generated")
            document.save(source)
            exports.export_flattened_formats(source,root/"baseline",["png"],90,300,False,False)
            with activate(expected_sha256="wrong") as state:
                exports.export_flattened_formats(source,root/"fallback",["png"],90,300,False,False)
                self.assertFalse(state["active"])
            self.assertEqual((root/"baseline.png").read_bytes(),(root/"fallback.png").read_bytes())

    def test_fixture_preparation_refuses_unknown_origin_and_existing_files(self):
        import json
        from run_experiment import add_fixtures
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); manifest=root/"manifest.json"
            manifest.write_text(json.dumps({"origin":"production_artwork"}))
            with self.assertRaises(ValueError): add_fixtures(root)
            manifest.write_text(json.dumps({"origin":"generated_psd_components_only"}))
            sentinel=root/"groups_adjustment.psd"; sentinel.write_bytes(b"preserve")
            with self.assertRaises(FileExistsError): add_fixtures(root)
            self.assertEqual(sentinel.read_bytes(),b"preserve")

    def test_opt_in_probe_restores_tracing_on_failure(self):
        import tracemalloc
        from allocation_probe import AllocationProbe
        module=importlib.import_module("psd_tools.composite.composite")
        previous=sys.gettrace()
        if previous is not None or tracemalloc.is_tracing():
            self.skipTest("External tracing already enabled")
        probe=AllocationProbe(Path(module.__file__).parent,limit=2)
        with self.assertRaisesRegex(RuntimeError,"controlled"):
            with probe:
                raise RuntimeError("controlled")
        self.assertIs(sys.gettrace(),previous)
        self.assertFalse(tracemalloc.is_tracing())
        self.assertLessEqual(probe.result()["tracked_buffers"],2)


if __name__=="__main__":
    unittest.main()
