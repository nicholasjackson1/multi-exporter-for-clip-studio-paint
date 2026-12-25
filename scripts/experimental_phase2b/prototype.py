"""Generated-only, pinned, reversible experiment. No production imports/hooks."""
import hashlib
import importlib
import inspect
import textwrap
from contextlib import contextmanager
from pathlib import Path

PINNED_SHA256 = "6345ac7d514080959739fe5fc370aef75d1780acde01700d235e323e4b2d1476"  # with LF line endings
OLD = """        self._color = utils.clip(
            utils.divide(
                (1.0 - shape) * alpha_previous * self._color + color_t, self._alpha
            )
        )"""
NEW = """        owned_color = utils.divide(
            (1.0 - shape) * alpha_previous * self._color + color_t, self._alpha
        )
        np.clip(owned_color, 0.0, 1.0, out=owned_color)
        self._color = owned_color"""


@contextmanager
def activate(enabled=True, expected_sha256=PINNED_SHA256):
    module = importlib.import_module("psd_tools.composite.composite")
    original = module.Compositor._apply_source
    state = {"requested": enabled, "active": False, "reason": "baseline"}
    if enabled:
        import psd_tools
        digest = hashlib.sha256(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        source = inspect.getsource(original)
        if psd_tools.__version__ != "1.19.0" or digest != expected_sha256 or source.count(OLD) != 1:
            state["reason"] = "pin_or_source_mismatch_fallback"
        else:
            # Compile just the pinned method with the installed module's globals.
            # No file in site-packages is written. Only this process is affected.
            namespace = {}
            exec(compile(textwrap.dedent(source.replace(OLD, NEW)),
                "<phase2b-owned-division-clip>", "exec"), module.__dict__, namespace)
            module.Compositor._apply_source = namespace["_apply_source"]
            state.update(active=True, reason="generated_only_owned_division_clip")
    try:
        yield state
    finally:
        module.Compositor._apply_source = original
