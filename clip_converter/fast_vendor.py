"""Run the vendored clip_to_psd converter with a compiled PackBits encoder.

The vendored source file is not changed. Its pure-Python ``rle_compress`` took
about 90% of layered PSD conversion time; psd-tools (already a dependency)
ships a compiled PackBits encoder. The encoder may choose different (equally
valid) byte sequences, but every channel decodes to the same pixels. When the
compiled encoder is unavailable, the vendored function is kept.
"""
import sys
from pathlib import Path


def compiled_rle_compress(original):
    """Return a drop-in for the vendored ``rle_compress``, or None if unavailable."""
    try:
        from psd_tools.compression._rle import encode
    except ImportError:
        return None

    def rle_compress(line, n, max_seg, buf_dst):
        if max_seg != 128:
            return original(line, n, max_seg, buf_dst)
        if n <= 0:
            return 0
        data = encode(bytes(line[:n]))
        size = len(data)
        buf_dst[:size] = data
        return size

    return rle_compress


def install(namespace, wrap=None) -> bool:
    original = namespace.get("rle_compress")
    if not callable(original):
        return False
    fast = compiled_rle_compress(original)
    if fast is None:
        return False
    namespace["rle_compress"] = wrap(fast) if wrap is not None else fast
    return True


def run(code, script: Path, namespace: dict, wrap=None) -> None:
    """Execute compiled converter code, swap in the encoder, then call its main()."""
    namespace.update({"__name__": "clip_to_psd_vendor", "__file__": str(script)})
    previous_path = list(sys.path)
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        exec(code, namespace)
        install(namespace, wrap)
        main = namespace.get("main")
        if callable(main):
            main()
    finally:
        sys.path[:] = previous_path


def main():
    script = Path(sys.argv[1])
    sys.argv = [str(script)] + sys.argv[2:]
    run(compile(script.read_text(encoding="utf-8"), str(script), "exec"), script, {})


if __name__ == "__main__":
    main()
