"""Check a PyInstaller build: python scripts/check_packaged_app.py "dist/Multi-Exporter for Clip Studio Paint"

Uses a generated .clip file and a temporary user profile; needs the test dependencies.
"""
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from clip_fixtures import L, build_clip  # noqa: E402

FORMATS = "psd,flat_psd,png,tiff,jpeg,pdf"


def wait_for_health(url, process, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"FAIL the program exited early with code {process.returncode}")
        try:
            with urlopen(url + "/api/health", timeout=2) as response:
                if json.load(response).get("service") == "clip-converter":
                    return
        except OSError:
            time.sleep(0.25)
    raise SystemExit(f"FAIL no answer from {url}")


def main():
    dist = Path(sys.argv[1]).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    cli = dist / f"clip-exporter-cli{suffix}"
    window = dist / f"Multi-Exporter for Clip Studio Paint{suffix}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        env = {**os.environ, "LOCALAPPDATA": str(root / "profile")}
        pixels = np.zeros((200, 300, 4), np.uint8)
        pixels[..., 0], pixels[..., 3] = 200, 255
        preview = io.BytesIO()
        Image.fromarray(pixels).save(preview, "PNG")
        (root / "in").mkdir()
        build_clip(root / "in" / "art.clip", 300, 200, [L("paint", pixels)], preview=preview.getvalue())

        done = subprocess.run([str(cli), "convert", str(root / "in"), "--output", str(root / "out"),
                               "--formats", FORMATS], env=env, capture_output=True, text=True, timeout=180)
        print(done.stdout, done.stderr)
        names = sorted(path.name for path in (root / "out").iterdir() if path.suffix != ".json")
        assert done.returncode == 0, "conversion failed"
        assert names == ["art.jpeg", "art.pdf", "art.png", "art.psd", "art.tiff", "art_flat.psd"], names
        assert Image.open(root / "out" / "art.png").getpixel((5, 5))[:3] == (200, 0, 0)
        assert (root / "profile" / "ClipStudioMultiExporter" / "logs" / "jobs").is_dir(), "logs not in the profile"
        print("PASS all formats converted; logs are in the user profile")

        picker = subprocess.run([str(cli), "--clip-helper", "native_picker", "{}"], env=env,
                                capture_output=True, text=True, timeout=60)
        if importlib.util.find_spec("tkinter") is None:
            print("SKIP file dialogs: this Python has no tkinter to bundle")
        else:
            assert "unavailable" not in json.loads(picker.stdout), picker.stdout
            print("PASS file dialogs are bundled")

        url = "http://127.0.0.1:8136"
        server = subprocess.Popen([str(cli), "web", "--port", "8136"], env=env)
        try:
            wait_for_health(url, server)
            page = urlopen(url).read().decode("utf-8")
            assert "Multi-Exporter for Clip Studio Paint" in page
            assert b"--accent" in urlopen(url + "/static/darkroom.css").read()
            checks = json.load(urlopen(url + "/api/diagnostics"))["checks"]
            failed = [item for item in checks if item["status"] == "fail"]
            assert not failed, failed
        finally:
            server.kill()
            server.wait()
        print("PASS dashboard, styles and diagnostics")

        if os.name == "nt":
            app = subprocess.Popen([str(window)], env=env)
            try:
                wait_for_health("http://127.0.0.1:8135", app)
                time.sleep(5)
                assert app.poll() is None, "the window closed by itself"
                title = subprocess.run(["powershell", "-NoProfile", "-Command",
                                        f"(Get-Process -Id {app.pid}).MainWindowTitle"],
                                       capture_output=True, text=True).stdout.strip()
                print(f"Window title: {title!r}")
                assert title == "Multi-Exporter for Clip Studio Paint"
                assert (root / "profile" / "ClipStudioMultiExporter" / "webview").is_dir(), "opened without WebView2"
            finally:
                app.kill()
                app.wait()
            print("PASS desktop window")


if __name__ == "__main__":
    main()
