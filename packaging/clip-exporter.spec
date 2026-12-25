# PyInstaller build: python -m PyInstaller --noconfirm packaging/clip-exporter.spec
# Output: dist/Multi-Exporter for Clip Studio Paint/
import importlib.metadata
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata

ROOT = Path(SPECPATH).parent
NAME = "Multi-Exporter for Clip Studio Paint"

datas = [
    (str(ROOT / "static"), "static"),
    (str(ROOT / "vendor" / "clip_to_psd"), "vendor/clip_to_psd"),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "licenses"),
    (str(ROOT / "vendor" / "clip_to_psd" / "LICENSE"), "licenses/clip_to_psd"),
    (str(ROOT / "packaging" / "licenses" / "WebView2-LICENSE.txt"), "licenses/webview2"),
]
if (ROOT / "LICENSE").is_file():
    datas.append((str(ROOT / "LICENSE"), "licenses"))

python_license = Path(sys.base_prefix) / "LICENSE.txt"
if python_license.is_file():
    datas.append((str(python_license), "licenses/python"))

# Versions are read at run time (Diagnostics and export records).
for name in ("Flask", "Pillow", "psd-tools", "scipy", "numpy"):
    datas += copy_metadata(name)

# Ship the license of every installed dependency of the app.
def dependencies(names):
    seen, queue = {}, list(names)
    while queue:
        name = queue.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        seen[key] = dist
        queue += [re.match(r"[A-Za-z0-9._-]+", item).group(0) for item in dist.requires or [] if "extra ==" not in item]
    return seen

for key, dist in dependencies(["Flask", "Pillow", "psd-tools", "pywebview", "scipy", "scikit-image", "aggdraw"]).items():
    for item in dist.files or []:
        if re.match(r"(licen[cs]e|copying|notice)", item.name, re.I) and ".dist-info" in str(item):
            datas.append((str(dist.locate_file(item)), f"licenses/{key}"))

analysis = Analysis(
    [str(ROOT / "desktop.py")],
    pathex=[str(ROOT)],
    datas=datas,
    # The vendored converter is run from its source file, so its imports are not detected.
    hiddenimports=["argparse", "itertools", "json", "mmap", "sqlite3", "traceback", "zlib", "PIL.Image",
                   "psd_tools.compression._rle", "tkinter", "tkinter.filedialog",
                   "clip_converter.fast_vendor", "clip_converter.native_picker"],
    excludes=["matplotlib", "IPython", "pytest", "PyQt5", "PyQt6", "PySide2", "PySide6"],
)
pyz = PYZ(analysis.pure)
icon = str(ROOT / "packaging" / "app.ico")
window = EXE(pyz, analysis.scripts, exclude_binaries=True, name=NAME, console=False, icon=icon, upx=False)
console = EXE(pyz, analysis.scripts, exclude_binaries=True, name="clip-exporter-cli", console=True, icon=icon, upx=False)
COLLECT(window, console, analysis.binaries, analysis.datas, name=NAME, upx=False)
