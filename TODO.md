# To-do

## Color fidelity

- [x] **Color Balance** (shadows, midtones, highlights, preserve luminosity on and off) is calibrated to
  native Clip Studio output: all 59 calibration tiles are within 1 code value (2026-10-17).
- [x] **Layered PSD: Hue/Saturation/Luminosity and Gradient Map** are baked into pixel layers named
  "... (baked)" (2026-10-17); hidden ones are written as before. Photoshop open-check
  passed 2026-10-18.
- [x] **Full-resolution merged image in the layered PSD** (the render on white; 2026-10-17).
- [x] Layer borders match Clip Studio Paint exports of a test chart (2026-12-24).
- [ ] Watercolor edge and Tone effects are left out with a warning; check text and vector layers against Clip
  Studio exports.

## Performance

- [x] Layered PSD compression uses psd-tools' compiled PackBits encoder (`clip_converter/fast_vendor.py`);
  identical pixels, not byte-identical files (approved 2026-10-17). Render tiles run on threads; the
  large-file safeguard is memory-based. Ideas not done yet: run layered PSD and render of one file at the same
  time; crop compositing to each layer's covered area (~14%).

## App

- [x] Desktop app (.exe): pywebview + PyInstaller; see `DESKTOP_APP.md`.
- Code signing: decided against paid signing (2026-12-24). Free signing for open source projects may be possible once the repository is public.
- [ ] Installer for the desktop app.
- [x] Drag-and-drop in the app window, and an Exports folder inside the source folder (2026-12-24).

## Release

- [ ] Finish `PUBLIC_RELEASE_CHECKLIST.md` (license, file review, visibility).

## Checks to run after renderer changes

- `python scripts/check_native_fidelity.py --baseline <baseline.json>` compares the renderer with Clip
  Studio's own exports (folders listed in the git-ignored `tests/local_samples.json`).
