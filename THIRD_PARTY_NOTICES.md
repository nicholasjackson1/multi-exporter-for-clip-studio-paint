# Third Party Notices

## Fonts

`static/fonts/` contains Archivo and JetBrains Mono, both under the SIL Open Font License 1.1
(`static/fonts/OFL-Archivo.txt`, `static/fonts/OFL-JetBrainsMono.txt`).

## Python packages

Installed from PyPI, not included in this repository. The packaged Windows app contains them;
their license files are in its `_internal/licenses` folder. The app also contains the Microsoft
WebView2 SDK libraries (`packaging/licenses/WebView2-LICENSE.txt`), which come with pywebview.

## dobrokot/clip_to_psd

This project vendors source from:
- Repository: https://github.com/dobrokot/clip_to_psd
- File: `vendor/clip_to_psd/clip_to_psd.py`
- License: MIT (full text included at `vendor/clip_to_psd/LICENSE`)

The upstream project remains the copyright holder for vendored files.

Local modifications (each marked `Multi-Exporter for Clip Studio Paint local patch` in the file):
- `--icc-profile FILE` option: embeds that ICC profile as image resource 1039.
- Borders on masked layers set "Layer Mask Hides Effects" when Clip Studio cuts them with the mask
  (`add_stroke_outline`).
- Color Balance adjustment layers are written as Curves mapping layers
  (`color_balance_tables_for_clip_filter`, `add_filter_layer_color_balance_as_curves`).