# Multi-Exporter for Clip Studio Paint

Export many Clip Studio Paint files at once. Choose your `.clip` files or a whole folder, pick the formats, and get layered PSD, flat PSD, PNG, TIFF, JPEG and PDF in one run.

**Unofficial.** This is an independent project. It is not made, endorsed or supported by Celsys, the maker of Clip Studio Paint.

![The export screen: source, output folder, preset and formats](docs/screenshot.png)

## What it does

- Converts single files or whole folders, and can keep your folder structure.
- Writes several formats from one file in one run.
- Reads the `.clip` file directly. Clip Studio Paint does not need to be open or installed.
- Keeps layers in the PSD, for editing in Photoshop and similar apps.
- Makes small JPEGs for email, up to a size you choose.
- Draws layer borders the way Clip Studio Paint does.
- Takes files and folders dropped anywhere on the window.
- Asks before it replaces files that already exist.
- Runs on your own computer. Your artwork is not uploaded.

## Download (Windows 10 and 11)

1. Open the **Releases** page of this repository and download the zip file.
2. Right-click the zip and choose **Extract All**.
3. Open the extracted folder and run **Multi-Exporter for Clip Studio Paint.exe**. Keep all the files in that folder together.

You do not need to install Python.

This is a free project, so the app has no paid code-signing certificate, and Windows does not recognize it:

- If you see "Windows protected your PC", choose **More info**, then **Run anyway**. Only do this if you downloaded the app from this repository's Releases page.
- On PCs with **Smart App Control** turned on, Windows may block the app completely. Please leave that protection on. You can [run it from source](#run-it-from-source) instead.

## Use it

1. **Source:** drop files or folders on the window, or use **Add files** and **Add folder**.
2. **Output:** choose where the exports go, or tick **Save in an Exports folder inside the source folder**.
3. **Preset and formats:** pick a preset, or tick the formats you want.
4. Press **Start export**.

When it finishes, open the results from **Finished files**. Warnings there tell you which files deserve a closer look.

## Known limits

This is a beta. Keep your `.clip` files as the originals, and compare the first few exports with Clip Studio Paint before you rely on it for finished work.

- **Closest to Clip Studio Paint:** normal and Overlay layers, Tone Curve and Color Balance have been matched against its own exports.
- **Approximate:** Levels, Brightness/Contrast, Hue/Saturation/Luminosity and Gradient Map. You get a warning when a file uses one.
- **Not exported:** the Watercolor edge and Tone effects, plus Posterize and Binarize adjustments. Animation and timelines are not supported.
- **Text and vector layers** are exported as pixels.
- **In the layered PSD,** borders become Photoshop strokes (layers below 100% opacity can look different), and Hue/Saturation/Luminosity and Gradient Map become pixel layers marked "(baked)", so they look right but can no longer be adjusted.
- **Very large paintings** need a lot of memory.

## Report a problem

Open an issue with your Clip Studio Paint version, the formats you chose and the message you saw. Check logs and screenshots for private folder names before you post them. Only attach artwork you are happy to make public.

## Run it from source

Needs Python 3.12 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run-web.bat
```

`build-exe.bat` builds the Windows app. The command line, color handling, presets, logs and other details are in [docs/TECHNICAL.md](docs/TECHNICAL.md).

## License

[MIT](LICENSE). You may use, change and share it, including commercially. It includes [clip_to_psd](https://github.com/dobrokot/clip_to_psd) by dobrokot, also MIT licensed. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for everything else.

Clip Studio Paint is a trademark of its owner. The name is used here only to say which files the app works with.
