# Project instructions

This repository contains only the Multi-Exporter for Clip Studio Paint.

- Before UI work, read `DESIGN.md` and inspect `css/system.css` and `html/preview.html` if the project owner has supplied those files. Preserve the current app appearance unless a redesign is requested. Do not add third-party design assets to a public release without redistribution rights.
- Preserve the export pipeline, file path behavior, local-only server binding, job logs, and visible failure/results reporting unless the requested change requires otherwise.
- Keep local artwork, exports, job logs, machine-specific paths, and `tests/local_samples.json` out of commits.
- Run the focused tests and the converter suite after code changes.
