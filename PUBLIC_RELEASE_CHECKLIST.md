# Public release checklist

This copy is prepared as a standalone local project, but it is not yet cleared for public release.

- [x] The project uses the MIT License (`LICENSE`). The vendored converter has its own MIT license.
- [ ] Confirm the project name, icon/branding, and public description are acceptable for release. The name Clip Studio Paint is used only to describe file compatibility; the project is not affiliated with Celsys.
- [ ] Review every file staged for the first public commit. Keep `logs/`, real `.clip`/PSD/PSB artwork, `tests/local_samples.json`, `.venv/`, local exports, and user-profile state private.
- [x] Run the tests on a fresh environment (also done by the GitHub workflow). The optional sample integration test requires local artwork and should not be configured with committed personal paths.
- [x] Review upstream notices in `THIRD_PARTY_NOTICES.md` and `vendor/clip_to_psd/LICENSE`.
- [ ] Do not add the former `Design/grid` commercial package unless its licensing terms are changed to permit redistribution. It is intentionally omitted from this standalone copy and is not loaded by the app.
- [x] Keep personal details (names, emails, private paths) out of files and commit history.
- [ ] Change the GitHub repository to public only after the license and file review are complete.
