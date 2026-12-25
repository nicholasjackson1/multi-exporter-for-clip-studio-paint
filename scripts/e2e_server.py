"""Test server for the Playwright dashboard checks (port 8136).

Everything it writes (job logs, settings, browse memory, retention) goes to
scripts/e2e-work so a test run never touches the real app data.
    .venv\\Scripts\\python.exe scripts\\e2e_server.py
"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import web_app  # noqa: E402
from clip_converter.app_settings import AppSettingsStore  # noqa: E402
from clip_converter.browse_state import BrowseLocationStore  # noqa: E402

WORK = APP / "scripts" / "e2e-work"
(WORK / "logs").mkdir(parents=True, exist_ok=True)
web_app.DEFAULT_LOG_DIR = web_app.BUILTIN_LOG_DIR = (WORK / "logs").resolve()
web_app.APP_SETTINGS_PATH = WORK / "settings.json"
web_app.app_settings = AppSettingsStore(web_app.APP_SETTINGS_PATH)
web_app.browse_locations = BrowseLocationStore(WORK / "browse_locations.json")
web_app.RETENTION_SETTINGS_PATH = WORK / "retention.json"
web_app.apply_startup_settings()
web_app.create_app().run(host="127.0.0.1", port=8136)
