@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "URL=http://127.0.0.1:8135"
set "HEALTH=%URL%/api/health"
set "PYTHON=%SCRIPT_DIR%.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

REM If the server is already running, just open the browser and exit.
powershell -NoProfile -Command "$ErrorActionPreference='SilentlyContinue'; try { Invoke-WebRequest -UseBasicParsing '%HEALTH%' -TimeoutSec 1 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 (
  echo Server already running at %URL%
  start "" "%URL%"
  endlocal
  exit /b 0
)

"%PYTHON%" "%SCRIPT_DIR%run.py" web --host 127.0.0.1 --port 8135
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo Multi-Exporter could not start. See the error above.
  pause
)
endlocal & exit /b %EXIT_CODE%
