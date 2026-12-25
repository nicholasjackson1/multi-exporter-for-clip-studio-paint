@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv || goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements-desktop.txt || goto :failed
".venv\Scripts\python.exe" -m PyInstaller --noconfirm packaging\clip-exporter.spec || goto :failed
echo.
echo Built: "%~dp0dist\Multi-Exporter for Clip Studio Paint\Multi-Exporter for Clip Studio Paint.exe"
pause
exit /b 0
:failed
echo The build failed. See the error above.
pause
exit /b 1
