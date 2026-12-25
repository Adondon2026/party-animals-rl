@echo off
setlocal
cd /d "%~dp0"
if exist ".\.venv\Scripts\pythonw.exe" (
    start "" ".\.venv\Scripts\pythonw.exe" scripts\overlay.py %*
    exit /b
)
".\.venv\Scripts\python.exe" scripts\overlay.py %*
if errorlevel 1 pause
