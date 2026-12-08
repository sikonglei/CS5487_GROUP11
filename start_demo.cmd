@echo off
setlocal
cd /d "%~dp0"
set "TEMP=%~dp0temp"
set "TMP=%TEMP%"
set "JOBLIB_TEMP_FOLDER=%TEMP%"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%TEMP%" mkdir "%TEMP%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" demo.py
) else (
    echo Python environment missing. Follow README.md to create .venv first.
    pause
    exit /b 1
)
if errorlevel 1 (
    echo Could not start the demo. Follow the environment setup in README.md.
    pause
)

