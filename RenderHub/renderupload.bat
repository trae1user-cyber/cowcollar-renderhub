@echo off
rem renderupload - send the current CowCollar_v3 model to Render and reload it.
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.12 and try again.
  exit /b 1
)
python tools\upload_model.py %*
exit /b %errorlevel%
