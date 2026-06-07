@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=E:\anaconda\python.exe"

echo ==========================================
echo Bilibili Chinese Audio Web App
echo ==========================================
echo Workspace: %CD%
echo Python: %PYTHON_EXE%
echo.

if not exist "%PYTHON_EXE%" (
  echo ERROR: Python was not found at %PYTHON_EXE%
  echo Edit start_web_app.bat and set PYTHON_EXE to your Python path.
  pause
  exit /b 1
)

echo Checking dependencies...
"%PYTHON_EXE%" -c "import flask, yt_dlp, faster_whisper, deep_translator, edge_tts, imageio_ffmpeg; print('dependencies ok')"
if errorlevel 1 (
  echo.
  echo ERROR: Missing dependencies. Installing from requirements.txt...
  "%PYTHON_EXE%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo ERROR: Dependency installation failed.
    pause
    exit /b 1
  )
)

echo.
echo Starting service...
echo Open this on this computer:
echo   http://127.0.0.1:7860
echo.
echo Keep this window open while using the web app.
echo.

"%PYTHON_EXE%" -u web_app.py

echo.
echo Service stopped. If there is an error above, send it to Codex.
pause
