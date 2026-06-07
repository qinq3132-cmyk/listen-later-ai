@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=E:\anaconda\python.exe"
set "APP_PORT=7860"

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

set "PORT_PIDS="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%APP_PORT% .*LISTENING"') do (
  echo !PORT_PIDS! | findstr /C:" %%P " >nul
  if errorlevel 1 set "PORT_PIDS=!PORT_PIDS! %%P "
)
if defined PORT_PIDS (
  echo.
  echo Port %APP_PORT% is already occupied by process IDs:%PORT_PIDS%
  echo If the browser still shows the old page, this is probably the old service.
  set /p "KILL_OLD=Stop this old service and start the new one? [Y/N] "
  if /i "!KILL_OLD!"=="Y" (
    for %%P in (!PORT_PIDS!) do (
      echo Stopping process %%P...
      taskkill /PID %%P /F
      if errorlevel 1 (
        echo.
        echo WARNING: Could not stop process %%P.
      )
    )
    timeout /t 2 /nobreak >nul
    netstat -ano | findstr /R /C:":%APP_PORT% .*LISTENING" >nul
    if not errorlevel 1 (
      echo.
      echo ERROR: Port %APP_PORT% is still occupied.
      echo Close the old command window manually, then run this bat again.
      pause
      exit /b 1
    )
  ) else (
    echo.
    echo Start cancelled. Close the old service or choose another port.
    pause
    exit /b 1
  )
)

echo.
echo Starting service...
echo Verifying Python will load the new web_app.py...
"%PYTHON_EXE%" -B -c "import web_app; print('Loaded:', web_app.__file__); print('Version:', getattr(web_app, 'APP_VERSION', 'missing')); print('Has /api/health:', any(str(rule) == '/api/health' for rule in web_app.app.url_map.iter_rules()))"
if errorlevel 1 (
  echo.
  echo ERROR: Could not import the current web_app.py.
  pause
  exit /b 1
)
echo.
echo Open this on this computer:
echo   http://127.0.0.1:%APP_PORT%
echo Check backend version:
echo   http://127.0.0.1:%APP_PORT%/api/health
echo.
echo Keep this window open while using the web app.
echo.

set "PORT=%APP_PORT%"
"%PYTHON_EXE%" -B -u web_app.py

echo.
echo Service stopped. If there is an error above, send it to Codex.
pause
