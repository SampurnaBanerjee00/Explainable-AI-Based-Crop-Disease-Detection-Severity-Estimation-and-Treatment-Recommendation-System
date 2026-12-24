@echo off
setlocal
title DDSEATRS - CropCare AI Launcher
cd /d "%~dp0"

if not exist "app.py" (
    echo ERROR: app.py was not found in this folder.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo First launch detected. Running automatic setup...
    call "[ Project LIB INS ].bat" --no-pause
    if errorlevel 1 (
        echo Automatic setup failed. See messages above.
        pause
        exit /b 1
    )
)

set "PORT="
for %%P in (8501 8502 8503) do (
    if not defined PORT (
        netstat -ano | findstr /c:":%%P " | findstr /c:"LISTENING" >nul 2>nul
        if errorlevel 1 set "PORT=%%P"
    )
)
if not defined PORT set "PORT=8501"

echo.
echo Starting CropCare AI...
echo Open http://localhost:%PORT% in your browser if it does not open automatically.
echo Press Ctrl+C to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run "app.py" --server.port %PORT% --server.headless false
echo.
echo Streamlit has stopped.
pause
