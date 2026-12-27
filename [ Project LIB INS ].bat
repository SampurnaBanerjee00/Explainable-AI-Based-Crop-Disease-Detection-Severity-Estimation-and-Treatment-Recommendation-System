@echo off
setlocal EnableDelayedExpansion
title [ Project LIB INS ] - Automatic Setup
cd /d "%~dp0"

echo ============================================================
echo   CropCare AI - Automatic Requirements ^& Project Setup
echo ============================================================
echo.

rem Enable Windows Long Path support to avoid long-path DLL load errors
reg add "HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f >nul 2>&1

call :ensure_files

echo [1/6] Checking Python 3.11 (64-bit)...
set "PYEXE="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.11 -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PYEXE=py -3.11"
)
if not defined PYEXE (
    python -c "import sys; assert sys.version_info[:2] == (3, 11)" >nul 2>nul
    if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
    echo Python 3.11 not found. Installing Python 3.11 automatically...
    where winget >nul 2>nul
    if not errorlevel 1 (
        winget install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements >nul 2>&1
    )
    where py >nul 2>nul
    if errorlevel 1 (
        echo Downloading the official Python 3.11 installer...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "$f = Join-Path $env:TEMP 'python-3.11.9-amd64.exe'; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile $f; Start-Process -FilePath $f -ArgumentList '/quiet','InstallAllUsers=0','PrependPath=1','Include_pip=1' -Wait"
    )
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%ProgramFiles%\Python311;%ProgramFiles%\Python311\Scripts;%PATH%"
    py -3.11 -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PYEXE=py -3.11"
)
if not defined PYEXE (
    echo.
    echo ERROR: Could not install or detect Python 3.11.
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/release/python-3119/
    echo tick "Add Python to PATH", then run this file again.
    pause
    exit /b 1
)
echo Using: %PYEXE%
echo.

echo [2/6] Creating virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    %PYEXE% -m venv ".venv"
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
)
set "VPY=.venv\Scripts\python.exe"
echo.

echo [3/6] Upgrading pip...
"%VPY%" -m pip install --upgrade pip --quiet
if errorlevel 1 (
    echo WARNING: pip upgrade failed, continuing anyway.
)
echo.

echo [4/6] Installing all required Python libraries...
"%VPY%" -m pip install -r "requirements.txt"
if errorlevel 1 (
    echo Pinned versions failed; retrying with latest compatible versions...
    "%VPY%" -m pip install streamlit tensorflow opencv-python pillow numpy scikit-learn matplotlib seaborn
    if errorlevel 1 (
        echo ERROR: Failed to install Python libraries. Check your internet connection.
        pause
        exit /b 1
    )
)
echo.

echo [5/6] Verifying installation...
"%VPY%" -c "import streamlit, tensorflow, cv2, PIL, numpy, sklearn, matplotlib, seaborn; print('All libraries imported successfully.')"
if errorlevel 1 (
    echo ERROR: Library import verification failed.
    pause
    exit /b 1
)
if not exist "best_model_mobilenetv2.h5" (
    echo WARNING: best_model_mobilenetv2.h5 is missing; run train.py to create it.
)
echo.

echo [6/6] Checking project files...
if not exist "app.py" (
    echo ERROR: app.py not found in this folder.
    pause
    exit /b 1
)
echo.
echo ============================================================
echo   SETUP COMPLETE - Everything is ready to run!
echo   Double-click DDSEATRS.bat to start CropCare AI.
echo ============================================================
if /i not "%~1"=="--no-pause" pause
exit /b 0

:ensure_files
if not exist "requirements.txt" (
    echo Creating requirements.txt...
    >"requirements.txt" echo streamlit==1.68.0
    >>"requirements.txt" echo tensorflow==2.21.0
    >>"requirements.txt" echo opencv-python==5.1.0.95
    >>"requirements.txt" echo pillow==12.3.0
    >>"requirements.txt" echo numpy==2.4.6
    >>"requirements.txt" echo scikit-learn==1.9.1
    >>"requirements.txt" echo matplotlib==3.11.2
    >>"requirements.txt" echo seaborn==0.13.2
)
if not exist ".streamlit" mkdir ".streamlit"
if not exist ".streamlit\config.toml" (
    echo Creating .streamlit\config.toml...
    >".streamlit\config.toml" echo [theme]
    >>".streamlit\config.toml" echo base = "light"
    >>".streamlit\config.toml" echo primaryColor = "#1f8f5f"
    >>".streamlit\config.toml" echo backgroundColor = "#f4fbf6"
    >>".streamlit\config.toml" echo secondaryBackgroundColor = "#ffffff"
    >>".streamlit\config.toml" echo textColor = "#163328"
    >>".streamlit\config.toml" echo font = "sans serif"
    >>".streamlit\config.toml" echo.
    >>".streamlit\config.toml" echo [browser]
    >>".streamlit\config.toml" echo gatherUsageStats = false
)
exit /b 0
