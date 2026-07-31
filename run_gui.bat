@echo off
REM One-click launcher for the ceramic blade edge inspection GUI.
REM Double-click this file to run gui.py without opening a terminal yourself.

chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PYTHON_EXE=python"

REM Check if the default "python" has the required packages installed.
"!PYTHON_EXE!" -c "import cv2, numpy, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
    REM Fall back to a common Anaconda install path if present.
    if exist "%USERPROFILE%\anaconda3\python.exe" (
        set "PYTHON_EXE=%USERPROFILE%\anaconda3\python.exe"
    )
)

"!PYTHON_EXE!" -c "import cv2, numpy, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Could not find a Python environment with opencv-python / numpy / matplotlib / Pillow installed.
    echo Please install dependencies first:
    echo     pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Using Python: !PYTHON_EXE!
echo Starting Blade Edge Inspector GUI...
echo.

"!PYTHON_EXE!" gui.py

if errorlevel 1 (
    echo.
    echo [ERROR] The program exited with an error. See messages above.
    pause
)

endlocal
