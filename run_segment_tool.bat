@echo off
REM One-click launcher for the click-to-segment tool (SAM-like point-click selection).
REM Double-click this file to run segment_click_tool.py without opening a terminal yourself.

chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PYTHON_EXE=python"

"!PYTHON_EXE!" -c "import cv2, numpy, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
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
echo Starting Click-to-Segment Tool...
echo.

"!PYTHON_EXE!" segment_click_tool.py

if errorlevel 1 (
    echo.
    echo [ERROR] The program exited with an error. See messages above.
    pause
)

endlocal
