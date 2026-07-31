@echo off
REM One-click launcher for the blade comparison GUI (SAM2 segmentation).
REM Double-click this file to run gui.py without opening a terminal yourself.

chcp 65001 >nul
setlocal
cd /d "%~dp0"

call "%~dp0_find_sam2_python.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

echo Using Python: %PYTHON_EXE%
echo Starting Blade Inspector GUI (SAM2)...
echo.

"%PYTHON_EXE%" gui.py

if errorlevel 1 (
    echo.
    echo [ERROR] The program exited with an error. See messages above.
    pause
)

endlocal
