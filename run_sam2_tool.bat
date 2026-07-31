@echo off
REM One-click launcher for the SAM2 click-to-segment tool.
REM Double-click this file to run sam2_tool.py without opening a terminal yourself.

chcp 65001 >nul
setlocal
cd /d "%~dp0"

call "%~dp0_find_sam2_python.bat"
if errorlevel 1 (
    pause
    exit /b 1
)

echo Using Python: %PYTHON_EXE%
echo Starting SAM2 Click-to-Segment Tool...
echo.

"%PYTHON_EXE%" sam2_tool.py

if errorlevel 1 (
    echo.
    echo [ERROR] The program exited with an error. See messages above.
    pause
)

endlocal
