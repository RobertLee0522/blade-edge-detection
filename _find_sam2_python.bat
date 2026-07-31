@echo off
REM Shared helper: locate a Python interpreter that has the sam2 package installed.
REM Sets PYTHON_EXE on success; exits with code 1 (and prints guidance) on failure.
REM Call with:  call "%~dp0_find_sam2_python.bat" || exit /b 1

set "PYTHON_EXE="

REM 1) Explicit override via environment variable
if defined SAM2_PYTHON (
    if exist "%SAM2_PYTHON%" set "PYTHON_EXE=%SAM2_PYTHON%"
)

REM 2) Common conda env locations for an env literally named "sam2"
if not defined PYTHON_EXE (
    if exist "%USERPROFILE%\anaconda3\envs\sam2\python.exe" set "PYTHON_EXE=%USERPROFILE%\anaconda3\envs\sam2\python.exe"
)
if not defined PYTHON_EXE (
    if exist "%USERPROFILE%\miniconda3\envs\sam2\python.exe" set "PYTHON_EXE=%USERPROFILE%\miniconda3\envs\sam2\python.exe"
)
if not defined PYTHON_EXE (
    if exist "%LOCALAPPDATA%\anaconda3\envs\sam2\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\anaconda3\envs\sam2\python.exe"
)

REM 3) Fall back to whatever "python" is on PATH
if not defined PYTHON_EXE set "PYTHON_EXE=python"

REM Verify the interpreter can actually import sam2 (and the rest of the stack)
"%PYTHON_EXE%" -c "import sam2, torch, cv2, numpy, matplotlib, PIL" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Could not find a Python environment with the SAM2 stack installed.
    echo.
    echo This project needs the "sam2" conda environment:
    echo     Python 3.10 + torch 2.5.x ^(CUDA^) + the sam2 package
    echo.
    echo Fixes:
    echo   - Activate it first:            conda activate sam2
    echo   - Or point SAM2_PYTHON at it:   set SAM2_PYTHON=C:\path\to\envs\sam2\python.exe
    echo.
    exit /b 1
)

exit /b 0
