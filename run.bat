@echo off
rem Run the OCR pipeline with the correct conda env (ocr_env).
rem Usage: run.bat --image input\12-LZD-04\DSC03650.JPG
rem Image inputs use editable headers and original table layout by default.
rem PDF:   run.bat --pdf input\log.pdf
setlocal
set "PY=E:\conda_envs\ocr_env\python.exe"
if not exist "%PY%" (
    echo [ERROR] python not found: %PY%
    echo         the conda env may have been moved or deleted.
    pause
    exit /b 1
)
cd /d "%~dp0"
"%PY%" "%~dp0main.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [exit code %RC%]
    pause
)
exit /b %RC%
