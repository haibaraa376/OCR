@echo off
setlocal
set "PY=E:\conda_envs\ocr_env\python.exe"
if not exist "%PY%" (
    echo [ERROR] The OCR conda environment was not found.
    exit /b 1
)
cd /d "%~dp0"
"%PY%" -u "%~dp0benchmark_cc_ocr_v2.py" %*
exit /b %ERRORLEVEL%
