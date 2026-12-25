@echo off
setlocal
cd /d "%~dp0"
"E:\conda_envs\ocr_env\python.exe" -u "%~dp0benchmark_drilling.py" %*
exit /b %ERRORLEVEL%
