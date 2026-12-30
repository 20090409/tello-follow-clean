@echo off
setlocal
set "PYROOT=%~dp0.venv\Scripts"
if not exist "%PYROOT%\python.exe" set "PYROOT=D:\software\Anaconda3\envs\LLM"
if exist "%PYROOT%\python.exe" (
    set "PATH=%PYROOT%;%PYROOT%\Library\bin;%PYROOT%\Scripts;%PATH%"
    set "PY=%PYROOT%\python.exe"
) else (
    set "PY=python"
)
"%PY%" -E -s -X utf8 -B -u "%~dp0detect.py" %*
if errorlevel 1 (
    echo Please check the message above and README.md.
    pause
    exit /b 1
)
