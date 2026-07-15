@echo off
REM Windows launcher. Double-click this file, or run:  run.bat
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    py setup.py %*
    goto :eof
)

where python >nul 2>nul
if %errorlevel%==0 (
    python setup.py %*
    goto :eof
)

echo Python 3 not found. Install it from https://python.org
echo IMPORTANT: during install, tick "Add Python to PATH".
pause
