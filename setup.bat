@echo off
title RL Escape Room - Setup
cd /d "%~dp0"
echo Installing Python packages...
python -m pip install -r requirements.txt
echo.
echo Done! You can now double-click run.bat to start the app.
pause
