@echo off
title RL Escape Room
cd /d "%~dp0"
echo Starting RL Escape Room...
echo.
echo If this is your first time, run setup.bat once first.
echo.
python -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo Something went wrong. Try running setup.bat first.
    pause
)
