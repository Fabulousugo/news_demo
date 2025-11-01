@echo off
REM Fix Unicode encoding for Windows console
echo Setting up Unicode support for your News Analysis System...

REM Set console to UTF-8
chcp 65001 > nul

REM Set Python environment variables
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

REM Activate virtual environment and start application
call venv\Scripts\activate

echo Starting News Analysis System with Unicode support...
python main_application.py

pause