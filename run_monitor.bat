@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" src\monitor.py --preview
pause
