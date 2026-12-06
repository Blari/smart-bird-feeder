@echo off
cd /d "%~dp0"
echo Starting BirdFeederNPK Cloud Sync (Home -> VPS)...
.\.venv\Scripts\python.exe src\cloud_sync.py
pause
