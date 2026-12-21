@echo off
cd /d "%~dp0"
.venv\Scripts\python tools\record.py %*
pause
