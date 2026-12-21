@echo off
chcp 65001 >nul
cd /d "%~dp0"
.venv\Scripts\python run.py --task quests %*
pause
