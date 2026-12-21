@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Качать одного бойца. Пример: push.bat КОСМО 1000   (1000 кубков — прайм)
if "%~1"=="" (
  set /p BRAWLER=Какого бойца качать? Имя как в игре:
  set /p TARGET=До скольких кубков? 1000 — прайм:
) else (
  set BRAWLER=%~1
  set TARGET=%~2
)
if "%TARGET%"=="" set TARGET=1000
.venv\Scripts\python run.py --task push --brawler "%BRAWLER%" --target %TARGET%
pause
