@echo off
REM Runs every run in an experiment file. Safe to stop (Ctrl+C once) and start again at any time:
REM finished runs are skipped, unfinished ones resume.
REM Usage:  scripts\run.bat experiments\week4_lab.json
cd /d "%~dp0.."
.venv\Scripts\python.exe src\run_experiments.py %*
pause
