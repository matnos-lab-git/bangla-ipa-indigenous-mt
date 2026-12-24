@echo off
REM Checks that every run in an experiment file fits your GPU (a few steps each, worst-case lengths).
REM Usage:  scripts\preflight.bat experiments\week4_lab.json
cd /d "%~dp0.."
.venv\Scripts\python.exe src\preflight.py %*
pause
