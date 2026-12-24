@echo off
REM Restarts unfinished work after a power cut; output goes to logs\runner.log.
REM To make it automatic: Task Scheduler, trigger "At log on", action: this file.
REM Edit the experiment file below to the batch you are running.
cd /d "%~dp0.."
if not exist logs mkdir logs
echo ===== %date% %time% resume_all started >> logs\runner.log
.venv\Scripts\python.exe src\run_experiments.py experiments\week4_lab.json >> logs\runner.log 2>&1
echo ===== %date% %time% resume_all finished >> logs\runner.log
