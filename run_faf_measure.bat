@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m faf_measure
if errorlevel 1 pause
