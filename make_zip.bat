@echo off
rem Packs the project for another laptop, without the parts that must not or cannot be copied.
cd /d "%~dp0"
.venv\Scripts\python.exe tools\make_zip.py
if not "%1"=="nopause" pause
