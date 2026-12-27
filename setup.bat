@echo off
rem Prepares this computer. Double-click once after copying the project to a new laptop.
cd /d "%~dp0"
py -3.11 --version >nul 2>&1
if errorlevel 1 (
  echo.
  echo Python 3.11 is missing. Install it from:
  echo   https://www.python.org/downloads/release/python-3119/
  echo Choose "Windows installer (64-bit)" and tick "Add python.exe to PATH".
  echo Then double-click setup.bat again.
  pause
  exit /b 1
)
rem An environment copied from another computer cannot work, so make a fresh one if needed.
if exist .venv ( .venv\Scripts\python.exe --version >nul 2>&1 || rmdir /s /q .venv )
if not exist .venv ( echo Creating the environment... & py -3.11 -m venv .venv )
echo Installing packages. This needs internet and takes a few minutes...
.venv\Scripts\python.exe -m pip install --quiet --upgrade pip
.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
if errorlevel 1 ( echo. & echo Something failed. Check the internet connection and run setup.bat again. & pause & exit /b 1 )
echo.
echo Testing how fast this computer is...
.venv\Scripts\python.exe -m vision.machine
if errorlevel 1 ( echo. & echo The speed test failed. Copy the last line above when asking for help. & pause & exit /b 1 )
echo.
echo Ready. Double-click run.bat to start.
if not "%1"=="nopause" pause
