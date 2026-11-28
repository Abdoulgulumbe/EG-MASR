@echo off
cd /d "%~dp0"
echo Setting up EG-MASR (first time takes a while)...
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
if not exist .venv %PY% -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (echo. & echo Installing packages failed. See README.txt. & pause & exit /b 1)
python egmasr.py run
echo.
echo Finished. Zip the "outputs" folder and send it back.
pause
