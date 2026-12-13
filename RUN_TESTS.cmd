@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 goto failed
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
"%PY%" verify_bundle.py
if errorlevel 1 goto failed
"%PY%" evaluate_dry.py
if errorlevel 1 goto failed
"%PY%" evaluate_official.py
if errorlevel 1 goto failed
echo Results saved under reruns
pause
exit /b 0
:failed
echo Failed. Check Python 3.11, connection, and error message above.
pause
exit /b 1
