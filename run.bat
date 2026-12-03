@echo off
REM DocuMind — double-click to run (Windows).
REM Creates the venv and installs dependencies on first run.
REM If a previous install was interrupted, it detects the broken venv
REM and reinstalls automatically.
cd /d %~dp0

if not exist requirements.txt (
  echo.
  echo ERROR: the files are not extracted yet.
  echo Right-click the DocuMind zip file, choose "Extract All", then open
  echo the new DocuMind folder and double-click run.bat there.
  pause
  exit /b 1
)

REM Find Python: try "python" first, then the "py" launcher
REM (the launcher works even if "Add Python to PATH" was not ticked).
set PY=python
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo.
    echo ERROR: Python was not found on this machine.
    echo Install Python 3.11 or newer from https://www.python.org/downloads/
    echo and tick "Add Python to PATH" during setup, then double-click run.bat again.
    pause
    exit /b 1
  )
  set PY=py
)

if not exist .venv\Scripts\uvicorn.exe (
  echo Setting up DocuMind (first run takes a few minutes — please wait)...
  if not exist .venv (
    %PY% -m venv .venv
  )
  call .venv\Scripts\activate.bat
  echo Installing dependencies...
  pip install --timeout 120 --retries 10 -r requirements.txt
  if errorlevel 1 (
    echo.
    echo ERROR: the install failed (often a slow download — just run it again).
    echo If it keeps failing, delete the .venv folder inside DocuMind and try once more.
    pause
    exit /b 1
  )
) else (
  call .venv\Scripts\activate.bat
)

echo.
echo Starting DocuMind — your browser will open at http://127.0.0.1:8000
echo (If it doesn't, open that address yourself. Leave this window open while you use the app.)
start "" /min cmd /c "timeout /t 20 /nobreak >nul && start http://127.0.0.1:8000"
uvicorn app.main:app --reload
echo.
echo DocuMind stopped. If you saw an error above, send a screenshot of it.
pause
