@echo off
setlocal
title Fracture study - CHECK
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
call "_setup.bat"
if errorlevel 1 goto failed
"venv\Scripts\python.exe" run_local.py check
goto done
:failed
echo.
echo The preparation did not finish. Read the message above.
:done
echo.
pause
