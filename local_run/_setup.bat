@echo off
rem Creates the Python environment in the folder "venv" (once) and installs the packages (once).
rem Called by 1_CHECK.bat and 2_RUN.bat. The current folder is the folder of this file.
if exist "venv\Scripts\python.exe" goto packages
set "PYEXE="
call :trypy 3.13
call :trypy 3.12
call :trypy 3.14
if defined PYEXE goto makevenv
python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13),(3,14)) and sys.maxsize > 2**32 else 1)" >nul 2>nul
if errorlevel 1 goto nopython
set "PYEXE=python"
:makevenv
echo Creating the Python environment with "%PYEXE%" (once)
%PYEXE% -m venv venv
if errorlevel 1 goto venvfailed
if not exist "venv\Scripts\python.exe" goto venvfailed
:packages
"venv\Scripts\python.exe" setup_env.py
exit /b %errorlevel%

:trypy
if defined PYEXE exit /b 0
py -%1 -c "import sys; sys.exit(0 if sys.maxsize > 2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PYEXE=py -%1"
exit /b 0

:nopython
echo.
echo Python 3.13 (64-bit) was not found on this computer.
echo.
echo 1. Download this file and start it:
echo       https://www.python.org/ftp/python/3.13.15/python-3.13.15-amd64.exe
echo 2. In the first window of the installer, tick "Add python.exe to PATH",
echo    then click "Install Now".
echo 3. Start this file again.
exit /b 1

:venvfailed
echo.
echo The Python environment could not be created in the folder "venv".
echo Delete the folder "venv" if it exists, then start this file again.
echo If the message repeats, send a photo of this window.
exit /b 1
