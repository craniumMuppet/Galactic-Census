@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Use a regular (GIL-enabled) CPython runtime. Do not use "py -3":
rem on Windows that may prefer a free-threaded 3.x runtime such as 3.14t,
rem whose extension-module ABI is different from normal NumPy/Matplotlib wheels.
set "PY_VERSION="

where py >nul 2>nul
if errorlevel 1 goto try_python

for %%V in (3.14 3.13 3.12 3.11 3.10) do (
    if not defined PY_VERSION (
        py -%%V -c "import sysconfig; raise SystemExit(1 if sysconfig.get_config_var('Py_GIL_DISABLED') else 0)" >nul 2>nul
        if not errorlevel 1 (
            py -%%V -c "import numpy, matplotlib, tkinter" >nul 2>nul
            if not errorlevel 1 set "PY_VERSION=%%V"
        )
    )
)

if defined PY_VERSION goto run_py

goto dependency_help

:try_python
where python >nul 2>nul
if errorlevel 1 goto dependency_help
python -c "import sysconfig; raise SystemExit(1 if sysconfig.get_config_var('Py_GIL_DISABLED') else 0)" >nul 2>nul
if errorlevel 1 goto dependency_help
python -c "import numpy, matplotlib, tkinter" >nul 2>nul
if errorlevel 1 goto dependency_help
python galactic_census_gui.py
goto finished

:run_py
py -%PY_VERSION% galactic_census_gui.py
goto finished

:dependency_help
echo.
echo Could not find a compatible regular CPython installation with NumPy,
echo Matplotlib and Tkinter available.
echo.
echo IMPORTANT: do not launch this package with python3.14t.exe or "py -3".
echo The free-threaded 3.14t runtime uses a different compiled-extension ABI.
echo.
echo Recommended repair for Python 3.14:
echo   py -3.14 -m pip install --upgrade --force-reinstall -r requirements.txt
echo.
echo Then start the GUI again with run_gui.bat.
set "RC=1"
goto failed

:finished
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" goto exit_gui

:failed
echo.
echo GUI exited with code %RC%.
pause

:exit_gui
exit /b %RC%
