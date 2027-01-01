@echo off
setlocal
title CelesVoice FullRef Local
pushd "%~dp0" || exit /b 1
if not exist "CelesVoice_Local.py" (
  echo Extract all files to one folder first.
  goto fail
)
python -I -B -X utf8 -c "import sys, tkinter; sys.exit(0 if sys.version_info >= (3,10) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if not errorlevel 1 (
  python -I -B -X utf8 "CelesVoice_Local.py" %*
  goto finished
)
py -3 -I -B -X utf8 -c "import sys, tkinter; sys.exit(0 if sys.version_info >= (3,10) and sys.maxsize > 2**32 else 1)" >nul 2>&1
if not errorlevel 1 (
  py -3 -I -B -X utf8 "CelesVoice_Local.py" %*
  goto finished
)
echo Please install 64-bit Python 3.12 with Tcl/Tk and add it to PATH.
echo https://www.python.org/downloads/windows/
goto fail
:finished
if errorlevel 1 goto fail
popd
exit /b 0
:fail
pause
popd
exit /b 1
