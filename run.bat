@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo [error] .venv not found. Run: python build.py --venv
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat
rem pythonw has no console; "start" lets this window close right away.
rem Errors are written to simplecad_error.txt. To see output: python src\SimpleCAD.py
start "" ".venv\Scripts\pythonw.exe" src\SimpleCAD.py
