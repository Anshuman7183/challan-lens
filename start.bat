@echo off
cd /d "%~dp0"
if not exist venv (
  echo First start: installing. This takes a few minutes.
  py -3 -m venv venv || (echo Install Python 3.12 from python.org first. & pause & exit /b 1)
  venv\Scripts\python -m pip install -q -r requirements.txt || (echo The installation failed. Check the internet connection. & rmdir /s /q venv & pause & exit /b 1)
)
venv\Scripts\python scripts\get_models.py || (pause & exit /b 1)
venv\Scripts\python -m tvd.server --open
pause
