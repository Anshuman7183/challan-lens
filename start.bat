@echo off
cd /d "%~dp0"
if exist venv goto run
set "PY="
for %%v in (3.12 3.13 3.14) do if not defined PY call py -%%v -c "" >nul 2>nul && set "PY=%%v"
if not defined PY (echo Install Python 3.12 from python.org first. & pause & exit /b 1)
echo First start: installing. This takes a few minutes.
call py -%PY% -m venv venv || (echo The folder venv could not be created. & rmdir /s /q venv 2>nul & pause & exit /b 1)
venv\Scripts\python -m pip install -q -r requirements.txt || (echo The installation failed. Check the internet connection. & rmdir /s /q venv & pause & exit /b 1)
:run
venv\Scripts\python scripts\get_models.py || (pause & exit /b 1)
venv\Scripts\python -m tvd.server --open
pause
