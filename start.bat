@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [PhoneCam] Создаю виртуальное окружение и устанавливаю зависимости...
    python -m venv venv
    venv\Scripts\python.exe -m pip install --upgrade pip
    venv\Scripts\pip.exe install -r requirements.txt
)

echo [PhoneCam] Запуск сервера...
venv\Scripts\python.exe server.py %*
pause
