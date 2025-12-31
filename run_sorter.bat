@echo off
REM ========= НАСТРОЙКИ ПОЛЬЗОВАТЕЛЯ =========
REM Путь к папке, которую нужно сортировать.
REM Можешь оставить пустым и передавать путь как аргумент.
set TARGET_DIR=%1

if "%TARGET_DIR%"=="" (
    echo Укажите путь к папке для сортировки как первый параметр.
    echo Пример: run_sorter.bat "D:\Foto\2024"
    pause
    goto :eof
)

REM ========= СОЗДАНИЕ/АКТИВАЦИЯ VENV =========
set VENV_DIR=venv

if not exist "%VENV_DIR%" (
    echo Создаю виртуальное окружение в %VENV_DIR% ...
    py -3 -m venv "%VENV_DIR%"
)

call "%VENV_DIR%\Scripts\activate.bat"

REM ========= УСТАНОВКА ЗАВИСИМОСТЕЙ =========
echo Установка/обновление зависимостей...
pip install --upgrade pip
pip install -r requirements.txt

REM ========= ЗАПУСК СКРИПТА =========
echo Запуск сортировки...
python image_sorter.py "%TARGET_DIR%" ^
    --unknown-threshold 0.9 ^
    --text-threshold 80 ^
    --tesseract-lang eng+rus

echo Готово.
pause
