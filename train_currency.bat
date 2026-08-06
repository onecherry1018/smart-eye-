@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
D:\ican\SmartEye\venv\Scripts\python.exe D:\ican\SmartEye\scripts\train_currency.py --data D:\ican\SmartEye\currency_data > D:\ican\SmartEye\temp_models\currency_train.log 2>&1
echo ===== DONE ===== >> D:\ican\SmartEye\temp_models\currency_train.log
pause
