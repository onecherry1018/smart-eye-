@echo off
D:\ican\SmartEye\venv\Scripts\python.exe D:\ican\SmartEye\scripts\train_lisa_subset.py > D:\ican\SmartEye\temp_models\traffic_light_lisa_train.log 2>&1
echo ===== TRAINING DONE ===== >> D:\ican\SmartEye\temp_models\traffic_light_lisa_train.log
pause
