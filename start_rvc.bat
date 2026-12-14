@echo off
chcp 65001 >nul
echo 启动RVC训练WebUI...
cd RVC
call ..\rvc_env\Scripts\activate.bat
python infer-web.py
