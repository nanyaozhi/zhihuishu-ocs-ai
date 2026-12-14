@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 智慧树 OCS x DeepSeek AI 核对控制台...
start "" "http://127.0.0.1:8765"
python app.py
pause
