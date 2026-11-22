@echo off
title BINE training - close this window to pause (run again to continue)
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ===== Stage 1: BINE reads and learns language =====
.venv\Scripts\python -u train.py --stage pretrain
if errorlevel 1 goto end
echo ===== Stage 2: BINE learns to chat =====
.venv\Scripts\python -u train.py --stage chat
if errorlevel 1 goto end
echo ===== Stage 3: BINE learns its name =====
.venv\Scripts\python -u train.py --stage identity
echo.
echo BINE is trained! Start the chat app with chat_bine.bat
:end
pause
