@echo off
title BINE
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
start "" http://localhost:8000
.venv\Scripts\python server.py
pause
