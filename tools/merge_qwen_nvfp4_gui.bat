@echo off
cd /d "%~dp0"
python merge_qwen_nvfp4_gui.py %*
if errorlevel 1 pause
