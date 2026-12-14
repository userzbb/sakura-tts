@echo off
chcp 65001 >nul
cd /d D:\Training\sakura-tts
echo ========================================
echo   心铃 TTS  -  输入中文或日文，回车合成
echo   直接回车退出
echo ========================================
:loop
set /p TEXT=^> 
if "%TEXT%"=="" goto end
.venv\Scripts\python.exe scripts\speak.py "%TEXT%" -o "D:\Training\sakura-tts\output\mis_out.wav"
if exist "D:\Training\sakura-tts\output\mis_out.wav" powershell -NoProfile -Command "(New-Object Media.SoundPlayer 'D:\Training\sakura-tts\output\mis_out.wav').PlaySync()"
goto loop
:end
