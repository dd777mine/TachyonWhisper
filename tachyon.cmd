@echo off
rem TachyonWhisper: drag audio/video files or a folder onto this file
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\tachyon.ps1" %*
set RC=%ERRORLEVEL%
echo %CMDCMDLINE% | "%SystemRoot%\System32\find.exe" /i "/c" >nul && pause
exit /b %RC%
