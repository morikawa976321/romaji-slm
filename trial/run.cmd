@echo off
rem romaji-slm trial launcher. ASCII only: cmd.exe cannot read UTF-8 batch text reliably,
rem so all messages and the real steps live in trial\run.ps1 (see docs/TRIAL.md).
rem Uses PowerShell 7 (pwsh) when installed, else Windows PowerShell 5.1 (a fresh PC may not have pwsh).
setlocal
set "PS1=%~dp0trial\run.ps1"
if exist "%PS1%" goto run
set "PS1=%~dp0run.ps1"
if exist "%PS1%" goto run
echo trial\run.ps1 was not found next to run.cmd.
pause
exit /b 1
:run
set "PSH=powershell"
where pwsh >nul 2>nul && set "PSH=pwsh"
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%PS1%"
if errorlevel 1 pause
endlocal
