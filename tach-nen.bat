@echo off
chcp 65001 >nul
rem Keo tha file anh hoac thu muc anh vao file nay de tach nen.
rem Ket qua nam trong thu muc ket-qua-tach-nen canh file nay.
if "%~1"=="" (
  echo Keo tha file anh hoac thu muc anh vao file tach-nen.bat de tach nen.
  pause
  exit /b 1
)
python "%~dp0tach_nen.py" %* -o "%~dp0ket-qua-tach-nen" --preview
pause
