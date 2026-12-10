@echo off
chcp 65001 >nul
rem Keo tha file anh (da tach nen, nen trong suot) hoac thu muc anh vao file nay de phong to.
rem Ket qua: file in 3000x4000, 300 DPI trong thu muc ket-qua-phong-to canh file nay.
if "%~1"=="" (
  echo Keo tha file anh hoac thu muc anh vao file phong-to.bat de phong to len kho in 3000x4000.
  pause
  exit /b 1
)
python "%~dp0phong_to.py" %* -o "%~dp0ket-qua-phong-to" --preview
pause
