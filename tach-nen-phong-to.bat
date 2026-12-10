@echo off
chcp 65001 >nul
rem Keo tha file anh hoac thu muc anh vao file nay: tach nen roi phong len file in 3000x4000.
rem Ket qua: thu muc ket-qua-tach-nen (anh tach nen) va ket-qua-tach-nen\file-in-3000x4000 (file in).
if "%~1"=="" (
  echo Keo tha file anh hoac thu muc anh vao file tach-nen-phong-to.bat.
  pause
  exit /b 1
)
python "%~dp0tach_nen.py" %* -o "%~dp0ket-qua-tach-nen" --upscale --preview
pause
