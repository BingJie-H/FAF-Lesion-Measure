@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Installing deps...
python -m pip install -r requirements.txt -q
echo Building exe (entry: run_app.py)...
python -m PyInstaller --noconfirm --clean ^
  --name FAF_Lesion_Measure ^
  --windowed --onefile ^
  --paths . ^
  --hidden-import PIL._tkinter_finder ^
  --hidden-import openpyxl ^
  --hidden-import faf_measure ^
  --hidden-import faf_measure.gui ^
  --hidden-import faf_measure.core ^
  --hidden-import faf_measure.export_io ^
  --hidden-import faf_measure.help_text ^
  --hidden-import faf_measure.meta ^
  --hidden-import faf_measure.progression ^
  --hidden-import faf_measure.config ^
  --exclude-module PyQt5 --exclude-module PyQt6 ^
  --exclude-module PySide2 --exclude-module PySide6 ^
  --exclude-module matplotlib --exclude-module pandas ^
  --exclude-module scipy --exclude-module IPython ^
  --exclude-module pytest --exclude-module numba ^
  --exclude-module llvmlite --exclude-module pyarrow ^
  --exclude-module jupyter --exclude-module notebook ^
  --exclude-module sklearn --exclude-module torch ^
  --exclude-module tensorflow ^
  run_app.py
if exist "dist\FAF_Lesion_Measure.exe" (
  if not exist "release" mkdir release
  copy /Y "dist\FAF_Lesion_Measure.exe" "release\FAF_Lesion_Measure.exe" >nul
  copy /Y "使用说明.txt" "release\使用说明.txt" >nul
  echo OK: release\FAF_Lesion_Measure.exe
) else (
  echo BUILD FAILED
)
pause
