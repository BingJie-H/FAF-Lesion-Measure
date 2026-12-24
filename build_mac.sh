#!/usr/bin/env bash
# 在 macOS 上打包（需本机 Mac，或由 GitHub Actions 调用）
set -euo pipefail
cd "$(dirname "$0")"

python3 -m pip install -r requirements.txt -q
python3 -m PyInstaller --noconfirm --clean \
  --name FAF_Lesion_Measure \
  --windowed --onefile \
  --paths . \
  --hidden-import PIL._tkinter_finder \
  --hidden-import openpyxl \
  --hidden-import faf_measure \
  --hidden-import faf_measure.gui \
  --hidden-import faf_measure.core \
  --hidden-import faf_measure.export_io \
  --hidden-import faf_measure.help_text \
  --hidden-import faf_measure.meta \
  --hidden-import faf_measure.progression \
  --hidden-import faf_measure.config \
  --exclude-module PyQt5 --exclude-module PyQt6 \
  --exclude-module PySide2 --exclude-module PySide6 \
  --exclude-module matplotlib --exclude-module pandas \
  --exclude-module scipy --exclude-module IPython \
  --exclude-module pytest --exclude-module numba \
  --exclude-module llvmlite --exclude-module pyarrow \
  --exclude-module jupyter --exclude-module notebook \
  --exclude-module sklearn --exclude-module torch \
  --exclude-module tensorflow \
  run_app.py

mkdir -p release
if [[ -f "dist/FAF_Lesion_Measure" ]]; then
  cp -f "dist/FAF_Lesion_Measure" "release/FAF_Lesion_Measure_mac"
elif [[ -d "dist/FAF_Lesion_Measure.app" ]]; then
  rm -rf "release/FAF_Lesion_Measure.app"
  cp -R "dist/FAF_Lesion_Measure.app" "release/FAF_Lesion_Measure.app"
fi
cp -f "使用说明.txt" "release/使用说明.txt" || true
echo "OK: see release/"
ls -la release/ | head -20
