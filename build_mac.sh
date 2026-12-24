#!/usr/bin/env bash
# 在 macOS 上打包为可双击的 .app（本机 Mac 或 GitHub Actions）
set -euo pipefail
cd "$(dirname "$0")"

python3 -m pip install -r requirements.txt -q
# onedir + windowed → 生成 .app，Finder 可双击
python3 -m PyInstaller --noconfirm --clean \
  --name FAF_Lesion_Measure \
  --windowed \
  --paths . \
  --osx-bundle-identifier com.faf.lesionmeasure \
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
rm -rf "release/FAF_Lesion_Measure.app"
if [[ ! -d "dist/FAF_Lesion_Measure.app" ]]; then
  echo "ERROR: dist/FAF_Lesion_Measure.app not found" >&2
  ls -la dist/ || true
  exit 1
fi
cp -R "dist/FAF_Lesion_Measure.app" "release/FAF_Lesion_Measure.app"

# zip 方便从 Windows 传到 Mac（保留 .app 目录结构）
rm -f "release/FAF_Lesion_Measure_mac.zip"
ditto -c -k --sequesterRsrc --keepParent \
  "release/FAF_Lesion_Measure.app" \
  "release/FAF_Lesion_Measure_mac.zip"

cp -f "使用说明.txt" "release/使用说明.txt" || true
{
  echo ""
  echo "—— Mac ——"
  echo "1. 解压 FAF_Lesion_Measure_mac.zip（得到 FAF_Lesion_Measure.app）"
  echo "2. 首次：右键.app → 打开；若仍拦截："
  echo "   xattr -dr com.apple.quarantine FAF_Lesion_Measure.app"
  echo "3. 之后可双击打开（Apple Silicon / M 系列）"
} >> "release/使用说明.txt"

echo "OK: see release/"
ls -la release/ | head -20
