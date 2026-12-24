"""PyInstaller 入口（避免相对导入失败）。"""

from faf_measure.gui import main

if __name__ == "__main__":
    main()
