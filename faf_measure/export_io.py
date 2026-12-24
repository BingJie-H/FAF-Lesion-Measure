"""测量结果 / 随访报表：规范 CSV + 格式化 XLSX。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import config as cfg


# ---------- 测量表字段（英文键 → 中文表头）----------
MEASURE_COLUMNS: list[tuple[str, str]] = [
    ("patient_id", "患者ID"),
    ("eye", "眼别"),
    ("visit_date", "就诊日期"),
    ("eligible", "是否纳入"),
    ("exclude_reason", "排除原因"),
    ("ddaf_area_mm2", "DDAF面积_mm2"),
    ("qdaf_area_mm2", "QDAF面积_mm2"),
    ("tdaf_area_mm2", "TDAF面积_mm2"),
    ("ddaf_equiv_diameter_um", "DDAF等效直径_um"),
    ("qdaf_equiv_diameter_um", "QDAF等效直径_um"),
    ("tdaf_equiv_diameter_um", "TDAF等效直径_um"),
    ("max_lesion_diameter_um", "最大病灶直径_um"),
    ("ddaf_pixels", "DDAF像素数"),
    ("qdaf_pixels", "QDAF像素数"),
    ("tdaf_pixels", "TDAF像素数"),
    ("n_ddaf_components", "DDAF连通域数"),
    ("n_qdaf_components", "QDAF连通域数"),
    ("border_touch", "是否贴边"),
    ("inclusion_55_baf_ok", "满足55度BAF"),
    ("inclusion_not_border", "未触及扫描缘"),
    ("inclusion_min_diameter_ok", "直径≥300um"),
    ("inclusion_well_defined", "边界清晰"),
    ("dark_ref_type", "暗参考类型"),
    ("dark_ref_mean", "暗参考灰度"),
    ("bg_mean", "背景灰度"),
    ("modality", "模态"),
    ("fov_deg", "视野角_度"),
    ("is_55_baf", "是55度BAF"),
    ("um_per_px", "比例尺_um每px"),
    ("image_path", "图像路径"),
    ("overlay_file", "叠加图文件"),
    ("mask_ddaf_file", "DDAF掩膜文件"),
    ("mask_qdaf_file", "QDAF掩膜文件"),
    ("saved_at", "保存时间"),
    ("notes", "备注"),
]

# ---------- 随访表字段 ----------
PROGRESSION_COLUMNS: list[tuple[str, str]] = [
    ("patient_id", "患者ID"),
    ("eye", "眼别"),
    ("date_earlier", "前次日期"),
    ("date_later", "后次日期"),
    ("delta_ddaf", "ΔDDAF_mm2"),
    ("delta_qdaf", "ΔQDAF_mm2"),
    ("delta_tdaf", "ΔTDAF_mm2"),
    ("ddaf_earlier", "前次DDAF_mm2"),
    ("ddaf_later", "后次DDAF_mm2"),
    ("qdaf_earlier", "前次QDAF_mm2"),
    ("qdaf_later", "后次QDAF_mm2"),
    ("tdaf_earlier", "前次TDAF_mm2"),
    ("tdaf_later", "后次TDAF_mm2"),
    ("ddaf_expanded", "DDAF已扩大"),
    ("tdaf_expanded", "TDAF已扩大"),
    ("logic_ok", "符合扩大逻辑"),
    ("logic_note", "逻辑说明"),
    ("image_earlier", "前次图像"),
    ("image_later", "后次图像"),
    ("change_overlay_file", "变化叠加图"),
]

MEASURE_CN_TO_EN = {cn: en for en, cn in MEASURE_COLUMNS}
MEASURE_EN_TO_CN = {en: cn for en, cn in MEASURE_COLUMNS}
PROG_CN_TO_EN = {cn: en for en, cn in PROGRESSION_COLUMNS}
PROG_EN_TO_CN = {en: cn for en, cn in PROGRESSION_COLUMNS}

_BOOL_TRUE = {"1", "true", "yes", "y", "是", "true"}
_HEADER_FONT = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
_CELL_FONT = Font(name="Microsoft YaHei", size=10)
_HEADER_FILL = PatternFill("solid", fgColor="2F5496")
_OK_FILL = PatternFill("solid", fgColor="C6EFCE")
_BAD_FILL = PatternFill("solid", fgColor="FFC7CE")
_WARN_FILL = PatternFill("solid", fgColor="FFEB9C")
_THIN = Border(
    left=Side(style="thin", color="B0B0B0"),
    right=Side(style="thin", color="B0B0B0"),
    top=Side(style="thin", color="B0B0B0"),
    bottom=Side(style="thin", color="B0B0B0"),
)
_AREA_KEYS = {
    "ddaf_area_mm2",
    "qdaf_area_mm2",
    "tdaf_area_mm2",
    "delta_ddaf",
    "delta_qdaf",
    "delta_tdaf",
    "ddaf_earlier",
    "ddaf_later",
    "qdaf_earlier",
    "qdaf_later",
    "tdaf_earlier",
    "tdaf_later",
}
_DIAM_KEYS = {
    "ddaf_equiv_diameter_um",
    "qdaf_equiv_diameter_um",
    "tdaf_equiv_diameter_um",
    "max_lesion_diameter_um",
    "um_per_px",
    "dark_ref_mean",
    "bg_mean",
}


def _yn(v: Any) -> str:
    if isinstance(v, bool):
        return "是" if v else "否"
    if v is None or v == "":
        return ""
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "是"):
        return "是"
    if s in ("0", "false", "no", "n", "否"):
        return "否"
    return str(v)


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "y", "是")


def normalize_measure_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """统一为英文字段；布尔写成 是/否；数值保留。"""
    # 支持中文表头输入
    src: dict[str, Any] = {}
    for k, v in row.items():
        key = MEASURE_CN_TO_EN.get(k, k)
        src[key] = v

    out: dict[str, Any] = {}
    for en, _cn in MEASURE_COLUMNS:
        val = src.get(en, "")
        if en in (
            "eligible",
            "border_touch",
            "inclusion_55_baf_ok",
            "inclusion_not_border",
            "inclusion_min_diameter_ok",
            "inclusion_well_defined",
            "is_55_baf",
        ):
            out[en] = _yn(val) if val != "" else ""
        elif en in _AREA_KEYS and val != "" and val is not None:
            try:
                out[en] = round(float(val), 6)
            except (TypeError, ValueError):
                out[en] = val
        elif en in _DIAM_KEYS and val != "" and val is not None:
            try:
                out[en] = round(float(val), 4)
            except (TypeError, ValueError):
                out[en] = val
        elif en == "dark_ref_type":
            mapping = {"disc": "视盘", "vessel": "血管"}
            out[en] = mapping.get(str(val), val)
        else:
            out[en] = "" if val is None else val
    # 比例尺缺省写入
    if out.get("um_per_px") in ("", None):
        out["um_per_px"] = round(cfg.UM_PER_PX, 6)
    return out


def normalize_progression_row(row: Mapping[str, Any]) -> dict[str, Any]:
    src: dict[str, Any] = {}
    for k, v in row.items():
        key = PROG_CN_TO_EN.get(k, k)
        src[key] = v
    out: dict[str, Any] = {}
    for en, _cn in PROGRESSION_COLUMNS:
        val = src.get(en, "")
        if en in ("ddaf_expanded", "tdaf_expanded", "logic_ok", "qdaf_may_shrink_ok"):
            out[en] = _yn(val) if val != "" else ""
        elif en in _AREA_KEYS and val != "" and val is not None:
            try:
                out[en] = round(float(val), 6)
            except (TypeError, ValueError):
                out[en] = val
        else:
            out[en] = "" if val is None else val
    return out


def measure_row_from_result(result_row: Mapping[str, Any], extra: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    data = dict(result_row)
    if extra:
        data.update(extra)
    return normalize_measure_row(data)


def append_measure_csv(path: str | Path, row: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    norm = normalize_measure_row(row)
    fieldnames = [cn for _en, cn in MEASURE_COLUMNS]
    write_header = not path.exists()
    # 若已有旧英文表头文件，仍追加中文新文件策略：检测首行
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            first = f.readline()
        if first and "patient_id" in first and "患者ID" not in first:
            # 旧英文 CSV：继续用英文字段写，避免破坏
            fieldnames_en = [en for en, _ in MEASURE_COLUMNS]
            with open(path, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames_en, extrasaction="ignore")
                w.writerow({en: norm[en] for en, _ in MEASURE_COLUMNS})
            return path

    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({cn: norm[en] for en, cn in MEASURE_COLUMNS})
    return path


def write_progression_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [cn for _en, cn in PROGRESSION_COLUMNS]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            norm = normalize_progression_row(r)
            w.writerow({cn: norm[en] for en, cn in PROGRESSION_COLUMNS})
    return path


def _autosize(ws, max_width: int = 42) -> None:
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        length = 0
        for cell in col:
            v = "" if cell.value is None else str(cell.value)
            length = max(length, min(max_width, len(v) + 2))
        ws.column_dimensions[letter].width = max(10, length)


def _style_header(ws) -> None:
    for cell in ws[1]:
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = _THIN
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _write_sheet(
    ws,
    columns: list[tuple[str, str]],
    rows: Sequence[Mapping[str, Any]],
    *,
    bool_ok_keys: Sequence[str],
    bool_bad_when_false: bool = True,
) -> None:
    headers = [cn for _en, cn in columns]
    ws.append(headers)
    en_list = [en for en, _ in columns]
    for r in rows:
        values = [r.get(en, "") for en in en_list]
        ws.append(values)

    _style_header(ws)
    for i, row in enumerate(ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=len(columns)), start=2):
        for j, cell in enumerate(row):
            en = en_list[j]
            cell.font = _CELL_FONT
            cell.border = _THIN
            cell.alignment = Alignment(vertical="center", wrap_text=False)
            if en in _AREA_KEYS and isinstance(cell.value, (int, float)):
                cell.number_format = "0.0000"
            elif en in _DIAM_KEYS and isinstance(cell.value, (int, float)):
                cell.number_format = "0.00"
            if en in bool_ok_keys:
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if cell.value == "是":
                    cell.fill = _OK_FILL
                elif cell.value == "否":
                    cell.fill = _BAD_FILL if bool_bad_when_false else _WARN_FILL
    _autosize(ws)


def upsert_measure_xlsx(path: str | Path, row: Mapping[str, Any]) -> Path:
    """追加一行到测量工作簿；不存在则新建。含「说明」页。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    norm = normalize_measure_row(row)

    if path.exists():
        wb = load_workbook(path)
        ws = wb["测量结果"] if "测量结果" in wb.sheetnames else wb.active
        # 若表头是中文则按中文列追加
        headers = [c.value for c in ws[1]]
        if headers and headers[0] == "患者ID":
            values = [norm[en] for en, cn in MEASURE_COLUMNS]
        else:
            # 兼容旧英文
            values = [norm[en] for en, _ in MEASURE_COLUMNS]
        ws.append(values)
        # 简单给新行上边框/数字格式
        r = ws.max_row
        for j, en in enumerate([e for e, _ in MEASURE_COLUMNS], start=1):
            cell = ws.cell(r, j)
            cell.font = _CELL_FONT
            cell.border = _THIN
            if en in _AREA_KEYS and isinstance(cell.value, (int, float)):
                cell.number_format = "0.0000"
            if en in (
                "eligible",
                "border_touch",
                "logic_ok",
                "inclusion_55_baf_ok",
                "inclusion_not_border",
                "inclusion_min_diameter_ok",
                "inclusion_well_defined",
                "is_55_baf",
            ):
                if cell.value == "是":
                    cell.fill = _OK_FILL
                elif cell.value == "否":
                    cell.fill = _BAD_FILL
        wb.save(path)
        return path

    wb = Workbook()
    ws = wb.active
    ws.title = "测量结果"
    _write_sheet(
        ws,
        MEASURE_COLUMNS,
        [norm],
        bool_ok_keys=(
            "eligible",
            "inclusion_55_baf_ok",
            "inclusion_not_border",
            "inclusion_min_diameter_ok",
            "inclusion_well_defined",
            "is_55_baf",
        ),
    )
    # 贴边「是」标黄/红：单独再扫
    for cell in ws.iter_cols(min_row=2, max_row=ws.max_row):
        pass
    # 说明页
    info = wb.create_sheet("说明", 0)
    info["A1"] = "FAF 病灶测量结果说明（ProgStar / 修改思路）"
    info["A1"].font = Font(name="Microsoft YaHei", bold=True, size=14)
    lines = [
        "",
        f"比例尺：{cfg.FOV_WIDTH_PX} px = {cfg.FOV_WIDTH_MM} mm（{cfg.UM_PER_PX:.4f} μm/px）",
        "暗参考：视盘或血管 = 100% 暗",
        "DDAF：相对暗度 >90%；QDAF：50%–90%；TDAF = DDAF + QDAF",
        f"纳入：55°BAF；直径≥{cfg.MIN_LESION_DIAMETER_UM:.0f}μm；边界清晰；病灶未触及扫描圆缘",
        "是否纳入=否 的记录仍可保留复查，但默认不进入随访配对",
        "面积单位：mm²；直径单位：μm",
        "布尔字段：是/否",
    ]
    for i, line in enumerate(lines, start=2):
        info[f"A{i}"] = line
        info[f"A{i}"].font = Font(name="Microsoft YaHei", size=11)
    info.column_dimensions["A"].width = 80
    wb.save(path)
    return path


def write_progression_xlsx(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    summary_text: str = "",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    norms = [normalize_progression_row(r) for r in rows]

    wb = Workbook()
    info = wb.active
    info.title = "说明"
    info["A1"] = "随访变化逻辑（文档）"
    info["A1"].font = Font(name="Microsoft YaHei", bold=True, size=14)
    info["A2"] = "DDAF、TDAF 逐渐扩大（随访差值应为正）；QDAF 可能变小。"
    info["A2"].font = Font(name="Microsoft YaHei", size=11)
    info["A3"] = f"比例尺：{cfg.FOV_WIDTH_PX} px = {cfg.FOV_WIDTH_MM} mm"
    info["A4"] = summary_text
    info["A4"].alignment = Alignment(wrap_text=True, vertical="top")
    info.row_dimensions[4].height = 120
    info.column_dimensions["A"].width = 90

    ws = wb.create_sheet("随访差值", 1)
    _write_sheet(
        ws,
        PROGRESSION_COLUMNS,
        norms,
        bool_ok_keys=("ddaf_expanded", "tdaf_expanded", "logic_ok"),
        bool_bad_when_false=True,
    )
    wb.save(path)
    return path


def read_measure_table(path: str | Path) -> list[dict[str, Any]]:
    """读 CSV 或 XLSX 测量表，返回英文字段 dict（布尔仍为 是/否 字符串或原值）。"""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        wb = load_workbook(path, data_only=True)
        ws = wb["测量结果"] if "测量结果" in wb.sheetnames else wb.active
        headers = [c.value for c in ws[1]]
        rows = []
        for row in ws.iter_rows(min_row=2, values_only=True):
            if all(v is None or v == "" for v in row):
                continue
            raw = {headers[i]: row[i] for i in range(len(headers))}
            rows.append(normalize_measure_row(raw))
        return rows

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [normalize_measure_row(r) for r in reader]
