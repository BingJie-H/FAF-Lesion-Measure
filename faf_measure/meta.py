"""从路径与 Heidelberg 底栏解析患者/眼别/日期/55° 等信息。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import config as cfg


@dataclass
class ImageMeta:
    image_path: str
    patient_id: str = ""
    eye: str = ""  # OD / OS
    visit_date: str = ""  # YYYY-MM-DD
    visit_date_iso: str = ""
    modality: str = ""  # BAF
    fov_deg: Optional[int] = None
    art: str = ""
    caption_text: str = ""
    is_55_baf: bool = False
    parse_notes: str = ""

    def to_row(self) -> dict:
        return asdict(self)


_DATE_PATH = re.compile(r"(20\d{2})(\d{2})(\d{2})")
_DATE_CAP1 = re.compile(r"(20\d{2})[/-](\d{1,2})[/-](\d{1,2})")
_DATE_CAP2 = re.compile(r"(20\d{2})(\d{2})(\d{2})")
_EYE = re.compile(r"\b(OD|OS)\b", re.I)
_FOV = re.compile(r"(\d{2})\s*°")
_BAF = re.compile(r"\bBAF\b", re.I)
_ART = re.compile(r"ART\s*\(\s*(\d+)\s*\)", re.I)


def _fmt_date(y: int, m: int, d: int) -> str:
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return ""


def parse_path_meta(path: str | Path) -> dict:
    """FAF筛选后/OD/26/xxx.jpg → eye, patient_id, date from filename。"""
    path = Path(path)
    parts = list(path.parts)
    eye = ""
    patient_id = ""
    # 向上找 OD/OS
    for i, p in enumerate(parts):
        if p.upper() in ("OD", "OS"):
            eye = p.upper()
            if i + 1 < len(parts):
                patient_id = parts[i + 1]
            break
    visit = ""
    m = _DATE_PATH.search(path.name)
    if m:
        visit = _fmt_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    # 兼容 20240418-OD.jpg
    if not visit:
        m2 = re.search(r"(20\d{6})", path.stem)
        if m2:
            s = m2.group(1)
            visit = _fmt_date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    if not eye:
        m3 = _EYE.search(path.name)
        if m3:
            eye = m3.group(1).upper()
    return {"patient_id": patient_id, "eye": eye, "visit_date": visit}


def extract_caption_text(raw_bgr: np.ndarray) -> str:
    """底栏 OCR 不可用时，用简单启发式：多数导出已含可解析的白字；此处返回空并靠路径。
    若安装了 easyocr/pytesseract 可扩展；当前用亮度投影确认底栏存在，文本靠文件名+可选人工。
    """
    h, w = raw_bgr.shape[:2]
    if h <= w:
        return ""
    strip = raw_bgr[w:, :, :]
    # 不依赖 OCR：返回占位，真正 FOV 从路径/文件名推断；GUI 可人工确认
    # 尝试用阈值找白色文字连通域数量作为“有底栏”信号
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    return f"[caption_strip {strip.shape[1]}x{strip.shape[0]} mean={gray.mean():.1f}]"


def parse_caption_string(text: str) -> dict:
    out = {
        "visit_date": "",
        "eye": "",
        "modality": "",
        "fov_deg": None,
        "art": "",
        "is_55_baf": False,
    }
    if not text:
        return out
    m = _DATE_CAP1.search(text)
    if m:
        out["visit_date"] = _fmt_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    else:
        m = _DATE_CAP2.search(text.replace(" ", ""))
        if m:
            out["visit_date"] = _fmt_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _EYE.search(text)
    if m:
        out["eye"] = m.group(1).upper()
    if _BAF.search(text):
        out["modality"] = "BAF"
    m = _FOV.search(text)
    if m:
        out["fov_deg"] = int(m.group(1))
    m = _ART.search(text)
    if m:
        out["art"] = m.group(1)
    out["is_55_baf"] = out["modality"] == "BAF" and out["fov_deg"] == cfg.REQUIRED_FOV_DEG
    return out


def try_ocr_caption(raw_bgr: np.ndarray) -> str:
    """可选 OCR；失败则返回空字符串。"""
    h, w = raw_bgr.shape[:2]
    if h <= w + 5:
        return ""
    strip = raw_bgr[min(w, h - 1) :, :]
    # 放大底栏利于 OCR
    strip = cv2.resize(strip, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    text = ""
    try:
        import pytesseract  # type: ignore

        text = pytesseract.image_to_string(gray, config="--psm 6")
    except Exception:
        try:
            # Windows 常见路径
            import pytesseract  # type: ignore

            pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            text = pytesseract.image_to_string(gray, config="--psm 6")
        except Exception:
            text = ""
    return " ".join(text.split())


def load_raw_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return raw


def build_image_meta(
    path: str | Path,
    caption_override: str = "",
    assume_55_baf: bool = True,
) -> ImageMeta:
    """汇总路径 + 可选 OCR/人工字幕 → ImageMeta。"""
    path = Path(path)
    raw = load_raw_image(path)
    path_info = parse_path_meta(path)

    caption = caption_override.strip()
    if not caption:
        caption = try_ocr_caption(raw)
    cap_info = parse_caption_string(caption)

    eye = cap_info["eye"] or path_info["eye"]
    visit = cap_info["visit_date"] or path_info["visit_date"]
    modality = cap_info["modality"]
    fov = cap_info["fov_deg"]
    notes = []

    # 数据集均为 Heidelberg BAF 55° 筛选后；OCR 失败时按文档默认 55° BAF
    if not modality and assume_55_baf:
        modality = cfg.REQUIRED_MODALITY
        notes.append("模态未从底栏解析，按筛选集默认 BAF")
    if fov is None and assume_55_baf:
        fov = cfg.REQUIRED_FOV_DEG
        notes.append("视野角未从底栏解析，按筛选集默认 55°")

    is_55 = modality.upper() == cfg.REQUIRED_MODALITY and fov == cfg.REQUIRED_FOV_DEG
    if not is_55:
        notes.append(f"非{cfg.REQUIRED_FOV_DEG}° {cfg.REQUIRED_MODALITY}，按纳入标准应排除")

    return ImageMeta(
        image_path=str(path),
        patient_id=path_info["patient_id"],
        eye=eye,
        visit_date=visit,
        visit_date_iso=visit,
        modality=modality,
        fov_deg=fov,
        art=cap_info.get("art", ""),
        caption_text=caption,
        is_55_baf=is_55,
        parse_notes="; ".join(notes),
    )


def parse_visit_datetime(visit_date: str) -> Optional[datetime]:
    if not visit_date:
        return None
    s = visit_date.strip()
    candidates = [
        (s[:10], "%Y-%m-%d"),
        (s[:10], "%Y/%m/%d"),
        (s[:8], "%Y%m%d"),
    ]
    for text, fmt in candidates:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None
