"""随访面积变化：DDAF/TDAF 应扩大；QDAF 允许变小；可生成变化叠加图。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from . import config as cfg
from .core import (
    load_binary_mask,
    load_faf_image,
    overlay_progression_change,
    save_image,
)
from .export_io import read_measure_table, write_progression_csv, write_progression_xlsx
from .meta import parse_visit_datetime


@dataclass
class VisitRow:
    patient_id: str
    eye: str
    visit_date: str
    image_path: str
    ddaf_area_mm2: float
    qdaf_area_mm2: float
    tdaf_area_mm2: float
    eligible: bool
    border_touch: bool
    exclude_reason: str = ""
    overlay_file: str = ""
    mask_ddaf_file: str = ""
    mask_qdaf_file: str = ""
    result_dir: str = ""  # 测量 CSV 所在目录，用于解析相对掩膜路径


@dataclass
class ProgressionPair:
    patient_id: str
    eye: str
    date_earlier: str
    date_later: str
    image_earlier: str
    image_later: str
    ddaf_earlier: float
    ddaf_later: float
    delta_ddaf: float
    qdaf_earlier: float
    qdaf_later: float
    delta_qdaf: float
    tdaf_earlier: float
    tdaf_later: float
    delta_tdaf: float
    ddaf_expanded: bool
    tdaf_expanded: bool
    qdaf_may_shrink_ok: bool
    logic_ok: bool
    logic_note: str
    change_overlay_file: str = ""
    # 内部：生成变化图用
    _earlier: Optional[VisitRow] = field(default=None, repr=False, compare=False)
    _later: Optional[VisitRow] = field(default=None, repr=False, compare=False)

    def to_row(self) -> dict:
        d = asdict(self)
        d.pop("_earlier", None)
        d.pop("_later", None)
        return d


def _f(v, default=0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _b(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "是")


def load_measurement_csv(path: str | Path) -> List[VisitRow]:
    """支持中文/英文表头的 CSV，以及测量结果 XLSX。"""
    path = Path(path)
    result_dir = str(path.parent)
    rows: List[VisitRow] = []
    for r in read_measure_table(path):
        rows.append(
            VisitRow(
                patient_id=str(r.get("patient_id", "")).strip(),
                eye=str(r.get("eye", "")).strip().upper(),
                visit_date=str(r.get("visit_date", "")).strip(),
                image_path=str(r.get("image_path", "")).strip(),
                ddaf_area_mm2=_f(r.get("ddaf_area_mm2")),
                qdaf_area_mm2=_f(r.get("qdaf_area_mm2")),
                tdaf_area_mm2=_f(r.get("tdaf_area_mm2")),
                eligible=_b(r.get("eligible", True)),
                border_touch=_b(r.get("border_touch", False)),
                exclude_reason=str(r.get("exclude_reason", "")),
                overlay_file=str(r.get("overlay_file", "") or "").strip(),
                mask_ddaf_file=str(r.get("mask_ddaf_file", "") or "").strip(),
                mask_qdaf_file=str(r.get("mask_qdaf_file", "") or "").strip(),
                result_dir=result_dir,
            )
        )
    return rows


def _sort_key(v: VisitRow):
    dt = parse_visit_datetime(v.visit_date)
    return (dt or parse_visit_datetime("1900-01-01"), v.image_path)


def build_progression_pairs(
    visits: Iterable[VisitRow],
    only_eligible: bool = True,
) -> List[ProgressionPair]:
    """同一 patient_id + eye 按日期排序，相邻随访成对比较。"""
    by_key: dict[tuple[str, str], list[VisitRow]] = {}
    for v in visits:
        if only_eligible and not v.eligible:
            continue
        if not v.patient_id or not v.eye:
            continue
        by_key.setdefault((v.patient_id, v.eye), []).append(v)

    pairs: List[ProgressionPair] = []
    eps = cfg.PROGRESSION_EPS_MM2
    for (pid, eye), group in sorted(by_key.items()):
        group = sorted(group, key=_sort_key)
        # 同日多张：保留最后一条
        dedup: list[VisitRow] = []
        for v in group:
            if dedup and dedup[-1].visit_date == v.visit_date:
                dedup[-1] = v
            else:
                dedup.append(v)
        for a, b in zip(dedup, dedup[1:]):
            d_ddaf = b.ddaf_area_mm2 - a.ddaf_area_mm2
            d_qdaf = b.qdaf_area_mm2 - a.qdaf_area_mm2
            d_tdaf = b.tdaf_area_mm2 - a.tdaf_area_mm2
            ddaf_exp = d_ddaf >= -eps
            tdaf_exp = d_tdaf >= -eps
            qdaf_ok = True
            notes = []
            if not ddaf_exp:
                notes.append(f"DDAF未扩大(Δ={d_ddaf:.4f})")
            if not tdaf_exp:
                notes.append(f"TDAF未扩大(Δ={d_tdaf:.4f})")
            if d_qdaf < -eps:
                notes.append(f"QDAF缩小(Δ={d_qdaf:.4f}，允许)")
            elif d_qdaf > eps:
                notes.append(f"QDAF增大(Δ={d_qdaf:.4f})")
            logic_ok = ddaf_exp and tdaf_exp
            pairs.append(
                ProgressionPair(
                    patient_id=pid,
                    eye=eye,
                    date_earlier=a.visit_date,
                    date_later=b.visit_date,
                    image_earlier=a.image_path,
                    image_later=b.image_path,
                    ddaf_earlier=a.ddaf_area_mm2,
                    ddaf_later=b.ddaf_area_mm2,
                    delta_ddaf=d_ddaf,
                    qdaf_earlier=a.qdaf_area_mm2,
                    qdaf_later=b.qdaf_area_mm2,
                    delta_qdaf=d_qdaf,
                    tdaf_earlier=a.tdaf_area_mm2,
                    tdaf_later=b.tdaf_area_mm2,
                    delta_tdaf=d_tdaf,
                    ddaf_expanded=ddaf_exp,
                    tdaf_expanded=tdaf_exp,
                    qdaf_may_shrink_ok=qdaf_ok,
                    logic_ok=logic_ok,
                    logic_note="; ".join(notes) if notes else "符合：DDAF/TDAF扩大",
                    _earlier=a,
                    _later=b,
                )
            )
    return pairs


def summarize_progression(pairs: List[ProgressionPair]) -> str:
    if not pairs:
        return "无可用随访对（需要同一患者+眼别、至少2次且 eligible=True 的测量）。"
    n = len(pairs)
    ok = sum(1 for p in pairs if p.logic_ok)
    lines = [
        f"随访对数量: {n}",
        f"符合 DDAF/TDAF 扩大: {ok}/{n} ({100*ok/n:.1f}%)",
        f"DDAF 平均Δ: {sum(p.delta_ddaf for p in pairs)/n:.4f} mm²",
        f"QDAF 平均Δ: {sum(p.delta_qdaf for p in pairs)/n:.4f} mm²",
        f"TDAF 平均Δ: {sum(p.delta_tdaf for p in pairs)/n:.4f} mm²",
        "",
        "不符合扩大逻辑的对:",
    ]
    bad = [p for p in pairs if not p.logic_ok]
    if not bad:
        lines.append("  （无）")
    else:
        for p in bad[:30]:
            lines.append(
                f"  {p.patient_id}/{p.eye} {p.date_earlier}→{p.date_later}: {p.logic_note}"
            )
        if len(bad) > 30:
            lines.append(f"  … 另有 {len(bad)-30} 对")
    return "\n".join(lines)


def _resolve_mask(v: VisitRow, kind: str) -> Optional[Path]:
    """kind = ddaf | qdaf。优先表内文件名，其次按 overlay 名推断。"""
    base = Path(v.result_dir) if v.result_dir else Path(".")
    name = v.mask_ddaf_file if kind == "ddaf" else v.mask_qdaf_file
    if name:
        p = Path(name)
        if not p.is_absolute():
            p = base / p
        if p.exists():
            return p
    # 从叠加图文件名推断：xxx_overlay_ts.png → xxx_ddaf_ts.png
    if v.overlay_file:
        ov = Path(v.overlay_file)
        if not ov.is_absolute():
            ov = base / ov
        stem = ov.name
        if "_overlay_" in stem:
            cand = ov.with_name(stem.replace("_overlay_", f"_{kind}_"))
            if cand.exists():
                return cand
    return None


def generate_change_overlays(
    pairs: List[ProgressionPair],
    out_dir: str | Path,
) -> tuple[int, int]:
    """根据前后次掩膜生成随访变化图。返回 (成功数, 跳过数)。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = skip = 0
    for p in pairs:
        a, b = p._earlier, p._later
        if a is None or b is None:
            skip += 1
            continue
        ddaf_a = _resolve_mask(a, "ddaf")
        qdaf_a = _resolve_mask(a, "qdaf")
        ddaf_b = _resolve_mask(b, "ddaf")
        qdaf_b = _resolve_mask(b, "qdaf")
        if not (ddaf_a and qdaf_a and ddaf_b and qdaf_b):
            skip += 1
            continue
        if not b.image_path or not Path(b.image_path).exists():
            skip += 1
            continue
        try:
            ma_d = load_binary_mask(ddaf_a)
            ma_q = load_binary_mask(qdaf_a)
            mb_d = load_binary_mask(ddaf_b)
            mb_q = load_binary_mask(qdaf_b)
            if ma_d is None or ma_q is None or mb_d is None or mb_q is None:
                skip += 1
                continue
            earlier_tdaf = ((ma_d > 0) | (ma_q > 0)).astype(np.uint8) * 255
            gray, bgr, _ = load_faf_image(b.image_path)
            vis = overlay_progression_change(
                bgr, earlier_tdaf, mb_d, mb_q, gray_later=gray
            )
            # 标题条
            title = f"{p.patient_id}/{p.eye} {p.date_earlier}->{p.date_later} dT={p.delta_tdaf:+.3f}"
            cv2.putText(
                vis, title, (12, vis.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
            )
            safe_a = p.date_earlier.replace(":", "").replace("/", "-")
            safe_b = p.date_later.replace(":", "").replace("/", "-")
            fname = f"{p.patient_id}_{p.eye}_{safe_a}_to_{safe_b}_change.png"
            save_image(out_dir / fname, vis)
            p.change_overlay_file = fname
            ok += 1
        except Exception:
            skip += 1
    return ok, skip


def run_progression_report(
    measurement_csv: str | Path,
    output_csv: Optional[str | Path] = None,
    output_xlsx: Optional[str | Path] = None,
    only_eligible: bool = True,
    make_change_overlays: bool = True,
) -> Tuple[List[ProgressionPair], str, Path, Path]:
    """返回 (pairs, summary, csv路径, xlsx路径)。输入可为 csv 或 xlsx。"""
    measurement_csv = Path(measurement_csv)
    visits = load_measurement_csv(measurement_csv)
    pairs = build_progression_pairs(visits, only_eligible=only_eligible)
    if output_csv is None:
        output_csv = measurement_csv.with_name("faf_progression.csv")
    if output_xlsx is None:
        output_xlsx = measurement_csv.with_name("faf_progression.xlsx")

    overlay_note = ""
    if make_change_overlays and pairs:
        change_dir = measurement_csv.parent / "progression_overlays"
        n_ok, n_skip = generate_change_overlays(pairs, change_dir)
        overlay_note = (
            f"\n变化叠加图: {change_dir}（成功 {n_ok}，跳过 {n_skip}；"
            "跳过多为缺掩膜——请用新版软件「保存结果」后重跑随访）"
            "\n图例: 红=重叠/基线 绿=进展新增 黄=缩小消失"
        )

    summary = summarize_progression(pairs) + overlay_note
    rows = [p.to_row() for p in pairs]
    csv_out = write_progression_csv(output_csv, rows)
    xlsx_out = write_progression_xlsx(output_xlsx, rows, summary_text=summary)
    return pairs, summary, csv_out, xlsx_out
