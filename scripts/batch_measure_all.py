"""对 FAF筛选后 全库自动粗测（视盘/背景/中心ROI启发式）。
正式分析仍建议 GUI 手调；本脚本用于批量摸底。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faf_measure.core import (  # noqa: E402
    circular_fov_mask,
    draw_contours_overlay,
    load_faf_image,
    measure_lesions,
    overlay_masks,
    save_image,
)
from faf_measure.export_io import (  # noqa: E402
    MEASURE_COLUMNS,
    append_measure_csv,
    normalize_measure_row,
)
from faf_measure.meta import build_image_meta  # noqa: E402
from faf_measure.progression import run_progression_report  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

OUT = ROOT / "_batch_all"
DATA = ROOT / "FAF筛选后"
SAVE_OVERLAY = True  # 全库叠加图（jpg 压缩）


def auto_refs(gray: np.ndarray, eye_hint: str = "OD"):
    h, w = gray.shape
    fov = circular_fov_mask(gray.shape) > 0
    g = gray.astype(np.float32)
    eye = eye_hint.upper() if eye_hint else "OD"

    disc = np.zeros_like(gray, np.uint8)
    side = g.copy()
    if eye == "OS":
        side[:, w // 2 :] = 255
    else:
        side[:, : w // 2] = 255
    side[~fov] = 255
    side_u8 = np.clip(side, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(side_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th[~fov] = 0
    if eye == "OS":
        th[:, w // 2 :] = 0
    else:
        th[:, : w // 2] = 0
    n, lab, st, cents = cv2.connectedComponentsWithStats(th, 8)
    best, best_s = None, -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 150 or area > 0.08 * h * w:
            continue
        cx, cy = cents[i]
        ww, hh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        roundness = min(ww, hh) / max(ww, hh, 1)
        score = area * roundness - abs(cy - h / 2) * 3
        if score > best_s:
            best_s, best = score, i
    if best is not None:
        disc[lab == best] = 255
        disc = cv2.dilate(disc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    else:
        cx = int(w * (0.22 if eye == "OS" else 0.78))
        cv2.ellipse(disc, (cx, h // 2), (30, 36), 0, 0, 360, 255, -1)
    disc[~fov] = 0

    bg = np.zeros_like(gray, np.uint8)
    # 多块背景候选，取均值最高的一块
    cands = []
    if eye == "OS":
        boxes = [
            (int(w * 0.60), int(h * 0.10), int(w * 0.78), int(h * 0.22)),
            (int(w * 0.55), int(h * 0.70), int(w * 0.75), int(h * 0.82)),
            (int(w * 0.70), int(h * 0.40), int(w * 0.85), int(h * 0.55)),
        ]
    else:
        boxes = [
            (int(w * 0.15), int(h * 0.10), int(w * 0.32), int(h * 0.22)),
            (int(w * 0.18), int(h * 0.70), int(w * 0.35), int(h * 0.82)),
            (int(w * 0.10), int(h * 0.40), int(w * 0.25), int(h * 0.55)),
        ]
    for x1, y1, x2, y2 in boxes:
        patch = np.zeros_like(gray, np.uint8)
        cv2.rectangle(patch, (x1, y1), (x2, y2), 255, -1)
        patch[~fov] = 0
        patch[disc > 0] = 0
        if np.count_nonzero(patch) < 50:
            continue
        cands.append((float(np.median(gray[patch > 0])), patch))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        bg = cands[0][1]
    else:
        cv2.rectangle(bg, (int(w * 0.2), int(h * 0.15)), (int(w * 0.3), int(h * 0.25)), 255, -1)
        bg[~fov] = 0
        bg[disc > 0] = 0

    # 若背景仍不亮于视盘，换次优；仍不行则在圆域内取亮分位小块
    disc_v = float(np.percentile(gray[disc > 0], 10)) if np.any(disc) else 0
    bg_v = float(np.median(gray[bg > 0])) if np.any(bg) else 0
    if bg_v <= disc_v + 2 and len(cands) > 1:
        for mv, patch in cands[1:]:
            if mv > disc_v + 2:
                bg = patch
                bg_v = mv
                break
    if bg_v <= disc_v + 2:
        # 强制：FOV内排除视盘后取最亮 5% 像素的一块矩形近似
        tmp = gray.astype(np.float32).copy()
        tmp[~fov | (disc > 0)] = -1
        flat = tmp[tmp >= 0]
        if flat.size > 100:
            thr = float(np.percentile(flat, 85))
            bright = ((gray >= thr) & fov & (disc == 0)).astype(np.uint8) * 255
            bright = cv2.morphologyEx(
                bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            )
            n2, lab2, st2, _ = cv2.connectedComponentsWithStats(bright, 8)
            best_i, best_a = None, 0
            for i2 in range(1, n2):
                a2 = int(st2[i2, cv2.CC_STAT_AREA])
                if 80 <= a2 <= 5000 and a2 > best_a:
                    best_a, best_i = a2, i2
            if best_i is not None:
                bg = np.zeros_like(gray, np.uint8)
                bg[lab2 == best_i] = 255
                bg_v = float(np.median(gray[bg > 0]))

    work = gray.copy()
    work[disc > 0] = 255
    work[~fov] = 255
    bg_mean = float(np.median(gray[bg > 0])) if np.any(bg) else float(np.median(gray[fov]))
    hypo = ((gray < bg_mean - 12) & fov & (disc == 0)).astype(np.uint8) * 255
    hypo = cv2.morphologyEx(hypo, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    hypo = cv2.morphologyEx(hypo, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, cents = cv2.connectedComponentsWithStats(hypo, 8)
    roi = np.zeros_like(gray, np.uint8)
    mac_x = w * (0.42 if eye == "OD" else 0.58)
    mac_y = h * 0.5
    ranked = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 400 or area > 0.15 * h * w:
            continue
        cx, cy = cents[i]
        dist = float(np.hypot(cx - mac_x, cy - mac_y))
        if dist > min(w, h) * 0.32:
            continue
        ranked.append((dist / (area**0.5 + 1e-3), i))
    ranked.sort()
    if ranked:
        roi[lab == ranked[0][1]] = 255
        roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    else:
        cv2.circle(roi, (int(mac_x), int(mac_y)), int(min(w, h) * 0.12), 255, -1)

    erode_fov = cv2.erode((fov.astype(np.uint8) * 255), np.ones((21, 21), np.uint8))
    roi[erode_fov == 0] = 0
    roi[disc > 0] = 0
    return disc, bg, roi


def list_images() -> list[Path]:
    return sorted(
        p
        for p in DATA.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}
    )


def main():
    OUT.mkdir(exist_ok=True)
    overlay_dir = OUT / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    csv_path = OUT / "faf_measurements.csv"
    xlsx_path = OUT / "faf_measurements.xlsx"
    for p in (csv_path, xlsx_path):
        if p.exists():
            p.unlink()

    files = list_images()
    print(f"total images: {len(files)}")

    ok = fail = elig = zero = 0
    fail_rows = []
    all_rows = []

    for i, path in enumerate(files):
        try:
            meta = build_image_meta(path, assume_55_baf=True)
            gray, bgr, _ = load_faf_image(path)
            eye = meta.eye or (
                "OS"
                if "\\OS\\" in str(path) or "/OS/" in str(path).replace("\\", "/")
                else "OD"
            )
            disc, bg, roi = auto_refs(gray, eye_hint=eye)
            result, ddaf, qdaf, _ = measure_lesions(
                gray,
                disc,
                bg,
                analysis_mask=roi,
                image_path=str(path),
                meta=meta,
                dark_ref_type="disc",
                suppress_vessel=True,
                well_defined=True,
                exclude_if_border=True,
            )
            ok += 1
            if result.eligible:
                elig += 1
            if result.tdaf_area_mm2 <= 0:
                zero += 1

            stem = f"{i:03d}_{meta.eye or eye}_{meta.patient_id}_{meta.visit_date or 'nodate'}"
            overlay_name = ""
            if SAVE_OVERLAY:
                vis = overlay_masks(bgr, ddaf, qdaf)
                vis = draw_contours_overlay(vis, ddaf, qdaf)
                for mask, color in (
                    (disc, (0, 200, 255)),
                    (bg, (0, 255, 0)),
                    (roi, (255, 180, 0)),
                ):
                    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, cnts, -1, color, 1)
                tag = "IN" if result.eligible else "EX"
                cv2.putText(
                    vis,
                    f"{tag} T={result.tdaf_area_mm2:.2f} D={result.ddaf_area_mm2:.2f} Q={result.qdaf_area_mm2:.2f}",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255) if result.eligible else (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                vis_s = cv2.resize(vis, (512, 512), interpolation=cv2.INTER_AREA)
                overlay_name = f"{stem}.jpg"
                save_image(overlay_dir / overlay_name, vis_s)

            row = result.to_row()
            row["saved_at"] = "batch_auto"
            row["overlay_file"] = overlay_name
            row["notes"] = (row.get("notes") or "") + "; 全库自动粗测"
            append_measure_csv(csv_path, row)
            all_rows.append(normalize_measure_row(row))

            if (i + 1) % 25 == 0 or i == 0:
                print(
                    f"[{i+1}/{len(files)}] ok={ok} elig={elig} zero={zero} fail={fail} "
                    f"last={meta.eye}/{meta.patient_id} T={result.tdaf_area_mm2:.2f}"
                )
        except Exception as e:
            fail += 1
            fail_rows.append(f"{path}: {e}")
            print(f"FAIL [{i}] {path.name}: {e}")

    # 一次性写测量 XLSX
    _write_measure_xlsx(xlsx_path, all_rows)

    # 随访
    try:
        pairs, summary, cout, xout = run_progression_report(
            csv_path,
            OUT / "faf_progression.csv",
            OUT / "faf_progression.xlsx",
            only_eligible=True,
        )
    except Exception:
        pairs, summary, cout, xout = [], traceback.format_exc(), "", ""

    report = OUT / "汇总说明.txt"
    report.write_text(
        "\n".join(
            [
                "FAF筛选后 全库自动粗测汇总",
                "========================",
                f"总图数: {len(files)}",
                f"成功测量: {ok}",
                f"失败: {fail}",
                f"纳入(eligible=是): {elig}",
                f"TDAF=0（自动未检出足够灶）: {zero}",
                "",
                "说明：自动框选视盘/背景/中心ROI，复杂斑点与早期灶可能不准。",
                "黄/橙=视盘  绿=背景  蓝=分析区  红=DDAF  橙=QDAF",
                "",
                f"测量表: {csv_path.name} / {xlsx_path.name}",
                f"叠加图目录: overlays/",
                f"随访表: faf_progression.csv / faf_progression.xlsx",
                "",
                "—— 随访摘要 ——",
                summary if isinstance(summary, str) else str(summary),
                "",
                "—— 失败列表 ——",
                *(fail_rows[:80] or ["（无）"]),
                (f"... 另有 {len(fail_rows)-80} 条" if len(fail_rows) > 80 else ""),
            ]
        ),
        encoding="utf-8",
    )
    print("==== DONE ====")
    print(f"ok={ok} fail={fail} elig={elig} zero={zero}")
    print(summary if isinstance(summary, str) else "")
    print("out:", OUT)


def _write_measure_xlsx(path: Path, rows: list[dict]) -> None:
    wb = Workbook()
    info = wb.active
    info.title = "说明"
    info["A1"] = "FAF筛选后全库自动粗测（非临床金标准）"
    info["A1"].font = Font(name="Microsoft YaHei", bold=True, size=14)
    info["A2"] = "视盘/背景/分析区为程序自动选取；复杂例请用 GUI 复核。"
    info["A3"] = "红=DDAF 橙=QDAF；是否纳入按文档：55°BAF、≥300μm、未贴边、边界清晰。"
    info.column_dimensions["A"].width = 90

    ws = wb.create_sheet("测量结果", 1)
    headers = [cn for _en, cn in MEASURE_COLUMNS]
    ens = [en for en, _ in MEASURE_COLUMNS]
    ws.append(headers)
    header_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill("solid", fgColor="2F5496")
    thin = Border(
        left=Side(style="thin", color="B0B0B0"),
        right=Side(style="thin", color="B0B0B0"),
        top=Side(style="thin", color="B0B0B0"),
        bottom=Side(style="thin", color="B0B0B0"),
    )
    ok_fill = PatternFill("solid", fgColor="C6EFCE")
    bad_fill = PatternFill("solid", fgColor="FFC7CE")
    for c in ws[1]:
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal="center", wrap_text=True)
        c.border = thin
    ws.freeze_panes = "A2"
    for r in rows:
        ws.append([r.get(en, "") for en in ens])
    bool_cols = {
        "eligible",
        "inclusion_55_baf_ok",
        "inclusion_not_border",
        "inclusion_min_diameter_ok",
        "inclusion_well_defined",
        "is_55_baf",
    }
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=len(ens)):
        for j, cell in enumerate(row):
            en = ens[j]
            cell.border = thin
            cell.font = Font(name="Microsoft YaHei", size=10)
            if en in bool_cols:
                if cell.value == "是":
                    cell.fill = ok_fill
                elif cell.value == "否":
                    cell.fill = bad_fill
            if en.endswith("mm2") and isinstance(cell.value, (int, float)):
                cell.number_format = "0.0000"
    for i, _ in enumerate(ens, start=1):
        ws.column_dimensions[get_column_letter(i)].width = 14
    ws.auto_filter.ref = ws.dimensions
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


if __name__ == "__main__":
    main()
