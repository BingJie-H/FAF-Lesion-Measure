"""示范批测：自动粗定位视盘/背景/中心分析区 → 出面积与叠加图。
注意：仅用于演示识别能力，复杂例仍建议人工 ROI。
"""

from __future__ import annotations

import sys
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
from faf_measure.export_io import append_measure_csv, upsert_measure_xlsx  # noqa: E402
from faf_measure.meta import build_image_meta  # noqa: E402

OUT = ROOT / "_demo_measure"


def auto_refs(gray: np.ndarray, eye_hint: str = "OD"):
    """粗自动参考：视盘在鼻侧（OD偏右，OS偏左）；背景取对侧亮区；ROI取中心低荧光团。"""
    h, w = gray.shape
    fov = circular_fov_mask(gray.shape) > 0
    g = gray.astype(np.float32)

    # --- 视盘：半侧最暗较大连通域 ---
    disc = np.zeros_like(gray, np.uint8)
    if eye_hint.upper() == "OS":
        side = g.copy()
        side[:, w // 2 :] = 255
        x0 = 0
    else:
        side = g.copy()
        side[:, : w // 2] = 255
        x0 = w // 2
    side[~fov] = 255
    # Otsu on side
    side_u8 = np.clip(side, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(side_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th[~fov] = 0
    if eye_hint.upper() == "OS":
        th[:, w // 2 :] = 0
    else:
        th[:, : w // 2] = 0
    n, lab, st, cents = cv2.connectedComponentsWithStats(th, 8)
    best, best_s = None, -1.0
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 180 or area > 0.06 * h * w:
            continue
        cx, cy = cents[i]
        # 偏好靠近水平中线、且够圆
        ww, hh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        roundness = min(ww, hh) / max(ww, hh)
        score = area * roundness - abs(cy - h / 2) * 3
        if score > best_s:
            best_s, best = score, i
    if best is not None:
        disc[lab == best] = 255
        disc = cv2.dilate(disc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    else:
        # 回退椭圆
        cx = int(w * (0.22 if eye_hint.upper() == "OS" else 0.78))
        cv2.ellipse(disc, (cx, h // 2), (30, 36), 0, 0, 360, 255, -1)
    disc[~fov] = 0

    # --- 背景：远离视盘的中上亮斑 ---
    bg = np.zeros_like(gray, np.uint8)
    if eye_hint.upper() == "OS":
        cv2.rectangle(bg, (int(w * 0.62), int(h * 0.12)), (int(w * 0.78), int(h * 0.24)), 255, -1)
    else:
        cv2.rectangle(bg, (int(w * 0.15), int(h * 0.12)), (int(w * 0.30), int(h * 0.24)), 255, -1)
    bg[~fov] = 0
    bg[disc > 0] = 0

    # --- 分析 ROI：中心区域低荧光最大团（排除视盘）---
    work = g.copy()
    work[disc > 0] = 255
    work[~fov] = 255
    # 相对背景暗
    bg_mean = float(np.median(gray[bg > 0])) if np.any(bg) else float(np.median(gray[fov]))
    hypo = ((gray < bg_mean - 12) & fov & (disc == 0)).astype(np.uint8) * 255
    hypo = cv2.morphologyEx(hypo, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    hypo = cv2.morphologyEx(hypo, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, cents = cv2.connectedComponentsWithStats(hypo, 8)
    roi = np.zeros_like(gray, np.uint8)
    # 只取最靠近黄斑中心、面积适中的 1 块，小幅膨胀（避免吃进全图斑点）
    cands = []
    mac_x, mac_y = w * (0.42 if eye_hint.upper() == "OD" else 0.58), h * 0.5
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        if area < 500 or area > 0.12 * h * w:
            continue
        cx, cy = cents[i]
        dist = float(np.hypot(cx - mac_x, cy - mac_y))
        if dist > min(w, h) * 0.28:
            continue
        cands.append((dist / (area ** 0.5 + 1e-3), i, area, dist))
    cands.sort()
    if cands:
        roi[lab == cands[0][1]] = 255
        roi = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    else:
        cv2.circle(roi, (int(mac_x), int(mac_y)), int(min(w, h) * 0.12), 255, -1)
    # 强制离开扫描圆缘，减少假贴边
    erode_fov = cv2.erode((fov.astype(np.uint8) * 255), np.ones((21, 21), np.uint8))
    roi[erode_fov == 0] = 0
    roi[disc > 0] = 0
    return disc, bg, roi


def pick_samples() -> list[Path]:
    """清晰 + 复杂 + 早期 混合抽样。"""
    data = ROOT / "FAF筛选后"
    wanted = [
        data / "OD" / "26" / "20180427152141142_100002_106_499.jpg",  # may fuzzy
        data / "OD" / "26",
        data / "OD" / "15",
        data / "OS" / "15",
        data / "OD" / "37",
        data / "OS" / "5",
        data / "OD" / "4",
        data / "OS" / "34",
        data / "OS" / "63",
        data / "OD" / "48",
    ]
    out: list[Path] = []
    for w in wanted:
        if w.is_file() and w.exists():
            out.append(w)
        elif w.is_dir():
            files = sorted(
                [p for p in w.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}]
            )
            if not files:
                continue
            # 最早 + 最晚各一张
            out.append(files[0])
            if len(files) > 1:
                out.append(files[-1])
    # 去重保序
    seen = set()
    uniq = []
    for p in out:
        if str(p) not in seen:
            seen.add(str(p))
            uniq.append(p)
    return uniq[:14]


def main():
    OUT.mkdir(exist_ok=True)
    csv_path = OUT / "faf_measurements.csv"
    xlsx_path = OUT / "faf_measurements.xlsx"
    for p in (csv_path, xlsx_path):
        if p.exists():
            p.unlink()

    samples = pick_samples()
    print(f"samples: {len(samples)}")
    lines = ["# FAF 自动粗测演示（非临床诊断）\n"]

    for i, path in enumerate(samples):
        eye = "OS" if "/OS/" in str(path).replace("\\", "/") or "\\OS\\" in str(path) else "OD"
        meta = build_image_meta(path, assume_55_baf=True)
        gray, bgr, _ = load_faf_image(path)
        disc, bg, roi = auto_refs(gray, eye_hint=meta.eye or eye)

        try:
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
        except Exception as e:
            print("FAIL", path.name, e)
            lines.append(f"- {path.parent.name}/{path.name}: 失败 {e}\n")
            continue

        vis = overlay_masks(bgr, ddaf, qdaf)
        vis = draw_contours_overlay(vis, ddaf, qdaf)
        # 画参考
        for mask, color in ((disc, (0, 200, 255)), (bg, (0, 255, 0)), (roi, (255, 180, 0))):
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, color, 2)
        tag = "IN" if result.eligible else "EX"
        cv2.putText(
            vis,
            f"{tag} D{result.ddaf_area_mm2:.2f} Q{result.qdaf_area_mm2:.2f} T{result.tdaf_area_mm2:.2f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255) if result.eligible else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        stem = f"{i:02d}_{meta.eye or eye}_{meta.patient_id}_{meta.visit_date or 'nodate'}"
        overlay_path = OUT / f"{stem}_overlay.jpg"
        save_image(overlay_path, vis)

        row = result.to_row()
        row["saved_at"] = "demo_auto"
        row["overlay_file"] = overlay_path.name
        row["notes"] = (row.get("notes") or "") + "; 自动粗ROI演示"
        append_measure_csv(csv_path, row)
        upsert_measure_xlsx(xlsx_path, row)

        print(
            f"[{i}] {meta.eye}/{meta.patient_id} {meta.visit_date} "
            f"elig={result.eligible} TDAF={result.tdaf_area_mm2:.3f} "
            f"D={result.ddaf_area_mm2:.3f} Q={result.qdaf_area_mm2:.3f} "
            f"border={result.border_touch}"
        )
        lines.append(
            f"- **{meta.eye}/{meta.patient_id}** `{meta.visit_date}`  "
            f"纳入={'是' if result.eligible else '否'}  "
            f"DDAF={result.ddaf_area_mm2:.3f}  QDAF={result.qdaf_area_mm2:.3f}  "
            f"TDAF={result.tdaf_area_mm2:.3f} mm²  "
            f"{'贴边' if result.border_touch else ''}  "
            f"→ `{overlay_path.name}`\n"
        )

    summary = OUT / "README_演示说明.txt"
    summary.write_text(
        "FAF 自动粗测演示\n"
        "================\n"
        "黄=自动视盘参考  绿=背景  蓝=分析区ROI  红=DDAF  橙=QDAF\n"
        "这是程序自动框选，复杂斑点/多灶例可能偏大或偏碎，正式分析请用 GUI 手调 ROI。\n\n"
        + "".join(lines),
        encoding="utf-8",
    )
    print("done ->", OUT)


if __name__ == "__main__":
    main()
