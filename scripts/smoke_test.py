"""冒烟：测量 + 纳入判定 + 随访逻辑。"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faf_measure import config as cfg
from faf_measure.core import load_faf_image, measure_lesions, overlay_masks, save_image
from faf_measure.meta import build_image_meta, parse_path_meta
from faf_measure.export_io import (
    append_measure_csv,
    read_measure_table,
    upsert_measure_xlsx,
    write_progression_csv,
    write_progression_xlsx,
)
from faf_measure.progression import (
    VisitRow,
    build_progression_pairs,
    run_progression_report,
    summarize_progression,
)


def auto_refs(gray: np.ndarray):
    h, w = gray.shape
    fov = np.zeros_like(gray)
    cv2.circle(fov, (w // 2, h // 2), min(w, h) // 2 - 2, 255, -1)
    disc = np.zeros_like(gray)
    cv2.ellipse(disc, (int(w * 0.78), h // 2), (28, 35), 0, 0, 360, 255, -1)
    disc[fov == 0] = 0
    bg = np.zeros_like(gray)
    cv2.rectangle(bg, (int(w * 0.15), int(h * 0.12)), (int(w * 0.28), int(h * 0.22)), 255, -1)
    bg[fov == 0] = 0
    bg[disc > 0] = 0
    roi = np.zeros_like(gray)
    cv2.circle(roi, (int(w * 0.42), int(h * 0.50)), int(min(w, h) * 0.22), 255, -1)
    return disc, bg, roi


def main():
    sample = ROOT / "FAF筛选后" / "OD" / "26" / "20250110114913068_100002_106_4677.jpg"
    if not sample.exists():
        imgs = list((ROOT / "FAF筛选后").rglob("*.jpg"))
        sample = imgs[0]

    print("=== meta ===")
    print(parse_path_meta(sample))
    meta = build_image_meta(sample, assume_55_baf=True)
    print(meta)

    print("=== measure ===")
    gray, bgr, _ = load_faf_image(sample)
    disc, bg, roi = auto_refs(gray)
    result, ddaf, qdaf, _ = measure_lesions(
        gray,
        disc,
        bg,
        analysis_mask=roi,
        image_path=str(sample),
        meta=meta,
        dark_ref_type="disc",
        well_defined=True,
        exclude_if_border=True,
    )
    print(
        f"eligible={result.eligible} reason={result.exclude_reason!r}\n"
        f"DDAF={result.ddaf_area_mm2:.4f} QDAF={result.qdaf_area_mm2:.4f} "
        f"TDAF={result.tdaf_area_mm2:.4f} border={result.border_touch} "
        f"max_diam={result.max_lesion_diameter_um:.1f}"
    )
    assert result.patient_id == "26"
    assert result.eye == "OD"
    assert result.is_55_baf
    assert result.um_per_px == cfg.UM_PER_PX

    out = ROOT / "_smoke_out"
    out.mkdir(exist_ok=True)
    vis = overlay_masks(bgr, ddaf, qdaf)
    save_image(out / "smoke_overlay.png", vis)

    # 规范 CSV + XLSX
    csv_path = out / "faf_measurements.csv"
    xlsx_path = out / "faf_measurements.xlsx"
    if csv_path.exists():
        csv_path.unlink()
    if xlsx_path.exists():
        xlsx_path.unlink()
    r1 = {**result.to_row(), "visit_date": "2022-08-25", "ddaf_area_mm2": 1.0,
          "qdaf_area_mm2": 2.0, "tdaf_area_mm2": 3.0, "eligible": True, "saved_at": "t1"}
    r2 = {**result.to_row(), "visit_date": "2025-01-10", "ddaf_area_mm2": 1.5,
          "qdaf_area_mm2": 1.2, "tdaf_area_mm2": 2.7, "eligible": True, "saved_at": "t2"}
    r3 = {**result.to_row(), "visit_date": "2025-06-01", "ddaf_area_mm2": 1.8,
          "qdaf_area_mm2": 1.0, "tdaf_area_mm2": 2.8, "eligible": True, "saved_at": "t3"}
    for r in (r1, r2, r3):
        append_measure_csv(csv_path, r)
        upsert_measure_xlsx(xlsx_path, r)
    loaded = read_measure_table(csv_path)
    assert loaded[0]["eligible"] == "是"
    assert "患者ID" in open(csv_path, encoding="utf-8-sig").readline()
    assert xlsx_path.exists()

    visits = [
        VisitRow("26", "OD", "2022-08-25", "a", 1.0, 2.0, 3.0, True, False),
        VisitRow("26", "OD", "2025-01-10", "b", 1.5, 1.2, 2.7, True, False),
        VisitRow("26", "OD", "2025-06-01", "c", 1.8, 1.0, 2.8, True, False),
    ]
    pairs = build_progression_pairs(visits)
    print("=== progression ===")
    print(summarize_progression(pairs))
    write_progression_csv(out / "faf_progression.csv", [p.to_row() for p in pairs])
    write_progression_xlsx(
        out / "faf_progression.xlsx",
        [p.to_row() for p in pairs],
        summarize_progression(pairs),
    )
    pairs2, summary, cout, xout = run_progression_report(csv_path, out / "faf_progression2.csv", out / "faf_progression2.xlsx")
    print(summary)
    assert len(pairs) == 2
    assert pairs[0].logic_ok is False
    assert pairs[1].logic_ok is True
    assert cout.exists() and xout.exists()
    assert len(pairs2) == 2
    print("ALL SMOKE OK")


if __name__ == "__main__":
    main()
