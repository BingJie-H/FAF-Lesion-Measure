"""粗扫 FAF筛选后：复杂度启发式 + 缩略图拼图（非临床金标准）。"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "FAF筛选后"
OUT = ROOT / "_review"


def load_fov(p: Path) -> np.ndarray:
    raw = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = raw.shape
    s = min(w, h, 768)
    return raw[0:s, 0:s]


def circ(shape):
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (w // 2, h // 2), min(w, h) // 2 - 2, 255, -1)
    return m > 0


def main():
    OUT.mkdir(exist_ok=True)
    files = [p for p in DATA.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png"}]
    rows = []
    for p in files:
        g = load_fov(p)
        m = circ(g.shape)
        vals = g[m].astype(np.float32)
        disc_roi = g[:, int(g.shape[1] * 0.65) :]
        dm = m[:, int(g.shape[1] * 0.65) :]
        disc_dark = float(np.percentile(disc_roi[dm], 10)) if np.any(dm) else 0.0
        bg = float(np.median(vals))
        gap = max(bg - disc_dark, 1.0)
        dark = float((vals < (bg - max(8.0, 0.25 * gap))).mean() * 100)
        very = float((vals < (disc_dark + 0.15 * gap + 1)).mean() * 100)
        blur = cv2.GaussianBlur(g, (0, 0), 1.2)
        speckle = float(np.std((g.astype(np.float32) - blur)[m]))
        er = cv2.erode((m.astype(np.uint8) * 255), np.ones((9, 9), np.uint8))
        band = m & (er == 0)
        border_dark = float((g[band] < bg - 10).mean() * 100) if np.any(band) else 0.0

        eye, patient = "?", "?"
        parts = p.parts
        for i, x in enumerate(parts):
            if x.upper() in ("OD", "OS"):
                eye = x.upper()
                patient = parts[i + 1] if i + 1 < len(parts) else "?"
                break

        score = 0
        if dark > 8:
            score += 1
        if dark > 18:
            score += 1
        if speckle > 12:
            score += 1
        if border_dark > 15:
            score += 1
        if very > 5:
            score += 1

        if dark < 3 and very < 1.5:
            bucket = "likely_mild_or_normal"
        elif score >= 3:
            bucket = "complex"
        elif score >= 2:
            bucket = "moderate"
        else:
            bucket = "clearer_lesion"

        rows.append(
            {
                "eye": eye,
                "patient": patient,
                "name": p.name,
                "bucket": bucket,
                "score": score,
                "dark_pct": round(dark, 2),
                "very_pct": round(very, 2),
                "speckle": round(speckle, 2),
                "border_dark": round(border_dark, 2),
                "bg": round(bg, 1),
                "disc": round(disc_dark, 1),
                "path": str(p),
            }
        )

    print("total", len(rows))
    print("buckets", Counter(r["bucket"] for r in rows))
    print("score", Counter(r["score"] for r in rows))

    picks = []
    for b in ["likely_mild_or_normal", "clearer_lesion", "moderate", "complex"]:
        cand = sorted([r for r in rows if r["bucket"] == b], key=lambda x: (-x["score"], -x["dark_pct"]))
        picks.extend(cand[:4])
    for r in sorted(rows, key=lambda x: -x["border_dark"])[:3]:
        if r not in picks:
            picks.append(r)

    thumbs = []
    for r in picks[:16]:
        g = load_fov(Path(r["path"]))
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        g = cv2.resize(g, (256, 256))
        tag = f"{r['eye']}{r['patient']} {r['bucket'][:7]} d{r['dark_pct']:.0f}"
        cv2.putText(g, tag, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(g)
    while len(thumbs) < 16:
        thumbs.append(np.zeros((256, 256, 3), np.uint8))
    grid = np.vstack([np.hstack(thumbs[i : i + 4]) for i in range(0, 16, 4)])
    cv2.imencode(".jpg", grid)[1].tofile(str(OUT / "montage.jpg"))

    with open(OUT / "complexity_scan.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in sorted(rows, key=lambda x: (-x["score"], -x["dark_pct"])):
            w.writerow(r)

    print("complex examples:")
    for r in sorted(rows, key=lambda x: -x["score"])[:12]:
        print(
            f"  {r['eye']}/{r['patient']} score={r['score']} dark={r['dark_pct']} "
            f"speck={r['speckle']} border={r['border_dark']} {r['name'][:28]}"
        )
    print("wrote", OUT / "montage.jpg")


if __name__ == "__main__":
    main()
