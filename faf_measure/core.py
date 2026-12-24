"""FAF 病灶面积测量核心算法（对齐修改思路 / ProgStar）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from . import config as cfg
from .meta import ImageMeta, build_image_meta


Point = Tuple[int, int]
Polygon = Sequence[Point]


@dataclass
class MeasureResult:
    image_path: str
    patient_id: str = ""
    eye: str = ""
    visit_date: str = ""
    modality: str = ""
    fov_deg: Optional[int] = None
    is_55_baf: bool = False

    dark_ref_type: str = "disc"  # disc | vessel
    dark_ref_mean: float = 0.0
    bg_mean: float = 0.0

    ddaf_pixels: int = 0
    qdaf_pixels: int = 0
    tdaf_pixels: int = 0
    ddaf_area_mm2: float = 0.0
    qdaf_area_mm2: float = 0.0
    tdaf_area_mm2: float = 0.0
    ddaf_equiv_diameter_um: float = 0.0
    qdaf_equiv_diameter_um: float = 0.0
    tdaf_equiv_diameter_um: float = 0.0
    n_ddaf_components: int = 0
    n_qdaf_components: int = 0
    max_lesion_diameter_um: float = 0.0

    um_per_px: float = cfg.UM_PER_PX
    border_touch: bool = False

    # 纳入/排除（文档标准）
    eligible: bool = False
    exclude_reason: str = ""
    inclusion_well_defined: bool = True  # 人工确认边界清晰
    inclusion_min_diameter_ok: bool = False
    inclusion_55_baf_ok: bool = False
    inclusion_not_border: bool = False

    notes: str = ""
    components: dict = field(default_factory=dict, repr=False)

    def to_row(self) -> dict:
        d = asdict(self)
        d.pop("components", None)
        return d


def load_faf_image(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (灰度 FOV, 彩色 FOV, 原始整图含底栏)。"""
    path = Path(path)
    raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"无法读取图像: {path}")

    h, w = raw.shape[:2]
    if w >= cfg.FOV_WIDTH_PX and h > cfg.FOV_WIDTH_PX:
        crop_w = min(w, cfg.FOV_WIDTH_PX)
        fov_bgr = raw[0:crop_w, 0:crop_w].copy()
    else:
        side = min(w, h)
        fov_bgr = raw[0:side, 0:side].copy()

    if fov_bgr.shape[0] != fov_bgr.shape[1]:
        s = min(fov_bgr.shape[0], fov_bgr.shape[1])
        fov_bgr = fov_bgr[0:s, 0:s].copy()

    gray = cv2.cvtColor(fov_bgr, cv2.COLOR_BGR2GRAY)
    return gray, fov_bgr, raw


def circular_fov_mask(shape: tuple[int, int], inset: int = cfg.CIRCLE_INSET_PX) -> np.ndarray:
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    r = max(1, min(cx, cy) - inset)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def polygon_mask(shape: tuple[int, int], polygon: Polygon) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if polygon is None or len(polygon) < 3:
        return mask
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def build_disc_exclude_mask(dark_ref_mask: np.ndarray) -> np.ndarray:
    """由视盘参考生成扩大排除区：覆盖盘缘及近盘血管起始段。"""
    m = (dark_ref_mask > 0).astype(np.uint8) * 255
    if not np.any(m):
        return m
    ys, xs = np.where(m > 0)
    cx, cy = float(xs.mean()), float(ys.mean())
    r = float(np.mean(np.hypot(xs - cx, ys - cy)))
    r = max(r, 8.0)
    r_ex = max(r * float(cfg.DISC_EXCLUDE_RADIUS_SCALE), r + float(cfg.DISC_EXCLUDE_MIN_DILATE_PX))
    out = np.zeros_like(m)
    cv2.circle(out, (int(round(cx)), int(round(cy))), int(round(r_ex)), 255, -1)
    dil_px = max(int(cfg.DISC_EXCLUDE_MIN_DILATE_PX), 11)
    dil = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px * 2 + 1, dil_px * 2 + 1)))
    return cv2.bitwise_or(out, dil)


def estimate_roi_local_bg(gray: np.ndarray, work_mask: np.ndarray) -> float:
    """分析区内偏亮组织（高荧光环/残留RPE）灰度，作病灶空间范围参考。"""
    m = work_mask > 0
    if not np.any(m):
        return float(np.median(gray))
    vals = gray[m].astype(np.float32)
    thr = float(np.percentile(vals, cfg.ROI_LOCAL_BG_PERCENTILE))
    bright = vals[vals >= thr]
    if bright.size < 30:
        return float(np.median(vals))
    return float(np.median(bright))


def find_disc_like_mask(gray: np.ndarray, fov: np.ndarray, eye_hint: str = "OD") -> np.ndarray:
    """血管作暗参考时，仍自动找视盘圆斑用于排除（避免把盘涂成病灶）。"""
    h, w = gray.shape[:2]
    g = gray.astype(np.float32)
    side = g.copy()
    if (eye_hint or "OD").upper() == "OS":
        side[:, w // 2 :] = 255
    else:
        side[:, : w // 2] = 255
    side[fov == 0] = 255
    side_u8 = np.clip(side, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(side_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    th[fov == 0] = 0
    if (eye_hint or "OD").upper() == "OS":
        th[:, w // 2 :] = 0
    else:
        th[:, : w // 2] = 0
    n, lab, st, cents = cv2.connectedComponentsWithStats(th, 8)
    best, best_s = None, -1.0
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        if area < 200 or area > 0.06 * h * w:
            continue
        cx, cy = cents[i]
        ww, hh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        roundness = min(ww, hh) / max(ww, hh, 1)
        score = area * roundness - abs(cy - h / 2) * 2
        if score > best_s:
            best_s, best = score, i
    out = np.zeros_like(gray, dtype=np.uint8)
    if best is not None:
        out[lab == best] = 255
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return out


def suppress_vessels(
    gray: np.ndarray,
    work_mask: np.ndarray,
    disc_seed: Optional[np.ndarray] = None,
) -> np.ndarray:
    """检出细长暗血管并排除；可选从视盘向外追踪血管主干。"""
    if not cfg.VESSEL_SUPPRESS:
        return np.zeros(gray.shape, dtype=np.uint8)
    if not np.any(work_mask > 0):
        return np.zeros_like(gray)

    g = gray.astype(np.uint8)
    wm = work_mask > 0
    bh = np.zeros(gray.shape, dtype=np.float32)
    for ksz in (9, 15, 21, 31, 41):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        bh = np.maximum(bh, cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel).astype(np.float32))
    line_resp = np.zeros(gray.shape, dtype=np.float32)
    inv = 255 - g
    for ksz in ((3, 15), (3, 25), (3, 35), (15, 3), (25, 3), (35, 3), (5, 21), (21, 5)):
        ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksz)
        top = cv2.morphologyEx(inv, cv2.MORPH_TOPHAT, ek)
        line_resp = np.maximum(line_resp, top.astype(np.float32))
    score = 0.6 * bh + 0.4 * line_resp
    vals = score[wm]
    thr = float(np.median(vals)) + float(cfg.VESSEL_THRESHOLD_OFFSET)
    thr = max(4.0, thr)
    vessel = ((score > thr) & wm).astype(np.uint8) * 255

    # 从视盘向外：暗且呈线状的连通成分并入血管
    if disc_seed is not None and np.any(disc_seed):
        dark_gate = (g.astype(np.float32) < float(np.percentile(g[wm], 45))).astype(np.uint8) * 255
        dark_gate[~wm] = 0
        # 与 blackhat 候选合并后再做与盘相接的保留
        cand = cv2.bitwise_or(vessel, ((score > thr * 0.75) & wm).astype(np.uint8) * 255)
        cand = cv2.bitwise_and(cand, dark_gate)
        seed = (disc_seed > 0).astype(np.uint8) * 255
        # 形态学重建：从盘缘生长到候选暗线
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        grown = cv2.bitwise_and(seed, cand)
        for _ in range(80):
            nxt = cv2.dilate(grown, kernel)
            nxt = cv2.bitwise_and(nxt, cand)
            if np.array_equal(nxt, grown):
                break
            grown = nxt
        vessel = cv2.bitwise_or(vessel, grown)

    vessel = cv2.morphologyEx(
        vessel, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(vessel, connectivity=8)
    out = np.zeros_like(vessel)
    max_vessel_area = int(0.006 * max(1, np.count_nonzero(work_mask)))
    max_vessel_area = max(150, min(max_vessel_area, 12000))
    disc_touch = None
    if disc_seed is not None and np.any(disc_seed):
        disc_touch = cv2.dilate(
            (disc_seed > 0).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        touches_disc = False
        if disc_touch is not None:
            touches_disc = bool(np.any((labels == i) & (disc_touch > 0)))
        # 细长/小斑，或从视盘长出的暗条，都当血管
        if area <= max_vessel_area and (aspect >= 1.4 or area < 220 or (touches_disc and aspect >= 1.2)):
            out[labels == i] = 255
    dil = max(1, int(cfg.VESSEL_DILATE_PX))
    if dil > 0 and np.any(out):
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil * 2 + 1, dil * 2 + 1)))
    return out


def vessels_near_dark_ref(
    gray: np.ndarray,
    work_mask: np.ndarray,
    dark_ref: float,
    seed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """把灰度接近暗参考、且呈细长结构的区域当血管挖空。
    用血管作 100% 暗参考时，其它血管也接近该灰度，必须排除。
    """
    if not np.any(work_mask > 0):
        return np.zeros(gray.shape, dtype=np.uint8)
    margin = float(cfg.VESSEL_DARK_REF_MARGIN)
    near = (
        (gray.astype(np.float32) <= dark_ref + margin)
        & (work_mask > 0)
    ).astype(np.uint8) * 255
    # 去掉大块圆形暗区（真正萎缩灶），只留细长
    n, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    out = np.zeros_like(near)
    max_area = int(0.008 * max(1, np.count_nonzero(work_mask)))
    max_area = max(200, min(max_area, 15000))
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        # 细长或与种子（视盘/参考血管）相接的暗条
        touch = False
        if seed_mask is not None and np.any(seed_mask):
            touch = bool(np.any((labels == i) & (seed_mask > 0)))
        if area <= max_area and (aspect >= 1.35 or (touch and aspect >= 1.15) or area < 180):
            out[labels == i] = 255
    if np.any(out):
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return out


def grow_peri_lesion(
    core: np.ndarray,
    dark: np.ndarray,
    darker_than_bg: np.ndarray,
    work_mask: np.ndarray,
    punch: np.ndarray,
    min_dark: float,
) -> np.ndarray:
    """从主灶向外生长：环内偏浅但仍比背景暗的灰斑并入病灶范围。"""
    if not np.any(core):
        return core
    allow = (
        (work_mask > 0)
        & (punch == 0)
        & darker_than_bg
        & (dark >= float(min_dark))
    ).astype(np.uint8) * 255
    allow = cv2.bitwise_or(allow, (core > 0).astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grown = (core > 0).astype(np.uint8) * 255
    for _ in range(60):
        nxt = cv2.dilate(grown, kernel)
        nxt = cv2.bitwise_and(nxt, allow)
        if np.array_equal(nxt, grown):
            break
        grown = nxt
    return grown


def prune_disc_vessel_artifacts(
    mask: np.ndarray,
    disc_ex: np.ndarray,
    vessel: np.ndarray,
) -> np.ndarray:
    """剔除贴视盘/血管的细长伪影连通域，保留黄斑区大块病灶。"""
    if not np.any(mask):
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    disc_b = disc_ex > 0
    ves_b = vessel > 0
    for i in range(1, n):
        comp = labels == i
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(w, h) / max(1, min(w, h))
        disc_ov = float(np.count_nonzero(comp & disc_b)) / area
        ves_ov = float(np.count_nonzero(comp & ves_b)) / area
        touches_disc = disc_ov > 0 or (
            np.any(disc_b)
            and np.any(cv2.dilate(comp.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))[disc_b])
        )
        # 大部分落在排除盘/血管上 → 去掉
        if disc_ov >= cfg.PRUNE_DISC_OVERLAP_FRAC:
            continue
        if ves_ov >= cfg.PRUNE_VESSEL_OVERLAP_FRAC:
            continue
        # 从视盘甩出来的细长条 → 去掉
        if touches_disc and aspect >= cfg.PRUNE_DISC_TOUCH_ASPECT:
            continue
        out[comp] = 255
    return out


def darkness_map(gray: np.ndarray, dark_ref: float, bg_mean: float) -> np.ndarray:
    denom = bg_mean - dark_ref
    if denom < 1.0:
        denom = max(bg_mean, 1.0)
        return np.clip((bg_mean - gray.astype(np.float32)) / denom, 0, 2.0)
    return (bg_mean - gray.astype(np.float32)) / denom


def filter_components(
    binary: np.ndarray,
    min_diameter_px: float = cfg.MIN_LESION_DIAMETER_PX,
) -> tuple[np.ndarray, list[dict]]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    kept: list[dict] = []
    min_area = max(cfg.MIN_LESION_AREA_PX, int(np.pi * (min_diameter_px / 2.0) ** 2 * 0.5))

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        diam_px = 2.0 * np.sqrt(area / np.pi)
        if diam_px < min_diameter_px:
            continue
        out[labels == i] = 255
        kept.append(
            {
                "label": i,
                "area_px": area,
                "area_mm2": area * cfg.MM2_PER_PX,
                "equiv_diameter_um": diam_px * cfg.UM_PER_PX,
                "centroid_xy": (float(centroids[i][0]), float(centroids[i][1])),
                "bbox": (
                    int(stats[i, cv2.CC_STAT_LEFT]),
                    int(stats[i, cv2.CC_STAT_TOP]),
                    int(stats[i, cv2.CC_STAT_WIDTH]),
                    int(stats[i, cv2.CC_STAT_HEIGHT]),
                ),
            }
        )
    return out, kept


def touches_fov_border(
    mask: np.ndarray, fov_mask: np.ndarray, band: int = cfg.BORDER_BAND_PX
) -> bool:
    erode = cv2.erode(fov_mask, np.ones((band * 2 + 1, band * 2 + 1), np.uint8))
    border = (fov_mask > 0) & (erode == 0)
    return bool(np.any(mask.astype(bool) & border))


def evaluate_eligibility(
    *,
    is_55_baf: bool,
    border_touch: bool,
    max_lesion_diameter_um: float,
    well_defined: bool,
    tdaf_pixels: int,
    exclude_if_border: bool = cfg.EXCLUDE_IF_BORDER_TOUCH,
) -> tuple[bool, str, dict]:
    """文档纳入标准判定。"""
    reasons = []
    ok_55 = bool(is_55_baf)
    not_border = not border_touch
    ok_border = not_border if exclude_if_border else True
    ok_diam = max_lesion_diameter_um >= cfg.MIN_LESION_DIAMETER_UM - 1e-6 and tdaf_pixels > 0
    ok_defined = bool(well_defined)

    if not ok_55:
        reasons.append(f"非{cfg.REQUIRED_FOV_DEG}° {cfg.REQUIRED_MODALITY}")
    if exclude_if_border and border_touch:
        reasons.append("萎缩触及/超出扫描圆缘，无法确定总范围，按标准排除")
    if not ok_diam:
        reasons.append(f"无直径≥{cfg.MIN_LESION_DIAMETER_UM:.0f}μm的萎缩灶")
    if not ok_defined:
        reasons.append("人工判定边界不清晰，不纳入")

    eligible = ok_55 and ok_border and ok_diam and ok_defined
    return eligible, "; ".join(reasons), {
        "inclusion_55_baf_ok": ok_55,
        "inclusion_not_border": not_border,
        "inclusion_min_diameter_ok": ok_diam,
        "inclusion_well_defined": ok_defined,
    }


def measure_lesions(
    gray: np.ndarray,
    dark_ref_mask: np.ndarray,
    bg_mask: np.ndarray,
    analysis_mask: Optional[np.ndarray] = None,
    exclude_mask: Optional[np.ndarray] = None,
    image_path: str = "",
    meta: Optional[ImageMeta] = None,
    dark_ref_type: str = "disc",
    suppress_vessel: bool = True,
    well_defined: bool = True,
    exclude_if_border: bool = cfg.EXCLUDE_IF_BORDER_TOUCH,
    exclude_disc_zone: bool = True,
) -> tuple[MeasureResult, np.ndarray, np.ndarray, np.ndarray]:
    """
    dark_ref_mask: 视盘或血管（100%暗参考）。
    exclude_mask: 手动排除区（血管/视盘旁误检）。
    返回 (结果, DDAF, QDAF, 分析mask)。若贴边且 exclude，mask 仍给出但 eligible=False。
    """
    if meta is None and image_path:
        meta = build_image_meta(image_path)
    if meta is None:
        meta = ImageMeta(image_path=image_path, is_55_baf=True, modality="BAF", fov_deg=55)

    fov = circular_fov_mask(gray.shape)
    dark_m = (dark_ref_mask > 0) & (fov > 0)
    bg = (bg_mask > 0) & (fov > 0) & (~dark_m)

    if not np.any(dark_m):
        raise ValueError("暗区参考（视盘/血管）无效")
    if not np.any(bg):
        raise ValueError("背景参考区无效")

    dark_ref = float(np.percentile(gray[dark_m], 10))
    bg_mean = float(np.median(gray[bg]))
    if bg_mean <= dark_ref + 1:
        raise ValueError(
            f"背景应明显亮于暗参考（bg={bg_mean:.1f}, dark={dark_ref:.1f}），请重选"
        )

    if analysis_mask is None or not np.any(analysis_mask > 0):
        work = fov.copy()
    else:
        work = cv2.bitwise_and(fov, analysis_mask)

    # 视盘排除：视盘作参考 → 扩大盘本体；血管作参考 → 自动找盘 + 排除参考小块
    if exclude_disc_zone and dark_ref_type == "disc":
        disc_ex = build_disc_exclude_mask(dark_m.astype(np.uint8) * 255)
    else:
        disc_ex = cv2.dilate(
            dark_m.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        if exclude_disc_zone and dark_ref_type == "vessel":
            eye_hint = (meta.eye or "OD") if meta is not None else "OD"
            auto_disc = find_disc_like_mask(gray, fov, eye_hint=eye_hint)
            if np.any(auto_disc):
                disc_ex = cv2.bitwise_or(
                    disc_ex, build_disc_exclude_mask(auto_disc)
                )
    work[disc_ex > 0] = 0

    manual_ex = np.zeros_like(gray, dtype=np.uint8)
    if exclude_mask is not None and np.any(exclude_mask > 0):
        manual_ex = ((exclude_mask > 0) & (fov > 0)).astype(np.uint8) * 255
        work[manual_ex > 0] = 0

    # ProgStar 分类用用户背景；空间范围另用分析区内高荧光环局部背景
    dark = darkness_map(gray, dark_ref, bg_mean)
    local_bg = estimate_roi_local_bg(gray, work)
    # 用户背景若画在偏暗处，空间判定改用 local_bg，避免“背景阈值不对导致选不全”
    extent_bg = max(float(bg_mean), float(local_bg))
    darker_for_extent = gray.astype(np.float32) < (extent_bg - 0.5)
    darker_than_user_bg = gray.astype(np.float32) < (bg_mean - 0.5)
    hypo_vs_ring = gray.astype(np.float32) < (local_bg - float(cfg.ROI_HYPO_OFFSET))

    vessel = (
        suppress_vessels(gray, work, disc_seed=disc_ex)
        if suppress_vessel
        else np.zeros_like(gray)
    )
    if suppress_vessel:
        vessel2 = vessels_near_dark_ref(gray, work, dark_ref, seed_mask=disc_ex)
        vessel = cv2.bitwise_or(vessel, vessel2)

    ban = disc_ex.copy()
    if np.any(manual_ex):
        ban = cv2.bitwise_or(ban, manual_ex)

    work_detect = (work > 0) & (ban == 0)

    # 空间范围双标准：相对暗度≥PERI，或明显暗于环内亮组织（补全斑驳漏选）
    extent = (
        work_detect
        & darker_for_extent
        & ((dark >= cfg.PERI_LESION_MIN_DARKNESS) | hypo_vs_ring)
    ).astype(np.uint8) * 255
    close_px = max(3, int(cfg.LESION_CLOSE_PX))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    extent = cv2.morphologyEx(extent, cv2.MORPH_CLOSE, k_close)
    # 填中等孔洞，连成临床可见的整片萎缩
    extent = cv2.morphologyEx(
        extent, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )

    punch = ban.copy()
    if suppress_vessel and np.any(vessel):
        punch = cv2.bitwise_or(punch, vessel)
    extent[punch > 0] = 0
    extent[work == 0] = 0

    open_px = max(0, int(cfg.LESION_OPEN_PX))
    if open_px > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px * 2 + 1, open_px * 2 + 1))
        extent = cv2.morphologyEx(extent, cv2.MORPH_OPEN, k_open)

    tdaf_mask, _ = filter_components(extent)
    tdaf_mask = prune_disc_vessel_artifacts(tdaf_mask, disc_ex, vessel)
    tdaf_mask[punch > 0] = 0

    # 分类仍按文档相对用户背景：≥90% DDAF；灶内其余偏暗 → QDAF
    inside = tdaf_mask > 0
    ddaf_raw = (inside & (dark >= cfg.DDAF_MIN_DARKNESS)).astype(np.uint8) * 255
    qdaf_raw = (
        inside & (dark < cfg.DDAF_MIN_DARKNESS) & (darker_for_extent | darker_than_user_bg)
    ).astype(np.uint8) * 255
    qdaf_raw[ddaf_raw > 0] = 0

    ddaf, ddaf_comp = filter_components(ddaf_raw)
    qdaf, qdaf_comp = filter_components(qdaf_raw)
    qdaf[ddaf > 0] = 0
    ddaf[punch > 0] = 0
    qdaf[punch > 0] = 0

    tdaf = cv2.bitwise_or(ddaf, qdaf)
    d_px = int(np.count_nonzero(ddaf))
    q_px = int(np.count_nonzero(qdaf))
    t_px = d_px + q_px

    def equiv_um(px: int) -> float:
        if px <= 0:
            return 0.0
        return float(2.0 * np.sqrt(px / np.pi) * cfg.UM_PER_PX)

    max_diam = 0.0
    for comp in ddaf_comp + qdaf_comp:
        max_diam = max(max_diam, float(comp["equiv_diameter_um"]))

    border = touches_fov_border(tdaf, fov)
    # 贴边时仍保留测量值便于复查；exclude_if_border=True 则 eligible=False
    eligible, reason, flags = evaluate_eligibility(
        is_55_baf=meta.is_55_baf,
        border_touch=border,
        max_lesion_diameter_um=max_diam,
        well_defined=well_defined,
        tdaf_pixels=t_px,
        exclude_if_border=exclude_if_border,
    )

    notes = []
    if meta.parse_notes:
        notes.append(meta.parse_notes)
    if border:
        notes.append("病灶触及扫描圆缘")
    if suppress_vessel:
        notes.append("已挖空血管（含接近暗参考灰度的细长暗条）")
    if exclude_disc_zone:
        notes.append("已排除视盘" + ("（血管参考时自动找盘）" if dark_ref_type == "vessel" else "本体"))
    if exclude_mask is not None and np.any(exclude_mask > 0):
        notes.append("已应用手动排除区")
    notes.append(
        f"范围=环内局部亮组织({local_bg:.0f})+相对暗度; 分类背景={bg_mean:.0f}; 闭运算{cfg.LESION_CLOSE_PX}px"
    )
    if dark_ref_type == "vessel":
        notes.append("100%暗参考=血管（优先改用视盘）")
    else:
        notes.append("100%暗参考=视盘")
    if not eligible:
        notes.append("排除: " + reason)

    result = MeasureResult(
        image_path=str(meta.image_path or image_path),
        patient_id=meta.patient_id,
        eye=meta.eye,
        visit_date=meta.visit_date,
        modality=meta.modality,
        fov_deg=meta.fov_deg,
        is_55_baf=meta.is_55_baf,
        dark_ref_type=dark_ref_type,
        dark_ref_mean=dark_ref,
        bg_mean=bg_mean,
        ddaf_pixels=d_px,
        qdaf_pixels=q_px,
        tdaf_pixels=t_px,
        ddaf_area_mm2=d_px * cfg.MM2_PER_PX,
        qdaf_area_mm2=q_px * cfg.MM2_PER_PX,
        tdaf_area_mm2=t_px * cfg.MM2_PER_PX,
        ddaf_equiv_diameter_um=equiv_um(d_px),
        qdaf_equiv_diameter_um=equiv_um(q_px),
        tdaf_equiv_diameter_um=equiv_um(t_px),
        n_ddaf_components=len(ddaf_comp),
        n_qdaf_components=len(qdaf_comp),
        max_lesion_diameter_um=max_diam,
        border_touch=border,
        eligible=eligible,
        exclude_reason=reason,
        notes="; ".join(notes),
        components={"ddaf": ddaf_comp, "qdaf": qdaf_comp},
        **flags,
    )
    return result, ddaf, qdaf, work


def overlay_masks(
    bgr: np.ndarray,
    ddaf: np.ndarray,
    qdaf: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    out = bgr.copy()
    color = out.astype(np.float32)
    if np.any(qdaf):
        layer = color.copy()
        layer[qdaf > 0] = cfg.QDAF_OVERLAY
        color = color * (1 - alpha) + layer * alpha
    if np.any(ddaf):
        layer = color.copy()
        layer[ddaf > 0] = cfg.DDAF_OVERLAY
        color = color * (1 - alpha) + layer * alpha
    return np.clip(color, 0, 255).astype(np.uint8)


def draw_contours_overlay(
    bgr: np.ndarray,
    ddaf: np.ndarray,
    qdaf: np.ndarray,
) -> np.ndarray:
    out = bgr.copy()
    cq, _ = cv2.findContours(qdaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cd, _ = cv2.findContours(ddaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cq, -1, cfg.QDAF_OVERLAY, 1)
    cv2.drawContours(out, cd, -1, cfg.DDAF_OVERLAY, 2)
    return out


def _chinese_font(size: int = 16):
    from PIL import ImageFont

    for fp in (
        # Windows
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        # Linux CI fallbacks
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        try:
            return ImageFont.truetype(fp, size)
        except OSError:
            continue
    return ImageFont.load_default()


def put_cn_labels(img: np.ndarray, labels: list) -> None:
    """在 BGR 图上绘制中文标签；labels=[(text, (x,y), color_bgr), ...]。"""
    if not labels:
        return
    from PIL import Image, ImageDraw

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _chinese_font(16)
    for text, org, color_bgr in labels:
        x, y = org
        color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        draw.text((x, max(0, y - 18)), text, font=font, fill=color_rgb)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_color_legend(
    bgr: np.ndarray,
    items: list[tuple[str, tuple]],
    origin: tuple[int, int] = (12, 40),
) -> np.ndarray:
    """左上角色块图例：items=[(名称, BGR颜色), ...]。"""
    out = bgr.copy()
    x0, y0 = origin
    box = 14
    gap = 22
    labels = []
    for i, (name, color) in enumerate(items):
        y = y0 + i * gap
        cv2.rectangle(out, (x0, y), (x0 + box, y + box), color, -1)
        cv2.rectangle(out, (x0, y), (x0 + box, y + box), (255, 255, 255), 1)
        labels.append((name, (x0 + box + 6, y + box), color))
    put_cn_labels(out, labels)
    return out


def make_lesion_overlay(
    bgr: np.ndarray,
    ddaf: np.ndarray,
    qdaf: np.ndarray,
    *,
    fill: bool = True,
    legend: bool = True,
) -> np.ndarray:
    """单次测量叠加图：红=DDAF，橙=QDAF。"""
    out = overlay_masks(bgr, ddaf, qdaf) if fill else bgr.copy()
    out = draw_contours_overlay(out, ddaf, qdaf)
    if legend:
        out = draw_color_legend(
            out,
            [("DDAF (>90%)", cfg.DDAF_OVERLAY), ("QDAF (50-90%)", cfg.QDAF_OVERLAY)],
        )
    return out


def save_binary_mask(path: str | Path, mask: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = (mask > 0).astype(np.uint8) * 255
    ok, buf = cv2.imencode(path.suffix or ".png", m)
    if not ok:
        raise IOError(f"编码失败: {path}")
    buf.tofile(str(path))
    return path


def load_binary_mask(path: str | Path) -> Optional[np.ndarray]:
    path = Path(path)
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return (img > 127).astype(np.uint8) * 255


def overlay_progression_change(
    bgr_later: np.ndarray,
    earlier_tdaf: np.ndarray,
    later_ddaf: np.ndarray,
    later_qdaf: np.ndarray,
    *,
    gray_later: Optional[np.ndarray] = None,
    alpha: float = 0.50,
    legend: bool = True,
) -> np.ndarray:
    """随访变化图（画在后次图上，海德堡风格）。
    红=overlap（基线与随访共有），绿=new（进展新增），黄=lost（消失）。
    显示前再抑制血管，避免血管被涂成病灶色。
    """
    h, w = bgr_later.shape[:2]
    if earlier_tdaf.shape[:2] != (h, w):
        earlier_tdaf = cv2.resize(earlier_tdaf, (w, h), interpolation=cv2.INTER_NEAREST)
    if later_ddaf.shape[:2] != (h, w):
        later_ddaf = cv2.resize(later_ddaf, (w, h), interpolation=cv2.INTER_NEAREST)
    if later_qdaf.shape[:2] != (h, w):
        later_qdaf = cv2.resize(later_qdaf, (w, h), interpolation=cv2.INTER_NEAREST)

    later_tdaf = ((later_ddaf > 0) | (later_qdaf > 0)).astype(np.uint8) * 255
    # 变化图上再抠血管（若有灰度）
    if gray_later is not None:
        g = gray_later
        if g.shape[:2] != (h, w):
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
        fov = circular_fov_mask((h, w))
        vessel = suppress_vessels(g, fov)
        if np.any(vessel):
            earlier_tdaf = earlier_tdaf.copy()
            later_tdaf = later_tdaf.copy()
            earlier_tdaf[vessel > 0] = 0
            later_tdaf[vessel > 0] = 0

    earlier = earlier_tdaf > 0
    later = later_tdaf > 0
    overlap = (earlier & later).astype(np.uint8) * 255
    grown = (later & ~earlier).astype(np.uint8) * 255
    lost = (earlier & ~later).astype(np.uint8) * 255
    n_new = int(np.count_nonzero(grown))
    n_lost = int(np.count_nonzero(lost))
    n_ov = int(np.count_nonzero(overlap))

    out = bgr_later.copy()
    color = out.astype(np.float32)
    for mask, col in (
        (lost, cfg.PROGRESSION_LOST),
        (overlap, cfg.PROGRESSION_OVERLAP),
        (grown, cfg.PROGRESSION_NEW),
    ):
        if np.any(mask):
            layer = color.copy()
            layer[mask > 0] = col
            color = color * (1 - alpha) + layer * alpha
    out = np.clip(color, 0, 255).astype(np.uint8)

    for mask, col, th in (
        (overlap, cfg.PROGRESSION_OVERLAP, 1),
        (grown, cfg.PROGRESSION_NEW, 2),
        (lost, cfg.PROGRESSION_LOST, 1),
    ):
        if np.any(mask):
            cnt, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnt, -1, col, th)

    # 图例（英文对齐样图习惯 + 像素计数）
    header = f"red=overlap green=new yellow=lost  new={n_new} lost={n_lost} overlap={n_ov}"
    cv2.putText(out, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    if legend:
        out = draw_color_legend(
            out,
            [
                ("重叠/基线", cfg.PROGRESSION_OVERLAP),
                ("进展新增", cfg.PROGRESSION_NEW),
                ("缩小消失", cfg.PROGRESSION_LOST),
            ],
            origin=(12, 44),
        )
    return out


def save_image(path: str | Path, bgr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", bgr)
    if not ok:
        raise IOError(f"编码失败: {path}")
    buf.tofile(str(path))
