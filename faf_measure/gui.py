"""FAF 病灶半自动测量 GUI（完整对齐修改思路文档）。"""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from . import config as cfg
from .core import (
    circular_fov_mask,
    draw_contours_overlay,
    load_faf_image,
    make_lesion_overlay,
    measure_lesions,
    overlay_masks,
    polygon_mask,
    put_cn_labels,
    save_binary_mask,
    save_image,
)
from .export_io import append_measure_csv, upsert_measure_xlsx
from .help_text import load_help_text
from .meta import build_image_meta
from .progression import run_progression_report


Point = Tuple[int, int]


class FAFMeasureApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("FAF 病灶测量 — ProgStar / 修改思路完整实现")
        self.geometry("1360x900")
        self.minsize(1100, 720)

        self.image_path: Optional[Path] = None
        self.gray: Optional[np.ndarray] = None
        self.bgr: Optional[np.ndarray] = None
        self.raw: Optional[np.ndarray] = None
        self.meta = None
        self.scale = 1.0
        self._offset_x = 0
        self._offset_y = 0

        self.mode = tk.StringVar(value="disc")  # disc | vessel | bg | roi | exclude
        self.draw_tool = tk.StringVar(value="circle")  # circle | freehand | polygon
        self.suppress_vessel = tk.BooleanVar(value=True)
        self.exclude_disc_zone = tk.BooleanVar(value=True)
        self.show_fill = tk.BooleanVar(value=True)
        self.well_defined = tk.BooleanVar(value=True)
        self.exclude_border = tk.BooleanVar(value=True)
        self.assume_55 = tk.BooleanVar(value=True)

        self.disc_poly: List[Point] = []
        self.vessel_poly: List[Point] = []
        self.bg_poly: List[Point] = []
        self.roi_poly: List[Point] = []
        self.exclude_poly: List[Point] = []
        self.drawing: List[Point] = []
        self._drag_start: Optional[Point] = None
        self._dragging = False
        self._preview_poly: List[Point] = []
        self._undo_stack: List[dict] = []  # 每次提交前的快照，用于撤回
        # 编辑已有圈：move=平移，resize=缩放
        self._edit_name: Optional[str] = None  # disc|vessel|bg|roi|exclude
        self._edit_action: Optional[str] = None  # move|resize
        self._edit_origin: Optional[Point] = None
        self._edit_poly0: List[Point] = []
        self._edit_center: Optional[Tuple[float, float]] = None
        self._edit_r0: float = 0.0
        self._selected: Optional[str] = None

        self.ddaf: Optional[np.ndarray] = None
        self.qdaf: Optional[np.ndarray] = None
        self.last_result = None
        self.photo = None
        self.folder_list: List[Path] = []
        self.folder_idx = -1

        self._build_ui()
        self.bind("<Control-o>", lambda e: self.open_image())
        self.bind("<Return>", lambda e: self.close_current_poly())
        self.bind("<Escape>", lambda e: self.cancel_drawing())
        self.bind("<Control-z>", lambda e: self.undo_last())
        self.bind("<Left>", lambda e: self.prev_in_folder())
        self.bind("<Right>", lambda e: self.next_in_folder())
        self.bind("<F1>", lambda e: self.show_help())

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=6)
        top.pack(side=tk.TOP, fill=tk.X)

        for text, cmd in [
            ("打开图像", self.open_image),
            ("打开文件夹", self.open_folder),
            ("上一张", self.prev_in_folder),
            ("下一张", self.next_in_folder),
            ("测量", self.run_measure),
            ("保存结果", self.save_results),
            ("撤回", self.undo_last),
            ("清空ROI", self.clear_all_rois),
            ("随访报表", self.run_progression),
            ("使用说明", self.show_help),
        ]:
            ttk.Button(top, text=text, command=cmd).pack(side=tk.LEFT, padx=2)

        row2 = ttk.Frame(self, padding=(6, 0))
        row2.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(row2, text="目标:").pack(side=tk.LEFT)
        for text, val in [
            ("视盘参考", "disc"),
            ("血管参考", "vessel"),
            ("背景", "bg"),
            ("分析区ROI", "roi"),
            ("排除区", "exclude"),
        ]:
            ttk.Radiobutton(row2, text=text, value=val, variable=self.mode).pack(side=tk.LEFT, padx=2)

        ttk.Separator(row2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Label(row2, text="画法:").pack(side=tk.LEFT)
        for text, val in [
            ("画圆(拖拽)", "circle"),
            ("任意手绘", "freehand"),
            ("多边形", "polygon"),
        ]:
            ttk.Radiobutton(row2, text=text, value=val, variable=self.draw_tool).pack(side=tk.LEFT, padx=2)

        row3 = ttk.Frame(self, padding=(6, 2))
        row3.pack(side=tk.TOP, fill=tk.X)
        ttk.Checkbutton(row3, text="抑制血管伪影", variable=self.suppress_vessel).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row3, text="排除视盘附近", variable=self.exclude_disc_zone).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row3, text="边界清晰(纳入)", variable=self.well_defined).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row3, text="贴边则排除", variable=self.exclude_border).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row3, text="默认55°BAF", variable=self.assume_55).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(row3, text="半透明填充", variable=self.show_fill, command=self.refresh_canvas).pack(
            side=tk.LEFT, padx=2
        )

        body = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)
        left = ttk.Frame(body)
        right = ttk.Frame(body, width=380)
        body.add(left, weight=4)
        body.add(right, weight=1)

        self.canvas = tk.Canvas(left, bg="#1a1a1a", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Configure>", lambda e: self.refresh_canvas())

        tip = (
            "分析区请包住整片斑驳低荧光（含灰斑）。测量：先连片再挖空血管/视盘。"
            "盘旁误检：勾选「排除视盘附近」或画「排除区」。撤回/Ctrl+Z。F1=说明。"
        )
        ttk.Label(self, text=tip, wraplength=1280, justify=tk.LEFT).pack(
            side=tk.BOTTOM, fill=tk.X, padx=8, pady=4
        )

        ttk.Label(right, text="图像 / 纳入信息", font=("Microsoft YaHei UI", 10, "bold")).pack(
            anchor=tk.W, pady=(4, 2)
        )
        self.meta_text = tk.Text(right, height=8, width=44, font=("Consolas", 9), wrap=tk.WORD)
        self.meta_text.pack(fill=tk.X, padx=2)
        self.meta_text.insert("1.0", "请打开图像。")
        self.meta_text.configure(state=tk.DISABLED)

        ttk.Label(right, text="测量结果", font=("Microsoft YaHei UI", 10, "bold")).pack(
            anchor=tk.W, pady=(8, 2)
        )
        self.result_text = tk.Text(right, height=22, width=44, font=("Consolas", 9), wrap=tk.WORD)
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        self.result_text.insert("1.0", "")
        self.result_text.configure(state=tk.DISABLED)

    # ---------- folder ----------
    def open_folder(self) -> None:
        d = filedialog.askdirectory(title="选择含 FAF 图像的文件夹（可含子目录）")
        if not d:
            return
        root = Path(d)
        files = sorted(
            [
                p
                for p in root.rglob("*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"}
            ]
        )
        if not files:
            messagebox.showwarning("提示", "文件夹内没有图像")
            return
        self.folder_list = files
        self.folder_idx = 0
        self._load_path(files[0])

    def prev_in_folder(self) -> None:
        if not self.folder_list:
            return
        self.folder_idx = (self.folder_idx - 1) % len(self.folder_list)
        self._load_path(self.folder_list[self.folder_idx])

    def next_in_folder(self) -> None:
        if not self.folder_list:
            return
        self.folder_idx = (self.folder_idx + 1) % len(self.folder_list)
        self._load_path(self.folder_list[self.folder_idx])

    def open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 FAF 图像",
            filetypes=[("图像", "*.jpg;*.jpeg;*.bmp;*.png;*.tif;*.tiff"), ("全部", "*.*")],
        )
        if not path:
            return
        self.folder_list = []
        self.folder_idx = -1
        self._load_path(Path(path))

    def _load_path(self, path: Path) -> None:
        try:
            gray, bgr, raw = load_faf_image(path)
            meta = build_image_meta(path, assume_55_baf=self.assume_55.get())
        except Exception as e:
            messagebox.showerror("读取失败", str(e))
            return
        self.image_path = path
        self.gray = gray
        self.bgr = bgr
        self.raw = raw
        self.meta = meta
        self.ddaf = None
        self.qdaf = None
        self.last_result = None
        self.disc_poly.clear()
        self.vessel_poly.clear()
        self.bg_poly.clear()
        self.roi_poly.clear()
        self.exclude_poly.clear()
        self.drawing.clear()
        self._undo_stack.clear()
        self._preview_poly = []
        self._dragging = False
        self._drag_start = None
        extra = ""
        if self.folder_list:
            extra = f"  [{self.folder_idx+1}/{len(self.folder_list)}]"
        self.title(f"FAF 病灶测量 — {path.name}{extra}")
        self._set_meta_text(meta)
        self._set_result_text(
            "请绘制：视盘参考(优先) + 背景(必须，环外正常灰) + 分析区(高荧光环内侧画满)。\n"
            "背景用于DDAF/QDAF百分比；病灶范围另按环内亮组织补全，减少“选不全”。\n"
            "优先视盘参考；血管/视盘误检可勾选排除或画「排除区」。"
        )
        self.refresh_canvas()

    def _set_meta_text(self, meta) -> None:
        lines = [
            f"患者: {meta.patient_id or '-'}",
            f"眼别: {meta.eye or '-'}",
            f"日期: {meta.visit_date or '-'}",
            f"模态: {meta.modality or '-'}  视野: {meta.fov_deg or '-'}°",
            f"55°BAF: {'是' if meta.is_55_baf else '否（应排除）'}",
            f"解析: {meta.parse_notes or '-'}",
            f"路径: {meta.image_path}",
        ]
        self.meta_text.configure(state=tk.NORMAL)
        self.meta_text.delete("1.0", tk.END)
        self.meta_text.insert("1.0", "\n".join(lines))
        self.meta_text.configure(state=tk.DISABLED)

    # ---------- drawing ----------
    def _disp_to_img(self, x: int, y: int) -> Point:
        if self.scale <= 0 or self.gray is None:
            return 0, 0
        ix = int(round((x - self._offset_x) / self.scale))
        iy = int(round((y - self._offset_y) / self.scale))
        h, w = self.gray.shape[:2]
        return max(0, min(w - 1, ix)), max(0, min(h - 1, iy))

    @staticmethod
    def _circle_poly(cx: int, cy: int, r: float, n: int = 64) -> List[Point]:
        r = max(2.0, float(r))
        pts: List[Point] = []
        for i in range(n):
            a = 2.0 * np.pi * i / n
            pts.append((int(round(cx + r * np.cos(a))), int(round(cy + r * np.sin(a)))))
        return pts

    def _snapshot_rois(self) -> dict:
        return {
            "disc": list(self.disc_poly),
            "vessel": list(self.vessel_poly),
            "bg": list(self.bg_poly),
            "roi": list(self.roi_poly),
            "exclude": list(self.exclude_poly),
        }

    def _restore_rois(self, snap: dict) -> None:
        self.disc_poly = list(snap.get("disc", []))
        self.vessel_poly = list(snap.get("vessel", []))
        self.bg_poly = list(snap.get("bg", []))
        self.roi_poly = list(snap.get("roi", []))
        self.exclude_poly = list(snap.get("exclude", []))

    def _get_poly(self, name: str) -> List[Point]:
        return {
            "disc": self.disc_poly,
            "vessel": self.vessel_poly,
            "bg": self.bg_poly,
            "roi": self.roi_poly,
            "exclude": self.exclude_poly,
        }.get(name, [])

    def _set_poly(self, name: str, poly: List[Point]) -> None:
        # 文档：视盘（或者血管）作 100% 暗参考 → 二者互斥，只保留一个
        if name == "disc":
            self.disc_poly = poly
            self.vessel_poly.clear()
        elif name == "vessel":
            self.vessel_poly = poly
            self.disc_poly.clear()
        elif name == "bg":
            self.bg_poly = poly
        elif name == "roi":
            self.roi_poly = poly
        elif name == "exclude":
            self.exclude_poly = poly

    @staticmethod
    def _poly_center_radius(poly: List[Point]) -> Tuple[Tuple[float, float], float]:
        pts = np.array(poly, dtype=np.float32)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        r = float(np.mean(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)))
        return (cx, cy), max(r, 1.0)

    def _hit_test(self, pt: Point) -> Optional[Tuple[str, str]]:
        """点中已有圈 → (名称, move|resize)。优先当前目标。"""
        order = [self.mode.get(), "disc", "vessel", "bg", "roi", "exclude"]
        seen = set()
        names = []
        for n in order:
            if n and n not in seen:
                seen.add(n)
                names.append(n)
        x, y = pt
        best = None
        best_d = 1e9
        for name in names:
            poly = self._get_poly(name)
            if len(poly) < 3:
                continue
            arr = np.array(poly, dtype=np.int32)
            dist = cv2.pointPolygonTest(arr, (float(x), float(y)), True)
            # dist>=0 在内部；接近边界 |dist| 小
            if dist < -10:
                continue
            (cx, cy), r = self._poly_center_radius(poly)
            d_center = float(np.hypot(x - cx, y - cy))
            # 靠近外缘（半径的 65%~115%）→ 缩放，否则平移
            action = "resize" if d_center >= 0.65 * r else "move"
            # 取离边界最近的命中（更精确）
            score = abs(dist) if dist >= 0 else -dist
            if score < best_d:
                best_d = score
                best = (name, action)
        return best

    def _push_undo(self) -> None:
        self._undo_stack.append(self._snapshot_rois())
        if len(self._undo_stack) > 30:
            self._undo_stack.pop(0)

    def _invalidate_measure(self) -> None:
        self.ddaf = None
        self.qdaf = None
        self.last_result = None

    def _commit_poly(self, poly: List[Point]) -> None:
        if len(poly) < 3:
            return
        self._push_undo()
        mode = self.mode.get()
        self._set_poly(mode, poly)
        self._selected = mode
        self._invalidate_measure()
        self.drawing.clear()
        self._preview_poly = []
        self._drag_start = None
        self._dragging = False
        self._edit_name = None
        self._edit_action = None
        self.refresh_canvas()

    def _begin_edit(self, name: str, action: str, pt: Point) -> None:
        poly = list(self._get_poly(name))
        if len(poly) < 3:
            return
        self._push_undo()
        self._edit_name = name
        self._edit_action = action
        self._edit_origin = pt
        self._edit_poly0 = poly
        self._edit_center, self._edit_r0 = self._poly_center_radius(poly)
        self._selected = name
        self._dragging = True
        if name in ("disc", "vessel", "bg", "roi", "exclude"):
            self.mode.set(name)
        self.refresh_canvas()

    def _apply_edit(self, pt: Point) -> None:
        if not self._edit_name or not self._edit_origin or not self._edit_poly0:
            return
        if self._edit_action == "move":
            dx = pt[0] - self._edit_origin[0]
            dy = pt[1] - self._edit_origin[1]
            moved = [(x + dx, y + dy) for x, y in self._edit_poly0]
            self._set_poly(self._edit_name, moved)
        elif self._edit_action == "resize" and self._edit_center is not None:
            cx, cy = self._edit_center
            new_r = float(np.hypot(pt[0] - cx, pt[1] - cy))
            scale = new_r / max(self._edit_r0, 1.0)
            if scale < 0.15:
                scale = 0.15
            resized = [
                (int(round(cx + (x - cx) * scale)), int(round(cy + (y - cy) * scale)))
                for x, y in self._edit_poly0
            ]
            # 圆更稳：若原形状近似圆，直接重生成圆
            if abs(scale - 1.0) > 1e-6 and self._is_nearly_circle(self._edit_poly0):
                resized = self._circle_poly(int(round(cx)), int(round(cy)), new_r)
            self._set_poly(self._edit_name, resized)

    @staticmethod
    def _is_nearly_circle(poly: List[Point], tol: float = 0.12) -> bool:
        if len(poly) < 8:
            return False
        (cx, cy), r = FAFMeasureApp._poly_center_radius(poly)
        pts = np.array(poly, dtype=np.float32)
        rs = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        return float(np.std(rs) / max(r, 1.0)) < tol

    def on_press(self, event) -> None:
        if self.gray is None:
            return
        pt = self._disp_to_img(event.x, event.y)
        tool = self.draw_tool.get()

        # 优先：点中已有圈 → 进入修改（平移/缩放）
        hit = self._hit_test(pt)
        if hit is not None and tool != "polygon":
            name, action = hit
            self._begin_edit(name, action, pt)
            return

        if tool == "polygon":
            self.drawing.append(pt)
            self.refresh_canvas()
            return
        # 空白处：新建
        self._edit_name = None
        self._edit_action = None
        self._dragging = True
        self._drag_start = pt
        self.drawing = [pt]
        self._preview_poly = [pt]
        self.refresh_canvas()

    def on_drag(self, event) -> None:
        if self.gray is None or not self._dragging:
            return
        pt = self._disp_to_img(event.x, event.y)
        # 编辑已有圈
        if self._edit_name:
            self._apply_edit(pt)
            self._invalidate_measure()
            self.refresh_canvas()
            return
        if self._drag_start is None:
            return
        tool = self.draw_tool.get()
        if tool == "circle":
            cx, cy = self._drag_start
            r = float(np.hypot(pt[0] - cx, pt[1] - cy))
            self._preview_poly = self._circle_poly(cx, cy, r)
        elif tool == "freehand":
            if not self.drawing or self.drawing[-1] != pt:
                self.drawing.append(pt)
            self._preview_poly = list(self.drawing)
        self.refresh_canvas()

    def on_release(self, event) -> None:
        if self.gray is None or not self._dragging:
            return
        # 结束编辑
        if self._edit_name:
            self._edit_name = None
            self._edit_action = None
            self._edit_origin = None
            self._edit_poly0 = []
            self._dragging = False
            self._invalidate_measure()
            self.refresh_canvas()
            return
        tool = self.draw_tool.get()
        pt = self._disp_to_img(event.x, event.y)
        if tool == "circle" and self._drag_start is not None:
            cx, cy = self._drag_start
            r = float(np.hypot(pt[0] - cx, pt[1] - cy))
            if r < 3:
                self.cancel_drawing()
                return
            self._commit_poly(self._circle_poly(cx, cy, r))
            return
        if tool == "freehand":
            if len(self.drawing) < 3:
                self.cancel_drawing()
                return
            self._commit_poly(list(self.drawing))
            return
        self._dragging = False

    def on_right_click(self, event) -> None:
        if self.draw_tool.get() == "polygon":
            self.close_current_poly()

    def on_motion(self, event) -> None:
        if self.gray is None or self._dragging:
            return
        # 悬停已有圈时改光标提示可拖拽
        pt = self._disp_to_img(event.x, event.y)
        hit = self._hit_test(pt)
        if hit is not None:
            action = hit[1]
            self.canvas.configure(cursor="sizing" if action == "resize" else "fleur")
        else:
            self.canvas.configure(cursor="")
        if self.draw_tool.get() == "polygon" and self.drawing:
            self.refresh_canvas(cursor=pt)

    def close_current_poly(self) -> None:
        if self.draw_tool.get() != "polygon":
            return
        if len(self.drawing) < 3:
            return
        self._commit_poly(list(self.drawing))

    def cancel_drawing(self) -> None:
        self.drawing.clear()
        self._preview_poly = []
        self._drag_start = None
        self._dragging = False
        self._edit_name = None
        self._edit_action = None
        self._edit_origin = None
        self._edit_poly0 = []
        self.refresh_canvas()

    def undo_last(self) -> None:
        """撤回：多边形加点时撤点；否则撤回上一笔已完成的圈。"""
        # 正在拖拽：直接取消当前草稿
        if self._dragging:
            self.cancel_drawing()
            return
        # 多边形未闭合：撤最后一个点
        if self.draw_tool.get() == "polygon" and self.drawing:
            self.drawing.pop()
            self.refresh_canvas()
            return
        if not self._undo_stack:
            return
        snap = self._undo_stack.pop()
        self._restore_rois(snap)
        self.ddaf = None
        self.qdaf = None
        self.last_result = None
        self.cancel_drawing()
        self.refresh_canvas()

    def clear_all_rois(self) -> None:
        if any(
            [
                self.disc_poly,
                self.vessel_poly,
                self.bg_poly,
                self.roi_poly,
                self.exclude_poly,
            ]
        ):
            self._undo_stack.append(self._snapshot_rois())
        self.disc_poly.clear()
        self.vessel_poly.clear()
        self.bg_poly.clear()
        self.roi_poly.clear()
        self.exclude_poly.clear()
        self.cancel_drawing()
        self.ddaf = None
        self.qdaf = None
        self.last_result = None
        self.refresh_canvas()

    # ---------- measure ----------
    def run_measure(self) -> None:
        if self.gray is None or self.bgr is None:
            messagebox.showwarning("提示", "请先打开图像")
            return
        use_vessel = len(self.vessel_poly) >= 3
        use_disc = len(self.disc_poly) >= 3
        if not use_vessel and not use_disc:
            messagebox.showwarning("提示", "请绘制视盘参考或血管参考（100%暗）")
            return
        if len(self.bg_poly) < 3:
            messagebox.showwarning("提示", "请绘制背景参考")
            self.mode.set("bg")
            return
        if len(self.roi_poly) < 3:
            if not messagebox.askyesno(
                "未设置分析区",
                "建议沿高荧光环内侧绘制分析区 ROI。\n无 ROI 将在整幅圆域检测，易混入血管。\n是否继续？",
            ):
                self.mode.set("roi")
                return

        # 互斥：有血管用血管，否则用视盘（文档：试盘或者血管）
        dark_poly = self.vessel_poly if use_vessel else self.disc_poly
        dark_type = "vessel" if use_vessel else "disc"
        dark_m = polygon_mask(self.gray.shape, dark_poly)
        bg_m = polygon_mask(self.gray.shape, self.bg_poly)
        roi_m = polygon_mask(self.gray.shape, self.roi_poly) if len(self.roi_poly) >= 3 else None
        ex_m = (
            polygon_mask(self.gray.shape, self.exclude_poly)
            if len(self.exclude_poly) >= 3
            else None
        )

        # 刷新 meta（默认55开关可能变）
        self.meta = build_image_meta(
            self.image_path, assume_55_baf=self.assume_55.get()
        )
        self._set_meta_text(self.meta)

        try:
            result, ddaf, qdaf, _ = measure_lesions(
                self.gray,
                dark_m,
                bg_m,
                analysis_mask=roi_m,
                exclude_mask=ex_m,
                image_path=str(self.image_path),
                meta=self.meta,
                dark_ref_type=dark_type,
                suppress_vessel=self.suppress_vessel.get(),
                well_defined=self.well_defined.get(),
                exclude_if_border=self.exclude_border.get(),
                exclude_disc_zone=self.exclude_disc_zone.get(),
            )
        except Exception as e:
            messagebox.showerror("测量失败", str(e))
            return

        self.ddaf = ddaf
        self.qdaf = qdaf
        self.last_result = result
        self._show_result(result)
        self.refresh_canvas()
        if not result.eligible:
            messagebox.showwarning(
                "按文档标准：不纳入",
                f"本图 eligible=False\n原因：{result.exclude_reason}\n\n仍可保存供复查，但随访报表默认排除。",
            )

    def _show_result(self, r) -> None:
        lines = [
            f"纳入: {'是 ✓' if r.eligible else '否 ✗'}",
            f"排除原因: {r.exclude_reason or '-'}",
            f"55°BAF: {r.inclusion_55_baf_ok}  未贴边: {r.inclusion_not_border}",
            f"≥300μm: {r.inclusion_min_diameter_ok}  边界清晰: {r.inclusion_well_defined}",
            f"暗参考: {r.dark_ref_type} 均值={r.dark_ref_mean:.2f}",
            f"背景均值: {r.bg_mean:.2f}",
            f"最大灶直径: {r.max_lesion_diameter_um:.1f} μm",
            "",
            f"DDAF: {r.ddaf_area_mm2:.4f} mm²  ({r.ddaf_pixels} px, {r.n_ddaf_components}块)",
            f"QDAF: {r.qdaf_area_mm2:.4f} mm²  ({r.qdaf_pixels} px, {r.n_qdaf_components}块)",
            f"TDAF: {r.tdaf_area_mm2:.4f} mm²",
            f"贴边: {'是' if r.border_touch else '否'}",
            f"备注: {r.notes}",
            "",
            "单次：红=DDAF 橙=QDAF；随访图：红=重叠 绿=进展新增 黄=缩小",
        ]
        self._set_result_text("\n".join(lines))

    def _set_result_text(self, text: str) -> None:
        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert("1.0", text)
        self.result_text.configure(state=tk.DISABLED)

    def save_results(self) -> None:
        if self.last_result is None or self.bgr is None:
            messagebox.showwarning("提示", "请先完成测量")
            return
        out_dir = filedialog.askdirectory(title="选择结果输出文件夹")
        if not out_dir:
            return
        out = Path(out_dir)
        stem = self.image_path.stem if self.image_path else "result"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        overlay = make_lesion_overlay(
            self.bgr, self.ddaf, self.qdaf, fill=self.show_fill.get(), legend=True
        )
        if len(self.disc_poly) >= 3:
            cv2.polylines(overlay, [np.array(self.disc_poly, np.int32)], True, cfg.DISC_COLOR, 2)
        if len(self.vessel_poly) >= 3:
            cv2.polylines(overlay, [np.array(self.vessel_poly, np.int32)], True, cfg.VESSEL_REF_COLOR, 2)
        if len(self.bg_poly) >= 3:
            cv2.polylines(overlay, [np.array(self.bg_poly, np.int32)], True, cfg.BG_COLOR, 2)
        if len(self.roi_poly) >= 3:
            cv2.polylines(overlay, [np.array(self.roi_poly, np.int32)], True, cfg.ROI_COLOR, 2)
        if len(self.exclude_poly) >= 3:
            cv2.polylines(overlay, [np.array(self.exclude_poly, np.int32)], True, cfg.EXCLUDE_COLOR, 2)
        tag = "IN" if self.last_result.eligible else "EX"
        cv2.putText(
            overlay,
            f"{tag} TDAF={self.last_result.tdaf_area_mm2:.3f}mm2",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255) if self.last_result.eligible else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        img_path = out / f"{stem}_overlay_{ts}.png"
        mask_color_path = out / f"{stem}_masks_{ts}.png"
        mask_ddaf_path = out / f"{stem}_ddaf_{ts}.png"
        mask_qdaf_path = out / f"{stem}_qdaf_{ts}.png"
        csv_path = out / "faf_measurements.csv"
        xlsx_path = out / "faf_measurements.xlsx"

        mask_vis = np.zeros_like(self.bgr)
        mask_vis[self.qdaf > 0] = cfg.QDAF_OVERLAY
        mask_vis[self.ddaf > 0] = cfg.DDAF_OVERLAY
        fov = circular_fov_mask(self.gray.shape)
        mask_vis[fov == 0] = 0

        row = self.last_result.to_row()
        row["saved_at"] = ts
        row["overlay_file"] = img_path.name
        row["mask_ddaf_file"] = mask_ddaf_path.name
        row["mask_qdaf_file"] = mask_qdaf_path.name
        try:
            save_image(img_path, overlay)
            save_image(mask_color_path, mask_vis)
            save_binary_mask(mask_ddaf_path, self.ddaf)
            save_binary_mask(mask_qdaf_path, self.qdaf)
            append_measure_csv(csv_path, row)
            upsert_measure_xlsx(xlsx_path, row)
        except Exception as e:
            messagebox.showerror("保存失败", str(e))
            return
        messagebox.showinfo(
            "已保存",
            f"叠加图(红DDAF/橙QDAF): {img_path.name}\n"
            f"掩膜: {mask_ddaf_path.name} / {mask_qdaf_path.name}\n"
            f"CSV: {csv_path.name}\nExcel: {xlsx_path.name}\n"
            f"纳入={('是' if self.last_result.eligible else '否')}\n"
            "提示: 基线与随访都保存后，点「随访报表」可生成青色变化图。",
        )

    def show_help(self) -> None:
        """软件内使用说明窗口。"""
        if getattr(self, "_help_win", None) is not None:
            try:
                if self._help_win.winfo_exists():
                    self._help_win.lift()
                    self._help_win.focus_force()
                    return
            except tk.TclError:
                pass

        win = tk.Toplevel(self)
        self._help_win = win
        win.title("使用说明 — FAF 病灶面积测量")
        win.geometry("780x620")
        win.minsize(520, 400)

        bar = ttk.Frame(win, padding=6)
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(bar, text="操作说明（可滚动查看）", font=("Microsoft YaHei UI", 11, "bold")).pack(
            side=tk.LEFT
        )
        ttk.Button(bar, text="关闭", command=win.destroy).pack(side=tk.RIGHT)

        frame = ttk.Frame(win, padding=(8, 0, 8, 8))
        frame.pack(fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        txt = tk.Text(
            frame,
            wrap=tk.WORD,
            font=("Microsoft YaHei UI", 10),
            yscrollcommand=scroll.set,
            padx=10,
            pady=10,
        )
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.config(command=txt.yview)
        txt.insert("1.0", load_help_text())
        txt.configure(state=tk.DISABLED)
        win.bind("<Escape>", lambda e: win.destroy())

    def run_progression(self) -> None:
        src = filedialog.askopenfilename(
            title="选择测量结果 CSV 或 Excel",
            filetypes=[
                ("测量结果", "*.csv;*.xlsx"),
                ("CSV", "*.csv"),
                ("Excel", "*.xlsx"),
                ("全部", "*.*"),
            ],
        )
        if not src:
            return
        try:
            pairs, summary, csv_out, xlsx_out = run_progression_report(src)
        except Exception as e:
            messagebox.showerror("随访分析失败", str(e))
            return
        change_dir = Path(src).parent / "progression_overlays"
        win = tk.Toplevel(self)
        win.title("随访变化逻辑报表")
        win.geometry("760x520")
        txt = tk.Text(win, wrap=tk.WORD, font=("Microsoft YaHei UI", 10))
        txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        txt.insert(
            "1.0",
            summary
            + f"\n\n已写入:\n  {csv_out}\n  {xlsx_out}\n  变化图目录: {change_dir}\n\n"
            "规则: DDAF、TDAF 随访差值应为正（扩大）；QDAF 可能变小。\n"
            "随访变化图颜色（海德堡风格）: 红=重叠/基线  绿=进展新增  黄=缩小消失\n"
            "单次测量图: 红=DDAF  橙=QDAF（已加强抑血管，避免把血管当成病灶）\n"
            "说明: 变化图需前后两次均用本版「保存结果」（含掩膜）；否则会跳过作图。",
        )
        txt.configure(state=tk.DISABLED)

    # ---------- render ----------
    def refresh_canvas(self, cursor: Optional[Point] = None) -> None:
        if self.bgr is None:
            self.canvas.delete("all")
            return
        vis = self.bgr.copy()
        if self.ddaf is not None and self.qdaf is not None:
            if self.show_fill.get():
                vis = overlay_masks(vis, self.ddaf, self.qdaf)
            vis = draw_contours_overlay(vis, self.ddaf, self.qdaf)

        labels: list[tuple[str, Point, tuple]] = []
        self._draw_poly(
            vis, self.disc_poly, cfg.DISC_COLOR, "视盘", labels=labels,
            thickness=3 if self._selected == "disc" else 2,
        )
        self._draw_poly(
            vis, self.vessel_poly, cfg.VESSEL_REF_COLOR, "血管参考", labels=labels,
            thickness=3 if self._selected == "vessel" else 2,
        )
        self._draw_poly(
            vis, self.bg_poly, cfg.BG_COLOR, "背景", labels=labels,
            thickness=3 if self._selected == "bg" else 2,
        )
        self._draw_poly(
            vis, self.roi_poly, cfg.ROI_COLOR, "分析区", labels=labels,
            thickness=3 if self._selected == "roi" else 2,
        )
        self._draw_poly(
            vis, self.exclude_poly, cfg.EXCLUDE_COLOR, "排除区", labels=labels,
            thickness=3 if self._selected == "exclude" else 2,
        )
        # 拖拽预览（圆/手绘）或多边形橡皮筋
        if self._preview_poly:
            closed_prev = self.draw_tool.get() == "circle" and len(self._preview_poly) >= 3
            self._draw_poly(vis, self._preview_poly, (255, 255, 0), closed=closed_prev)
        else:
            pts = list(self.drawing)
            if cursor is not None and pts:
                self._draw_poly(vis, pts + [cursor], (255, 255, 0), closed=False)
            elif pts:
                self._draw_poly(vis, pts, (255, 255, 0), closed=False)
        if labels:
            self._put_cn_labels(vis, labels)

        fov = circular_fov_mask(vis.shape)
        edge = cv2.morphologyEx(fov, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        vis[edge > 0] = (80, 80, 80)

        cw = max(self.canvas.winfo_width(), 100)
        ch = max(self.canvas.winfo_height(), 100)
        h, w = vis.shape[:2]
        self.scale = min(cw / w, ch / h, 1.0)
        nw, nh = max(1, int(w * self.scale)), max(1, int(h * self.scale))
        resized = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor=tk.CENTER)
        self._offset_x = (cw - nw) // 2
        self._offset_y = (ch - nh) // 2

    @staticmethod
    def _chinese_font(size: int = 16):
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
        ):
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def _put_cn_labels(self, img: np.ndarray, labels: list) -> None:
        """一次把中文标签画上（OpenCV putText 会显示成问号）。"""
        put_cn_labels(img, labels)

    def _draw_poly(
        self,
        img,
        poly,
        color,
        label: str = "",
        closed: bool = True,
        labels: Optional[list] = None,
        thickness: int = 2,
    ) -> None:
        if not poly:
            return
        arr = np.array(poly, dtype=np.int32)
        if len(poly) >= 2:
            cv2.polylines(img, [arr], closed and len(poly) >= 3, color, thickness)
        for p in poly:
            cv2.circle(img, p, 3, color, -1)
        if label and poly:
            pos = (poly[0][0] + 4, poly[0][1])
            if labels is not None:
                labels.append((label, pos, color))
            else:
                self._put_cn_labels(img, [(label, pos, color)])


def main() -> None:
    app = FAFMeasureApp()
    app.mainloop()


if __name__ == "__main__":
    main()
