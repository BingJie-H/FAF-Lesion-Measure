"""FAF 病灶测量默认参数（ProgStar / 修改思路-tl-20261217）。"""

# 物理比例尺：整幅 FOV 宽 768 px = 17.2 mm
FOV_WIDTH_PX = 768
FOV_WIDTH_MM = 17.2
UM_PER_PX = (FOV_WIDTH_MM * 1000.0) / FOV_WIDTH_PX  # ≈ 22.3958 μm/px
MM_PER_PX = FOV_WIDTH_MM / FOV_WIDTH_PX
MM2_PER_PX = MM_PER_PX ** 2

# 纳入标准：边界清晰萎缩灶，直径至少 300 μm；测量在 55° BAF
MIN_LESION_DIAMETER_UM = 300.0
MIN_LESION_DIAMETER_PX = MIN_LESION_DIAMETER_UM / UM_PER_PX  # ≈ 13.4 px
MIN_LESION_AREA_PX = max(1, int(round(3.141592653589793 * (MIN_LESION_DIAMETER_PX / 2.0) ** 2)))
REQUIRED_FOV_DEG = 55
REQUIRED_MODALITY = "BAF"

# 相对视神经头（或血管）暗度：DDAF>90%，QDAF 50%–90%
DDAF_MIN_DARKNESS = 0.90
QDAF_MIN_DARKNESS = 0.50
# 高荧光环内斑驳过渡带：相对暗度下限（空间范围）；分类仍按 50%/90%
PERI_LESION_MIN_DARKNESS = 0.28
# 相对分析区内高荧光组织（环）的低荧光落差，用于补全“没选全”的灰斑
ROI_LOCAL_BG_PERCENTILE = 60.0
ROI_HYPO_OFFSET = 8.0
# 灰度接近暗参考的像素（常见于其它血管）一律挖空
VESSEL_DARK_REF_MARGIN = 14.0

# 病灶触及扫描圆缘 → 按文档排除（无法确定萎缩总范围）
EXCLUDE_IF_BORDER_TOUCH = True
BORDER_BAND_PX = 4

# 预处理
CIRCLE_INSET_PX = 2
VESSEL_SUPPRESS = True
VESSEL_LINE_LENGTH = 15
VESSEL_THRESHOLD_OFFSET = 6
VESSEL_DILATE_PX = 2  # 挖空血管时略膨胀，形成海德堡样“血管孔”
# 斑驳低荧光常碎成多块：先大闭运算连成片，再挖空血管/视盘
LESION_CLOSE_PX = 25
LESION_OPEN_PX = 2
# 视盘本体排除（不宜过大，否则盘旁真正病灶会被吃掉）
DISC_EXCLUDE_RADIUS_SCALE = 1.22
DISC_EXCLUDE_MIN_DILATE_PX = 8
# 与视盘相接的细长连通域视为血管伪影剔除
PRUNE_DISC_TOUCH_ASPECT = 1.7
PRUNE_DISC_OVERLAP_FRAC = 0.30
PRUNE_VESSEL_OVERLAP_FRAC = 0.40

# 随访逻辑：DDAF/TDAF 应扩大（差值≥0）；QDAF 允许变小
PROGRESSION_EPS_MM2 = 1e-6  # 判定“扩大”的数值容差

# GUI 颜色 BGR
DISC_COLOR = (0, 200, 255)
VESSEL_REF_COLOR = (255, 0, 255)  # 品红：血管作100%暗参考
BG_COLOR = (0, 255, 0)
ROI_COLOR = (255, 180, 0)
EXCLUDE_COLOR = (180, 180, 255)  # 浅红：手动排除区（血管/视盘旁）
DDAF_OVERLAY = (0, 0, 255)       # 红：DDAF（单次测量）
QDAF_OVERLAY = (0, 165, 255)     # 橙：QDAF（单次测量）
# 随访变化图（对齐海德堡习惯：红=重叠/基线，绿=新增进展，黄=消失）
PROGRESSION_OVERLAP = (0, 0, 255)    # 红：两次均有（overlap）
PROGRESSION_NEW = (0, 255, 0)        # 绿：相对基线新增（new）
PROGRESSION_LOST = (0, 255, 255)     # 黄：相对基线消失（lost）
