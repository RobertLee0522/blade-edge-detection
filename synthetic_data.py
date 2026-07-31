"""
合成測試圖產生器。

在沒有真實刀片照片的原型驗證階段，先用簡單的合成刀刃形狀來驗證整套
pipeline 的邏輯是否正確:
  - golden.png             標準品 (乾淨刀刃輪廓)
  - identical.png          與標準品完全相同 -> 驗收標準 1
  - stained.png            輪廓完好但加上表面汙漬色塊 -> 驗收標準 2
  - chipped.png            輪廓邊緣有明顯缺角 -> 驗收標準 3
  - jittered_identical.png 標準品加上小幅平移/旋轉/縮放 -> 驗收標準 4
  - jittered_stained.png   汙漬 + 平移/旋轉/縮放
  - jittered_chipped.png   缺角 + 平移/旋轉/縮放

刀刃形狀是一個簡化的「刀身+刀尖+弧形刀鋒」多邊形，並非真實刀片，
僅用來驗證幾何比對演算法邏輯 (輪廓擷取/對齊/ROI映射/偏差計算) 是否正確。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

CANVAS_SIZE = (800, 420)   # (W, H)
BG_COLOR = (235, 235, 235)     # 淺灰背景 (BGR)
BLADE_COLOR = (70, 70, 70)     # 深灰刀身 (BGR)，與背景有明顯對比度
STAIN_COLOR = (35, 45, 60)     # 汙漬顏色 (比刀身更深，但仍在同一前景側，不干擾二值化)

SPINE_LEFT = (60.0, 120.0)
SPINE_RIGHT = (620.0, 120.0)
TIP = (700.0, 190.0)
HEEL = (60.0, 230.0)
EDGE_CTRL1 = (650.0, 300.0)
EDGE_CTRL2 = (300.0, 320.0)
N_EDGE_SAMPLES = 150

# 缺角位置: 取刀鋒曲線上 t=0.45 附近的點 (供 chipped 測試 + demo ROI 使用)
CHIP_T = 0.45
CHIP_RADIUS = 22.0

# 汙漬位置 (刀身內部，遠離邊緣，避免影響輪廓)
STAIN_SPECS = [
    ((300.0, 170.0), 30.0),
    ((450.0, 190.0), 22.0),
]


def _cubic_bezier(p0, p1, p2, p3, t: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = (np.array(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    t = t[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3


def cutting_edge_points(t: np.ndarray = None) -> np.ndarray:
    if t is None:
        t = np.linspace(0.0, 1.0, N_EDGE_SAMPLES)
    return _cubic_bezier(TIP, EDGE_CTRL1, EDGE_CTRL2, HEEL, t)


def blade_polygon() -> np.ndarray:
    edge = cutting_edge_points()
    polygon = np.vstack([
        [SPINE_LEFT], [SPINE_RIGHT], [TIP], edge[1:-1], [HEEL],
    ])
    return polygon


def chip_point() -> np.ndarray:
    return _cubic_bezier(TIP, EDGE_CTRL1, EDGE_CTRL2, HEEL, np.array([CHIP_T]))[0]


def render_blade(polygon: np.ndarray, canvas_size=CANVAS_SIZE, stains=None, chips=None) -> np.ndarray:
    w, h = canvas_size
    img = np.full((h, w, 3), BG_COLOR, dtype=np.uint8)
    pts = polygon.reshape(-1, 1, 2).astype(np.int32)
    cv2.fillPoly(img, [pts], BLADE_COLOR)

    if chips:
        for center, radius in chips:
            cv2.circle(img, (int(round(center[0])), int(round(center[1]))),
                       int(round(radius)), BG_COLOR, thickness=-1, lineType=cv2.LINE_AA)

    if stains:
        for center, radius in stains:
            cv2.circle(img, (int(round(center[0])), int(round(center[1]))),
                       int(round(radius)), STAIN_COLOR, thickness=-1, lineType=cv2.LINE_AA)

    return img


def apply_jitter(image: np.ndarray, angle_deg: float, tx: float, ty: float, scale: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return cv2.warpAffine(image, M, (w, h), borderValue=BG_COLOR)


def generate_all(out_dir: str = "test_data", jitter=(3.5, 12.0, -6.0, 1.03)):
    """
    產生所有驗收測試用的合成影像。
    jitter = (angle_deg, tx, ty, scale) 模擬手持拍攝的些微角度/平移/縮放差異。
    """
    os.makedirs(out_dir, exist_ok=True)
    polygon = blade_polygon()
    cpt = chip_point()

    golden = render_blade(polygon)
    identical = render_blade(polygon)
    stained = render_blade(polygon, stains=STAIN_SPECS)
    chipped = render_blade(polygon, chips=[(cpt, CHIP_RADIUS)])

    angle, tx, ty, scale = jitter
    jittered_identical = apply_jitter(render_blade(polygon), angle, tx, ty, scale)
    jittered_stained = apply_jitter(render_blade(polygon, stains=STAIN_SPECS), angle, tx, ty, scale)
    jittered_chipped = apply_jitter(render_blade(polygon, chips=[(cpt, CHIP_RADIUS)]), angle, tx, ty, scale)

    files = {
        "golden.png": golden,
        "identical.png": identical,
        "stained.png": stained,
        "chipped.png": chipped,
        "jittered_identical.png": jittered_identical,
        "jittered_stained.png": jittered_stained,
        "jittered_chipped.png": jittered_chipped,
    }

    paths = {}
    for name, img in files.items():
        path = os.path.join(out_dir, name)
        cv2.imwrite(path, img)
        paths[name] = path

    return paths


def suggested_roi_rect(margin: float = 45.0):
    """回傳一個涵蓋缺角位置、適合當作 demo ROI 的矩形 (x, y, w, h)。"""
    cpt = chip_point()
    x = cpt[0] - margin - CHIP_RADIUS
    y = cpt[1] - margin - CHIP_RADIUS
    size = 2 * (margin + CHIP_RADIUS)
    return (float(x), float(y), float(size), float(size))


if __name__ == "__main__":
    paths = generate_all()
    print("已產生合成測試影像:")
    for name, path in paths.items():
        print(f"  {name} -> {path}")
    print(f"建議 ROI 矩形 (涵蓋缺角區域): {suggested_roi_rect()}")
